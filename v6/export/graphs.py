"""The v7 model as eight exportable graphs, one window per call.

Each graph is a thin module over a trained ``V6Model``'s own submodules: the
computation is the model's forward, rewritten only where tracing needs it
(batch 1, no Python loops over the batch, no data-dependent Python ints).
The LoRA adapters are merged into their own copies of the encoder, so each
graph runs a plain encoder.

    plain        the window: every linguistic head, coreference scores, the
                 DocRED entity head, the span head's word vectors
    dep_rel      DEP labels for the chosen heads
    srl_roles    role logits per predicate frame
    coref_spans  mention spans grown from head words
    label        label texts -> label embeddings (label LoRA)
    span         candidate spans x entity types
    marker       relation logits per entity pair (relation LoRA)
    attr         fact attributes for the facts kept

``check(model, ...)`` compares every graph with the model's own forward on
real windows; the host runtime (``kniv_onnx``) does the rest.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from ..train.model import NEG, NerLSTMHead, V6Model, _dist_bucket

# The antecedent shortlist at inference. Training scores 50; 100 adds 0.2-1.0
# LitBank CoNLL-F1 on every v7 model for 4-11% end-to-end latency.
COREF_K = 100


def merged_encoder(model: V6Model, adapter) -> nn.Module:
    """A copy of the encoder with ``adapter``'s LoRA folded into its weights
    (``W + scale * B @ A``: what the forward hook adds), hooks removed."""
    enc = copy.deepcopy(model.encoder)
    for m in enc.modules():
        m._forward_hooks.clear()
    with torch.no_grad():
        for key in adapter.A:
            lin = enc.get_submodule(key.replace("__", "."))
            lin.weight += adapter.scale * (adapter.B[key] @ adapter.A[key]).to(lin.weight.dtype)
    return enc.eval()


class LoraLinear(nn.Module):
    """``base`` (the plain encoder's own linear, unchanged) plus the adapter's
    low-rank update applied on the side, ``x W^T + b + scale * (x A^T) B^T``:
    the route graphs keep the base weights byte-identical to the plain graph's,
    so the release stores them once (``share_weights``)."""

    def __init__(self, base: nn.Linear, A: torch.Tensor, B: torch.Tensor, scale: float):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(A.detach().clone().to(base.weight.dtype), requires_grad=False)
        self.B = nn.Parameter(B.detach().clone().to(base.weight.dtype), requires_grad=False)
        self.scale = float(scale)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)


def lora_encoder(model: V6Model, adapter) -> nn.Module:
    """A copy of the plain encoder with ``adapter``'s LoRA applied beside each
    linear (``LoraLinear``), not folded in: what ``merged_encoder`` computes,
    with the base weights left as they are."""
    enc = _plain_encoder(model)
    for key in adapter.A:
        path = key.replace("__", ".")
        parent, _, leaf = path.rpartition(".")
        mod = enc.get_submodule(parent) if parent else enc
        setattr(mod, leaf, LoraLinear(getattr(mod, leaf), adapter.A[key], adapter.B[key], adapter.scale))
    return enc.eval()


def _plain_encoder(model: V6Model) -> nn.Module:
    enc = copy.deepcopy(model.encoder)
    for m in enc.modules():
        m._forward_hooks.clear()
    return enc.eval()


def mha(attn: nn.MultiheadAttention, q, k, v, pad=None):
    """``nn.MultiheadAttention`` (batch first, packed in-projection, eval) with
    every reshape written with -1: the module's own forward bakes the traced
    lengths into the graph."""
    D = attn.embed_dim
    h = attn.num_heads
    hd = D // h
    w, b = attn.in_proj_weight, attn.in_proj_bias
    qp = F.linear(q, w[:D], b[:D]).reshape(q.size(0), -1, h, hd).transpose(1, 2)
    kp = F.linear(k, w[D:2 * D], b[D:2 * D]).reshape(k.size(0), -1, h, hd).transpose(1, 2)
    vp = F.linear(v, w[2 * D:], b[2 * D:]).reshape(v.size(0), -1, h, hd).transpose(1, 2)
    sc = (qp @ kp.transpose(-1, -2)) / hd ** 0.5
    if pad is not None:
        sc = sc.masked_fill(pad.unsqueeze(1).unsqueeze(2), float("-inf"))
    o = (sc.softmax(-1) @ vp).transpose(1, 2).reshape(q.size(0), -1, D)
    return attn.out_proj(o)


def encoder_layers(enc: nn.TransformerEncoder, x, pad):
    """``nn.TransformerEncoder`` of pre-norm layers (as every head here
    builds them), eval, through ``mha``."""
    for layer in enc.layers:
        assert layer.norm_first
        y = layer.norm1(x)
        x = x + mha(layer.self_attn, y, y, y, pad)
        y = layer.norm2(x)
        x = x + layer.linear2(layer.activation(layer.linear1(y)))
    return enc.norm(x) if enc.norm is not None else x


def _modernbert_masks(enc, mask):
    """ModernBERT's (and Ettin's) additive masks, built here: under tracing,
    transformers' mask builder reads the traced sequence length as a
    tensor and fails. Keys at padding are masked; sliding layers also mask
    ``|q - k| > config.sliding_window``, as ``sliding_window_bidirectional_mask_function``."""
    T = mask.shape[1]
    key = mask[:, None, None, :].bool()                               # [B,1,1,T]
    pos = torch.arange(T, device=mask.device)
    near = (pos[:, None] - pos[None, :]).abs() <= enc.config.sliding_window
    dt = next(enc.parameters()).dtype                                  # fp16 in the FP16 export
    low = torch.finfo(dt).min
    zero = torch.zeros((), dtype=dt, device=mask.device)
    full = torch.where(key, zero, low).expand(-1, 1, T, T)
    sliding = torch.where(key & near[None, None], zero, low)
    return {"full_attention": full, "sliding_attention": sliding}


def _mask(enc, mask):
    """The attention mask ``enc`` is called with in a traced graph."""
    return _modernbert_masks(enc, mask) if enc.config.model_type == "modernbert" else mask


def _layers(enc, ids, mask):
    out = enc(input_ids=ids, attention_mask=_mask(enc, mask), output_hidden_states=True)
    H = enc.config.hidden_size                    # a constant: traced shapes would not be
    return tuple(F.layer_norm(h, (H,)) for h in out.hidden_states)


class FineSplit(nn.Module):
    """``CorefHead.fine`` with its first linear split by input block:
    ``[a_i, a_j, a_i*a_j, d] W^T = a_i W_i^T + a_j W_j^T + (a_i*a_j) W_p^T +
    d W_d^T``. The a_i and a_j terms run once per word and are gathered, the
    distance term once per bucket; only the product term runs per candidate
    pair, a third of the original per-pair work."""

    def __init__(self, coref):
        super().__init__()
        lin = coref.fine[0]
        H = coref.coarse.in_features
        w, b = lin.weight.detach(), lin.bias.detach()

        def part(lo, hi, bias=None):
            m = nn.Linear(H, H, bias=bias is not None)
            m.weight = nn.Parameter(w[:, lo:hi].clone(), requires_grad=False)
            if bias is not None:
                m.bias = nn.Parameter(bias.clone(), requires_grad=False)
            return m
        self.wi, self.wj, self.wp = part(0, H, b), part(H, 2 * H), part(2 * H, 3 * H)
        self.register_buffer("wd", coref.dist.weight.detach() @ w[:, 3 * H:].T)   # [10,H]
        self.act, self.out = coref.fine[1], coref.fine[3]


class Plain(nn.Module):
    """``input_ids, attention_mask [1,T]``; ``first_subword, word_end,
    word_mask, sent_of_word [1,W]``; ``sent_ids [S]`` (0..S-1).

    Out: ``pos, morph, lemma, ner [1,W,*]``; ``arc [1,W,W+1]`` (masked);
    ``rel_dep [1,W,d], rel_head [1,W+1,d]`` (``dep_rel``'s inputs);
    ``srl_pred [1,W,2]``, ``srl_words [1,W,H]``; ``cls, sentiment [1,S,*]``;
    ``coref_words [1,W,H]``, ``coref_scores [1,W,K+1]``, ``coref_cand
    [1,W,K]`` (K = ``COREF_K``; columns past min(K, W) are NEG); ``ent [1,W,13]``;
    ``span_words [1,W,H]``."""

    def __init__(self, model: V6Model):
        super().__init__()
        self.m = model
        self.enc = _plain_encoder(model)
        self.fine = FineSplit(model.coref)

    def forward(self, input_ids, attention_mask, first_subword, word_end, word_mask,
                sent_of_word, sent_ids):
        m = self.m
        layers = _layers(self.enc, input_ids, attention_mask)
        first, wm = first_subword, word_mask
        m._word_span = (first, word_end)
        words = lambda k: m._words(layers, k, first)
        pos = m.pos(words("pos"))
        morph = m.morph(words("morph"))
        lemma = m.lemma(words("lemma"))
        pos_p = torch.softmax(pos.float(), -1).to(pos.dtype)
        ner_in = torch.cat([words("ner"), pos_p], -1)
        if isinstance(m.ner, NerLSTMHead):
            # The packed BiLSTM, batch 1: run to the last real word, zeros
            # after it (what pad_packed_sequence gives).
            h = m.ner.proj(ner_in)
            n = (wm.long() * torch.arange(1, wm.size(1) + 1, device=wm.device)).max().clamp(min=1)
            r, _ = m.ner.rnn(h[:, :n])
            r = torch.cat([r, torch.zeros_like(h[:, n:])], 1)
            ner = m.ner.out(r)
        else:
            ner = m.ner(ner_in)
        ner_p = torch.softmax(ner.float(), -1).to(ner.dtype)
        d = torch.cat([words("dep"), pos_p, ner_p], -1)
        cand = torch.cat([m.root.expand(1, 1, -1), d], 1)
        arc = m.arc.pairwise(m.arc_dep(d), m.arc_head(cand)).squeeze(-1)
        allowed = torch.cat([wm.unsqueeze(-1), m._same_sentence(sent_of_word, wm)], -1)
        arc = arc.masked_fill(~allowed, NEG)
        rel_dep, rel_head = m.rel_dep(d), m.rel_head(cand)
        s = words("srl")
        srl_pred = m.srl_pred(s)
        batch = {"sent_whole": torch.zeros_like(sent_ids).unsqueeze(0),
                 "sent_of_word": sent_of_word, "word_mask": wm}
        cls = m.cls(m._pool(words("cls"), batch, "cls"))
        sentiment = m.sentiment(m._pool(words("sentiment"), batch, "sentiment"))
        cw = self.coref_words(m.mix["coref"](layers), first, wm, attention_mask)
        scores, ccand = self.antecedents(cw, wm)
        ent = m.ent(words("ent"))
        span_words = words("ent_span")
        return (pos, morph, lemma, ner, arc, rel_dep, rel_head, srl_pred, s, cls, sentiment,
                cw, scores, ccand, ent, span_words)

    def coref_words(self, h, first, word_mask, attention_mask):
        """``CorefHead.words`` with the suffix minimum (``cummin``, which ONNX
        lacks) taken as a masked minimum over a ``[W, W]`` grid."""
        c = self.m.coref
        T = h.size(1)
        W = first.size(1)
        last = attention_mask.sum(1, keepdim=True) - 1
        f = torch.where(word_mask, first, last.expand(-1, W))
        nxt = torch.cat([f[:, 1:], last], 1)                                # [1,W]
        i = torch.arange(W, device=h.device)
        later = i.view(W, 1) <= i.view(1, W)                                # j >= i
        big = torch.full_like(nxt, 2 ** 30)
        nxt = torch.where(later.unsqueeze(0), nxt.unsqueeze(1), big.unsqueeze(1)).amin(-1)
        t = torch.arange(T, device=h.device).view(1, 1, T)
        inside = (t >= f.unsqueeze(-1)) & (t < nxt.unsqueeze(-1)) & word_mask.unsqueeze(-1)
        sc = c.attn(h).float().squeeze(-1).unsqueeze(1)
        att = sc.masked_fill(~inside, NEG).softmax(-1)
        att = att * inside.any(-1, keepdim=True)
        w = torch.bmm(att.to(h.dtype), h)
        return w if c.context is None else encoder_layers(c.context, w, ~word_mask)

    def antecedents(self, a, wm):
        """``CorefHead.antecedents`` with a fixed K = ``COREF_K``: the coarse scores
        are padded with NEG columns so top-k never needs K <= W."""
        c = self.m.coref
        _, W, D = a.shape
        coarse = (c.coarse(a) @ a.transpose(1, 2)) / D ** 0.5
        i = torch.arange(W, device=a.device)
        ok = (i.view(1, W, 1) > i.view(1, 1, W)) & wm.unsqueeze(1) & wm.unsqueeze(2)
        coarse = coarse.float().masked_fill(~ok, NEG)
        coarse = torch.cat([coarse, torch.full((1, W, COREF_K), NEG, device=a.device)], -1)
        top, cand = coarse.topk(COREF_K, dim=-1)
        ap = torch.cat([a, torch.zeros(1, COREF_K, D, dtype=a.dtype, device=a.device)], 1)
        aj = ap[0][cand[0]].unsqueeze(0)                                   # [1,W,K,D]
        ai = a.unsqueeze(2).expand_as(aj)
        f = self.fine
        pj = torch.cat([f.wj(a), torch.zeros(1, COREF_K, D, dtype=a.dtype, device=a.device)], 1)
        h = (f.wi(a).unsqueeze(2) + pj[0][cand[0]].unsqueeze(0) + f.wp(ai * aj)
             + f.wd[_dist_bucket(i.view(1, W, 1) - cand)].to(a.dtype))
        fine = f.out(f.act(h)).squeeze(-1).float()
        s = torch.where(top > NEG / 2, top + fine, torch.full_like(top, NEG))
        return torch.cat([torch.zeros(1, W, 1, device=a.device), s], -1), cand


class DepRel(nn.Module):
    """``rel_dep [1,W,d], rel_head [1,W+1,d], head [1,W]`` (0 = root, j+1 =
    word j) -> DEP label logits ``[1,W,labels]``."""

    def __init__(self, model: V6Model):
        super().__init__()
        self.rel = model.rel

    def forward(self, rel_dep, rel_head, head):
        hrep = torch.gather(rel_head, 1, head.unsqueeze(-1).expand(-1, -1, rel_head.size(-1)))
        return self.rel.paired(rel_dep, hrep)


class SrlRoles(nn.Module):
    """``words [F,L,H]`` (each frame's sentence, left-aligned), ``pred [F]``,
    ``mask [F,L]`` -> role logits ``[F,L,tags]``."""

    def __init__(self, model: V6Model):
        super().__init__()
        self.head = model.srl_ctx

    def forward(self, words, pred, mask):
        """``SrlContextHead.forward`` through ``encoder_layers``."""
        hd = self.head
        words = words * mask.unsqueeze(-1)
        pos = torch.arange(words.size(1), device=words.device).unsqueeze(0)
        x = hd.proj(words) + hd.is_pred((pos == pred.unsqueeze(1)).long()) \
            + hd.rel((pos - pred.unsqueeze(1)).clamp(-hd.max_rel, hd.max_rel) + hd.max_rel)
        h = encoder_layers(hd.enc, x, ~mask)
        hp = h[torch.arange(h.size(0), device=h.device), pred].unsqueeze(1).expand_as(h)
        return hd.out(torch.cat([h, hp], -1))


class CorefSpans(nn.Module):
    """``coref_words [1,W,H]``, mention head words ``heads [M]``,
    ``sent_of_word [1,W]`` -> start/end logits ``[M,2r+1,2]``, positions."""

    def __init__(self, model: V6Model):
        super().__init__()
        self.c = model.coref

    def forward(self, coref_words, heads, sent_of_word):
        """``CorefHead.spans`` with the relative-position embeddings broadcast
        over the mentions instead of expanded to a traced count."""
        c, a = self.c, coref_words
        W = a.size(1)
        off = torch.arange(-c.r, c.r + 1, device=a.device)
        pos = heads.unsqueeze(1) + off
        inb = (pos >= 0) & (pos < W)
        posc = pos.clamp(0, W - 1)
        sow = sent_of_word[0]
        same = inb & (sow[posc] == sow[heads].unsqueeze(1))
        aj = a[0][posc]                                                     # [M,2r+1,H]
        ah = a[0][heads].unsqueeze(1).expand_as(aj)
        ones = torch.ones_like(heads, dtype=a.dtype).view(-1, 1, 1)
        rp = c.rel_pos(off + c.r).to(a.dtype).unsqueeze(0) * ones
        x = c.span(torch.cat([ah, aj, rp], -1))
        x = x * same.unsqueeze(-1)
        lg = c.conv(x.transpose(1, 2)).transpose(1, 2).float()
        return lg.masked_fill(~same.unsqueeze(-1), NEG), pos


class Label(nn.Module):
    """``label_ids, label_mask [K,L]`` -> ``label_emb [K,label_dim]``: the
    label texts through the encoder with the label adapter merged."""

    def __init__(self, model: V6Model, unmerged: bool = False):
        super().__init__()
        self.enc = (lora_encoder if unmerged else merged_encoder)(model, model.label_lora)
        self.label_enc = model.label_enc

    def forward(self, label_ids, label_mask):
        out = self.enc(input_ids=label_ids, attention_mask=_mask(self.enc, label_mask))
        return self.label_enc(out.last_hidden_state, label_mask)


class TypeLabel(nn.Module):
    """As ``Label``, through the entity-type label path (``type_label_lora``,
    ``type_label_enc``): models whose entity types and relations read their
    label texts through different adapters (the v8 tiny: the v7.1 tiny's
    type path grafted beside its own relation path)."""

    def __init__(self, model: V6Model, unmerged: bool = False):
        super().__init__()
        self.enc = (lora_encoder if unmerged else merged_encoder)(model, model.type_label_lora)
        self.label_enc = model.type_label_enc

    def forward(self, label_ids, label_mask):
        out = self.enc(input_ids=label_ids, attention_mask=_mask(self.enc, label_mask))
        return self.label_enc(out.last_hidden_state, label_mask)


def pair_inputs(r, raw, att, men_pos, men_ent, ent_ids, pair_h, pair_t):
    """The relation module's pair inputs for one pass (``pair_features``):
    each entity's log-sum-exp over its mentions' marker vectors, and each
    pair's context from the last layer's attention. ``raw [1,T,H]``, ``att
    [1,heads,T,T]`` -> ``hs, ts, rs [P,H]``, ``ent [E,H]``."""
    seq, att = raw[0].float(), att[0].float()
    ok = men_pos >= 0
    pc = men_pos.clamp(min=0)
    member = (men_ent.unsqueeze(0) == ent_ids.unsqueeze(1)) & ok.unsqueeze(0)   # [E,M]
    m_emb = seq[pc].masked_fill(~ok.unsqueeze(1), -1e4)
    e_max = torch.where(member.unsqueeze(-1), m_emb.unsqueeze(0),
                        torch.full_like(m_emb, -1e4).unsqueeze(0)).amax(1)
    e_max = torch.maximum(e_max, torch.full_like(e_max, -1e4))
    ex = torch.exp(m_emb - e_max[men_ent]) * ok.unsqueeze(1).float()
    ent = e_max + torch.log((member.float() @ ex).clamp(min=1e-30))
    ent = torch.where(ent > -1e3, ent, torch.zeros_like(ent))
    cnt = member.float().sum(1).clamp(min=1)
    m_att = att[:, pc].transpose(0, 1)
    e_att = (member.float() @ m_att.reshape(m_att.size(0), -1)).view(
        -1, att.size(0), att.size(-1)) / cnt.view(-1, 1, 1)
    ht = (e_att[pair_h] * e_att[pair_t]).mean(1)
    ht = ht / (ht.sum(1, keepdim=True) + 1e-5)
    return ent[pair_h], ent[pair_t], ht @ seq, ent


class Verifier3Graph(nn.Module):
    """The list verifier (plan r4 V3), one pass: ``ids, mask [1,T]`` (the
    chunk with its mentions marked, then the candidate list and legend),
    ``men_pos, men_ent [M]``, ``ent_ids [E]``, per slot ``pair_h, pair_t,
    seg_a, seg_b [P]`` (the slot's subwords ``[seg_a, seg_b)``) -> verdict
    logits ``[P,8]``. The full form's own encoder copy with the verifier's
    adapter folded in; head, tail, pair context and the slot's mean."""

    def __init__(self, ver):
        super().__init__()
        base = ver.own if ver.own is not None else ver.base
        self.enc = merged_encoder(base, ver.ver)
        self.head = ver.head

    def forward(self, ids, mask, men_pos, men_ent, ent_ids, pair_h, pair_t, seg_a, seg_b):
        out = self.enc(input_ids=ids, attention_mask=_mask(self.enc, mask), output_attentions=True)
        raw, att = out.last_hidden_state, out.attentions[-1]
        hs, ts, rs, _ = pair_inputs(None, raw, att, men_pos, men_ent, ent_ids, pair_h, pair_t)
        cs = torch.cumsum(raw[0].float(), 0)                                  # [T,H]
        zero = torch.zeros_like(cs[0]).unsqueeze(0)
        cs0 = torch.cat([zero, cs], 0)                                        # cs0[i] = sum of the first i
        cand = (cs0[seg_b] - cs0[seg_a]) / (seg_b - seg_a).clamp(min=1).unsqueeze(-1).float()
        return self.head(torch.cat([hs.float(), ts.float(), rs.float(), cand], -1)).float()


class Span(nn.Module):
    """``span_words [1,W,H]``, candidate spans ``start, end [N]`` (end
    exclusive), ``type_emb [K,label_dim]`` -> logits ``[N,K+1]`` (column 0
    the threshold)."""

    def __init__(self, model: V6Model):
        super().__init__()
        self.span = model.span

    def forward(self, span_words, start, end, type_emb):
        batch = {"span_batch": torch.zeros_like(start), "span_start": start, "span_end": end}
        return self.span(span_words, batch, type_emb)


class Marker(nn.Module):
    """The relation pass over the marker text. ``rm_input_ids,
    rm_attention_mask [1,T]``; each mention's start-marker position
    ``men_pos [M]`` (-1: past the limit) and entity ``men_ent [M]``;
    ``ent_ids [E]`` (0..E-1); ``pair_h, pair_t [P]``; ``label_emb
    [K,label_dim]``.

    Out: ``logits [P,K+1]`` (column 0 the threshold), ``pair [P,d]``,
    ``labels [K,d]`` (after the label-to-document attention) and ``ent
    [E,H]``: the fact attribute head's inputs."""

    def __init__(self, model: V6Model, unmerged: bool = False):
        super().__init__()
        self.enc = (lora_encoder if unmerged else merged_encoder)(model, model.rel_lora)
        self.r = model.relation

    def forward(self, rm_input_ids, rm_attention_mask, men_pos, men_ent, ent_ids, pair_h, pair_t,
                label_emb):
        r = self.r
        out = self.enc(input_ids=rm_input_ids, attention_mask=_mask(self.enc, rm_attention_mask),
                       output_attentions=True)
        raw, att = out.last_hidden_state, out.attentions[-1]
        seq, att = raw[0].float(), att[0].float()                          # [T,H], [heads,T,T]
        ok = men_pos >= 0
        pc = men_pos.clamp(min=0)
        member = (men_ent.unsqueeze(0) == ent_ids.unsqueeze(1)) & ok.unsqueeze(0)   # [E,M]
        m_emb = seq[pc].masked_fill(~ok.unsqueeze(1), -1e4)                # [M,H]
        e_max = torch.where(member.unsqueeze(-1), m_emb.unsqueeze(0),
                            torch.full_like(m_emb, -1e4).unsqueeze(0)).amax(1)
        e_max = torch.maximum(e_max, torch.full_like(e_max, -1e4))
        ex = torch.exp(m_emb - e_max[men_ent]) * ok.unsqueeze(1).float()
        ent = e_max + torch.log((member.float() @ ex).clamp(min=1e-30))
        ent = torch.where(ent > -1e3, ent, torch.zeros_like(ent))
        cnt = member.float().sum(1).clamp(min=1)
        m_att = att[:, pc].transpose(0, 1)                                 # [M,heads,T]
        e_att = (member.float() @ m_att.reshape(m_att.size(0), -1)).view(
            -1, att.size(0), att.size(-1)) / cnt.view(-1, 1, 1)
        ht = (e_att[pair_h] * e_att[pair_t]).mean(1)
        ht = ht / (ht.sum(1, keepdim=True) + 1e-5)
        rs = ht @ seq
        hs, ts = ent[pair_h], ent[pair_t]
        zs = torch.tanh(r.head_extractor(torch.cat([hs, rs], -1)))
        zo = torch.tanh(r.tail_extractor(torch.cat([ts, rs], -1)))
        pr = r.pair(torch.cat([zs, zo, zs * zo], -1)).float()
        q = r.lab_in(label_emb).unsqueeze(0)
        if not r.xattn_off:
            doc = r.doc_proj(raw)
            pad = rm_attention_mask == 0
            for blk in r.xattn:                       # LabelXBlock.forward through mha
                q = q + torch.tanh(blk.g_att) * mha(blk.att, blk.n1(q), doc, doc, pad)
                q = q + torch.tanh(blk.g_ff) * blk.ff(blk.n2(q))
        q = q[0].float()
        scale = torch.exp(r.log_scale.float()) / r.d ** 0.5
        bias = r.bias(q).float().squeeze(-1)
        logits = torch.cat([((pr @ r.th.float()) * scale).unsqueeze(1),
                            (pr @ q.T) * scale + bias], 1)
        return logits, pr, q, ent


class Attr(nn.Module):
    """Facts kept: ``pair [A,d]``, ``labels [A,d]`` (each fact's relation
    vector), the window's ``ent [E,H]`` -> polarity ``[A,2]``, modality
    ``[A,6]``, holder and time pointers ``[A,E+1]`` (column 0: none)."""

    def __init__(self, model: V6Model):
        super().__init__()
        self.attr = model.attr

    def forward(self, pair, labels, ent):
        same = torch.ones(pair.size(0), ent.size(0), dtype=torch.bool, device=pair.device)
        o = self.attr.score(pair, labels, ent, same)
        return o["polarity"], o["modality"], o["holder"], o["time"]


class HalfEncoder(nn.Module):
    """An encoder copy run in fp16, its outputs returned in fp32 (the heads
    stay fp32): the FP16 export. The encoders' own code keeps normalisation
    in fp32, which UltraBERT's large activations (up to ~3,800 in the
    residual stream) need."""

    def __init__(self, enc: nn.Module):
        super().__init__()
        self.enc = enc.half()
        self.config = enc.config

    def forward(self, **kw):
        from types import SimpleNamespace
        o = self.enc(**kw)
        f = lambda t: None if t is None else tuple(x.float() for x in t)
        return SimpleNamespace(last_hidden_state=o.last_hidden_state.float(),
                               hidden_states=f(getattr(o, "hidden_states", None)),
                               attentions=f(getattr(o, "attentions", None)))


def halve(graph: nn.Module) -> nn.Module:
    """``graph`` with its encoder copy in fp16 (graphs without one unchanged)."""
    if hasattr(graph, "enc"):
        graph.enc = HalfEncoder(graph.enc)
    return graph


GRAPHS = {"plain": Plain, "dep_rel": DepRel, "srl_roles": SrlRoles, "coref_spans": CorefSpans,
          "label": Label, "span": Span, "marker": Marker, "attr": Attr}
# graphs a model has only when it has the part: the v8 tiny's type label path
OPTIONAL = {"type_label": (TypeLabel, lambda m: getattr(m, "type_label_lora", None) is not None)}

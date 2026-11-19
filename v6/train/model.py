"""Encoder + the phase-1 heads, over one pass of a window.

Phase 1 is ten heads: POS, morph, lemma, NER, DEP arc, DEP label, SRL
predicate, SRL role, CLS and sentiment. Coref and relations are phase 2,
trained from a phase-1 checkpoint (TRAINING.md §4, §8).

Shapes follow v5's conventions, reimplemented rather than imported:

- a **ScalarMix** per head over every encoder layer, so a head that wants
  surface form and one that wants semantics need not share a layer. Each
  layer is layer-normalised before mixing: Ettin's residual stream is not
  normalised between layers (hidden-state RMS rises to 166 in Ettin-400M and
  17 in Ettin-1B, against ~1 throughout DeBERTa), so an unnormalised mix is
  dominated by the loudest layers whatever its weights say, and the heads
  start from losses of 9-11 where ln(classes) is 3-6. The same treatment is
  a no-op for DeBERTa, so it does not tilt the comparison;
- a word is its **first subword**, and every head works at word level;
- the **cascade** feeds detached POS probabilities into NER and POS + NER
  into DEP, so heads train independently but read upstream predictions;
- **DEP** is Dozat-Manning biaffine, with a learned root in column 0 and
  candidate heads restricted to the word's own sentence;
- **SRL** scores every predicate in one pass (MODEL_CHANGES.md §1): a
  predicate flag per word, then a biaffine between each predicate and the
  words of its sentence. Training scores gold predicates; inference scores
  predicted ones.

Label scores are computed for one head per word -- the gold head in
training, the predicted one at inference -- rather than the full
``[W, W, 53]`` tensor, which at 1,024 words is most of the memory.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IGNORE

NEG = -1e4          # fits bf16; large enough to zero a softmax entry


# ── dependency trees ────────────────────────────────────────────────
def _cycle(heads) -> list[int] | None:
    """A cycle in a head array (node 0 = root, never a dependent), or None."""
    state = [0] * len(heads)                  # 0 new, 1 on the current path, 2 done
    for start in range(1, len(heads)):
        path, j = [], start
        while j > 0 and state[j] == 0:
            state[j] = 1
            path.append(j)
            j = int(heads[j])
        if j > 0 and state[j] == 1:
            return path[path.index(j):]
        for k in path:
            state[k] = 2
    return None


def _chu_liu_edmonds(S):
    """Maximum spanning arborescence. ``S[d, h]`` scores head h for dependent
    d, node 0 the root (its row unused). Returns heads, ``heads[0] = -1``."""
    import numpy as np
    N = S.shape[0]
    heads = S.argmax(1)
    heads[0] = -1
    cyc = _cycle(heads)
    if cyc is None:
        return heads
    inC = set(cyc)
    rest = [i for i in range(N) if i not in inC]  # root first
    c = len(rest)
    S2 = np.full((c + 1, c + 1), -np.inf)
    S2[:c, :c] = S[np.ix_(rest, rest)]
    held = S[cyc, heads[cyc]]
    enter = S[np.ix_(cyc, rest)] - held[:, None]   # [|C|, c]: break the cycle at its entry
    S2[c, :c] = enter.max(0)
    leave = S[np.ix_(rest, cyc)]                   # [c, |C|]
    S2[:c, c] = leave.max(1)
    np.fill_diagonal(S2, -np.inf)
    sub = _chu_liu_edmonds(S2)
    out = heads.copy()
    for k, d in enumerate(rest):
        if d == 0:
            continue
        out[d] = cyc[leave[k].argmax()] if sub[k] == c else rest[sub[k]]
    h = sub[c]
    out[cyc[enter[:, h].argmax()]] = rest[h]
    return out


def tree_heads(S):
    """Best tree with exactly one word attached to the root (UD's rule): if
    the unconstrained tree has several, each is tried as the only one."""
    import numpy as np
    heads = _chu_liu_edmonds(S)
    roots = [i for i in range(1, len(heads)) if heads[i] == 0]
    if len(roots) <= 1:
        return heads
    best, best_score = heads, -np.inf
    for r in roots:
        T = S.copy()
        T[1:, 0] = -np.inf
        T[r, 0] = S[r, 0]
        h = _chu_liu_edmonds(T)
        score = T[np.arange(1, len(h)), h[1:]].sum()
        if score > best_score:
            best, best_score = h, score
    return best


def decode_trees(arc: torch.Tensor, sent: torch.Tensor, wm: torch.Tensor) -> torch.Tensor:
    """Per sentence of each window, the maximum spanning tree over the arc
    scores ``[B, W, W+1]`` (column 0 = root, j+1 = word j). Returns head
    columns ``[B, W]`` like ``arc.argmax(-1)``; words outside any sentence
    keep the argmax."""
    import numpy as np
    out = arc.argmax(-1)
    lp = torch.log_softmax(arc.float(), -1).cpu().numpy()
    sent_np, wm_np, res = sent.cpu().numpy(), wm.cpu().numpy(), out.cpu().numpy()
    for b in range(arc.size(0)):
        for s in np.unique(sent_np[b][wm_np[b] & (sent_np[b] >= 0)]):
            w = np.nonzero((sent_np[b] == s) & wm_np[b])[0]
            n = len(w)
            S = np.full((n + 1, n + 1), -np.inf)
            S[1:, 0] = lp[b, w, 0]
            S[1:, 1:] = lp[b][np.ix_(w, w + 1)]
            np.fill_diagonal(S, -np.inf)
            h = tree_heads(S)
            res[b, w] = np.where(h[1:] == 0, 0, w[np.maximum(h[1:] - 1, 0)] + 1)
    return torch.from_numpy(res).to(arc.device)


class ScalarMix(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(n))
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, layers: tuple[torch.Tensor, ...]) -> torch.Tensor:
        w = torch.softmax(self.weights, dim=0)
        return self.scale * sum(wi * li for wi, li in zip(w, layers))


def mlp(i: int, o: int, p: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU(), nn.Dropout(p))


def classifier(i: int, hidden: int, o: int, p: float) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(i), nn.Linear(i, hidden), nn.GELU(),
                         nn.Dropout(p), nn.Linear(hidden, o))


class Bilinear(nn.Module):
    """``x^T U_l y + w_l . [x; y] + b_l`` for each label ``l``."""

    def __init__(self, d: int, labels: int):
        super().__init__()
        self.U = nn.Parameter(torch.zeros(labels, d, d))
        self.lin = nn.Linear(2 * d, labels)
        nn.init.xavier_uniform_(self.U)

    def pairwise(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """``x [B, N, d]``, ``y [B, M, d]`` -> ``[B, N, M, labels]``."""
        s = torch.einsum("bnd,lde,bme->bnml", x, self.U, y)
        a, b = self.lin.weight[:, :x.size(-1)], self.lin.weight[:, x.size(-1):]
        return s + (x @ a.T).unsqueeze(2) + (y @ b.T).unsqueeze(1) + self.lin.bias

    def paired(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Elementwise pairs: ``x, y [..., d]`` -> ``[..., labels]``."""
        return torch.einsum("...d,lde,...e->...l", x, self.U, y) \
            + self.lin(torch.cat([x, y], -1))

    def against(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """One ``x [F, d]`` against many ``y [F, W, d]`` -> ``[F, W, labels]``.

        Contracts ``x`` with ``U`` first. Left to a generic einsum, the
        ``[F, W, d, d, labels]`` order costs ~400 GFLOP per SRL batch.
        """
        xu = torch.einsum("fd,lde->fle", x, self.U)
        a, b = self.lin.weight[:, :x.size(-1)], self.lin.weight[:, x.size(-1):]
        return torch.einsum("fwe,fle->fwl", y, xu) + (x @ a.T).unsqueeze(1) \
            + y @ b.T + self.lin.bias


def _dist_bucket(d: torch.Tensor) -> torch.Tensor:
    """0,1,2,3,4 exact, then 5-7, 8-15, 16-31, 32-63, 64+ -> 10 buckets."""
    d = d.clamp(min=0)
    log = torch.floor(torch.log2(d.clamp(min=1).float())).long()
    return torch.where(d < 5, d, (log + 3).clamp(max=9))


def context_layer(H: int, n: int, p: float) -> nn.Module | None:
    """``n`` pre-norm transformer layers over words, for a head on a frozen
    encoder: feed-forward heads transform each word alone, and a frozen
    encoder never adapts its context to the task. ``None`` when ``n`` is 0."""
    if not n:
        return None
    layer = nn.TransformerEncoderLayer(H, nhead=max(1, H // 64), dim_feedforward=4 * H,
                                       dropout=p, activation="gelu", batch_first=True,
                                       norm_first=True)
    return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)


def contextualise(ctx: nn.Module | None, words: torch.Tensor, word_mask: torch.Tensor):
    if ctx is None:
        return words
    return ctx(words, src_key_padding_mask=~word_mask)


class CorefHead(nn.Module):
    """Word-level coreference, as wl-coref (Dobrovolskii 2021) builds it.

    A word is an attention-weighted average of its subwords. Antecedents are
    scored between words: a bilinear coarse score keeps the top ``k`` earlier
    words, and a feed-forward scorer over ``[a_i, a_j, a_i*a_j, distance]``
    adds to it. Column 0 of the result is the dummy "no antecedent" at 0. The
    span predictor grows each mention's head word into its span: a
    feed-forward net over ``[head, word, offset]`` for the words within
    ``span_radius`` in the head's sentence, then two width-3 convolutions so a
    boundary sees its neighbours. Widths and dropout are wl-coref's; the
    genre and speaker features are not, the corpus has neither.
    """

    def __init__(self, H: int, k: int = 50, span_radius: int = 32, p: float = 0.3,
                 context: int = 0):
        super().__init__()
        self.k, self.r = k, span_radius
        self.drop = nn.Dropout(p)
        self.attn = nn.Linear(H, 1)
        self.context = context_layer(H, context, 0.1)
        self.coarse = nn.Linear(H, H)
        self.dist = nn.Embedding(10, 32)
        self.fine = nn.Sequential(nn.Linear(3 * H + 32, H), nn.LeakyReLU(), nn.Dropout(p),
                                  nn.Linear(H, 1))
        self.rel_pos = nn.Embedding(2 * span_radius + 1, 64)
        self.span = nn.Sequential(nn.Linear(2 * H + 64, H), nn.ReLU(), nn.Dropout(p),
                                  nn.Linear(H, 256), nn.ReLU(), nn.Dropout(p),
                                  nn.Linear(256, 64))
        self.conv = nn.Sequential(nn.Conv1d(64, 4, 3, 1, 1), nn.Conv1d(4, 2, 3, 1, 1))

    def words(self, h, first, word_mask, attention_mask):
        """``[B,W,H]`` from subword states ``h [B,T,H]``: a word's subwords run
        from its first to the next represented word's first (or the last real
        subword before [SEP])."""
        B, T, _ = h.shape
        W = first.size(1)
        last = attention_mask.sum(1, keepdim=True) - 1                     # [SEP]
        f = torch.where(word_mask, first, last.expand(-1, W))
        nxt = torch.cat([f[:, 1:], last], 1)
        nxt = torch.flip(torch.cummin(torch.flip(nxt, [1]), 1).values, [1])
        t = torch.arange(T, device=h.device).view(1, 1, T)
        inside = (t >= f.unsqueeze(-1)) & (t < nxt.unsqueeze(-1)) & word_mask.unsqueeze(-1)
        sc = self.attn(h).float().squeeze(-1).unsqueeze(1)                # [B,1,T]
        att = sc.masked_fill(~inside, NEG).softmax(-1)
        att = att * inside.any(-1, keepdim=True)                           # padding -> 0
        w = torch.bmm(att.to(h.dtype), h)
        return contextualise(self.context, self.drop(w), word_mask)

    def antecedents(self, a, word_mask):
        """``(scores [B,W,k+1], cand [B,W,k])``; invalid = NEG."""
        B, W, D = a.shape
        coarse = (self.drop(self.coarse(a)) @ a.transpose(1, 2)) / D ** 0.5   # [B,W,W]
        i = torch.arange(W, device=a.device)
        ok = (i.view(1, W, 1) > i.view(1, 1, W)) & word_mask.unsqueeze(1) \
            & word_mask.unsqueeze(2)
        coarse = coarse.float().masked_fill(~ok, NEG)
        k = min(self.k, W)
        top, cand = coarse.topk(k, dim=-1)                              # [B,W,k]
        aj = torch.gather(a.unsqueeze(1).expand(B, W, W, D), 2,
                          cand.unsqueeze(-1).expand(B, W, k, D))
        ai = a.unsqueeze(2).expand_as(aj)
        dist = self.dist(_dist_bucket(i.view(1, W, 1) - cand)).to(a.dtype)
        fine = self.fine(torch.cat([ai, aj, ai * aj, dist], -1)).squeeze(-1).float()
        valid = top > NEG / 2
        s = torch.where(valid, top + fine, torch.full_like(top, NEG))
        dummy = torch.zeros(B, W, 1, device=a.device)
        return torch.cat([dummy, s], -1), cand

    def spans(self, a, batch_idx, heads, sent_of_word):
        """Start/end logits ``[M, 2r+1, 2]`` over positions ``head-r .. head+r``
        in the head's sentence, and those positions."""
        W = a.size(1)
        off = torch.arange(-self.r, self.r + 1, device=a.device)
        pos = heads.unsqueeze(1) + off                                  # [M,2r+1]
        inb = (pos >= 0) & (pos < W)
        posc = pos.clamp(0, W - 1)
        same = inb & (sent_of_word[batch_idx.unsqueeze(1), posc] ==
                      sent_of_word[batch_idx, heads].unsqueeze(1))
        aj = a[batch_idx.unsqueeze(1), posc]                            # [M,2r+1,H]
        ah = a[batch_idx, heads].unsqueeze(1).expand_as(aj)
        rp = self.rel_pos(off + self.r).to(a.dtype).expand(len(heads), -1, -1)
        x = self.span(torch.cat([ah, aj, rp], -1))
        x = x * same.unsqueeze(-1)                     # outside the sentence: zeros, as padding
        lg = self.conv(x.transpose(1, 2)).transpose(1, 2).float()      # [M,2r+1,2]
        return lg.masked_fill(~same.unsqueeze(-1), NEG), pos


class RelationHead(nn.Module):
    """ATLOP-style document relation extraction over entity clusters.

    An entity is the log-sum-exp of its mentions' first-word vectors. ATLOP's
    localized context pooling reads the encoder's attention; this learns a
    pair-specific attention over the window instead, computed per window so
    no ``[pairs, words, d]`` tensor exists. Grouped bilinear over the
    relations, with column 0 the adaptive threshold class.
    """

    def __init__(self, H: int, n_rel: int, d: int = 768, block: int = 64, p: float = 0.1,
                 context: int = 0, pool: str = "first"):
        super().__init__()
        self.block = block
        # A mention as its first word ("first"), or the mean over its words
        # ("mean") -- ATLOP's marker token stands for the whole span.
        self.pool = pool
        self.context = context_layer(H, context, p)
        self.proj = mlp(H, d, p)
        self.q = nn.Linear(2 * d, d)
        self.kp = nn.Linear(d, d)
        self.head_ext = nn.Linear(2 * d, d)
        self.tail_ext = nn.Linear(2 * d, d)
        self.bilinear = nn.Linear(d * block, n_rel + 1)

    def forward(self, words, batch):
        x = self.proj(contextualise(self.context, words, batch["word_mask"]))  # [B,W,d]
        E = len(batch["ent_batch"])
        if E == 0 or len(batch["pair_h"]) == 0:
            return x.new_zeros(0, self.bilinear.out_features), None
        mb = batch["ent_batch"][batch["men_ent"]]
        if self.pool == "mean":
            cs = torch.cat([torch.zeros_like(x[:, :1]), x.float().cumsum(1)], 1)   # [B,W+1,d]
            n = (batch["men_end"] - batch["men_start"]).clamp(min=1).unsqueeze(1).float()
            men = (cs[mb, batch["men_end"]] - cs[mb, batch["men_start"]]) / n        # [Mm,d]
        else:
            men = x[mb, batch["men_start"]].float()                                  # [Mm,d]
        # log-sum-exp per entity, via a max shift for stability
        ent_max = torch.full((E, men.size(1)), -1e4, device=x.device)
        ent_max = ent_max.scatter_reduce(0, batch["men_ent"].unsqueeze(1).expand_as(men),
                                         men, reduce="amax", include_self=True)
        ex = torch.exp(men - ent_max[batch["men_ent"]])
        ent = torch.zeros(E, men.size(1), device=x.device).index_add_(0, batch["men_ent"], ex)
        ent = ent_max + torch.log(ent.clamp(min=1e-30))
        eh, et = ent[batch["pair_h"]], ent[batch["pair_t"]]
        ctx = torch.zeros_like(eh)
        keys = self.kp(x).float()
        qs = self.q(torch.cat([eh, et], -1).to(x.dtype)).float()
        wm = batch["word_mask"]
        evid = "pair_ev_ok" in batch and bool(batch["pair_ev_ok"].any())
        sent_att = (torch.zeros(len(eh), batch["pair_evidence"].size(1), device=x.device)
                    if evid else None)
        for b in batch["pair_batch"].unique().tolist():
            sel = batch["pair_batch"] == b
            att = (qs[sel] @ keys[b].T) / keys.size(-1) ** 0.5             # [Pb,W]
            att = att.masked_fill(~wm[b].unsqueeze(0), NEG).softmax(-1)
            ctx[sel] = (att @ x[b].float()).to(ctx.dtype)   # autocast returns bf16
            if evid and batch["pair_ev_ok"][sel].any():
                # The pair's attention summed per sentence (DREEAM).
                sw = batch["sent_of_word"][b]
                onehot = F.one_hot(sw.clamp(min=0), sent_att.size(1)).float() \
                    * (sw >= 0).unsqueeze(-1)
                sent_att[sel] = (att @ onehot).to(sent_att.dtype)
        zs = torch.tanh(self.head_ext(torch.cat([eh, ctx], -1)))
        zo = torch.tanh(self.tail_ext(torch.cat([et, ctx], -1)))
        P, d = zs.shape
        b1 = zs.view(P, d // self.block, self.block)
        b2 = zo.view(P, d // self.block, self.block)
        bl = (b1.unsqueeze(3) * b2.unsqueeze(2)).view(P, d * self.block)
        return self.bilinear(bl).float(), sent_att                      # [P, R+1]


class MarkerRelationHead(nn.Module):
    """ATLOP (Zhou et al. 2021), ported from its ``model.py``, over the marker
    pass: the document encoded with ``*`` around every entity mention.

    A mention is its start marker's last-layer vector; an entity, the
    log-sum-exp of its mentions'. Localized context pooling: each entity's
    last-layer attention is the mean over its start markers' attention rows;
    a pair's context is the encoder output weighted by the product of the two
    entities' attentions, averaged over heads. Head and tail extractors and the
    grouped bilinear are ATLOP's (768 wide, blocks of 64). The pooled
    attention, summed per sentence, is what DREEAM's evidence term supervises.
    """

    def __init__(self, H: int, n_rel: int, emb: int = 768, block: int = 64):
        super().__init__()
        self.emb, self.block = emb, block
        self.head_extractor = nn.Linear(2 * H, emb)
        self.tail_extractor = nn.Linear(2 * H, emb)
        self.bilinear = nn.Linear(emb * block, n_rel + 1)

    def forward(self, seq, att, batch):
        """``seq [B,T,H]`` last hidden layer, ``att [B,heads,T,T]`` last-layer
        attention. Returns ``(logits [P, R+1], sentence attention [P, S] or None)``."""
        if len(batch["ent_batch"]) == 0 or len(batch["pair_h"]) == 0:
            return seq.new_zeros(0, self.bilinear.out_features), None
        bl, sent_att = self.pair_features(seq, att, batch)
        return self.bilinear(bl).float(), sent_att

    def pair_features(self, seq, att, batch):
        """``(bl [P, emb*block], sentence attention)``: everything up to the
        grouped bilinear's input, shared with the label-conditioned head."""
        E = len(batch["ent_batch"])
        seq = seq.float()
        mb = batch["ent_batch"][batch["men_ent"]]
        pos = batch["rm_men_pos"]
        ok = pos >= 0
        pc = pos.clamp(min=0)
        m_emb = seq[mb, pc]                                              # [M,H]
        m_att = att[mb, :, pc].float()                                   # [M,heads,T]
        ent_idx = batch["men_ent"]
        # log-sum-exp over each entity's mentions (missing ones excluded)
        m_emb = m_emb.masked_fill(~ok.unsqueeze(1), -1e4)
        e_max = torch.full((E, seq.size(-1)), -1e4, device=seq.device).scatter_reduce(
            0, ent_idx.unsqueeze(1).expand_as(m_emb), m_emb, reduce="amax", include_self=True)
        ex = torch.exp(m_emb - e_max[ent_idx]) * ok.unsqueeze(1)
        ent = e_max + torch.log(torch.zeros(E, seq.size(-1), device=seq.device)
                                .index_add_(0, ent_idx, ex).clamp(min=1e-30))
        ent = torch.where(ent > -1e3, ent, torch.zeros_like(ent))       # no usable mention
        cnt = torch.zeros(E, device=seq.device).index_add_(0, ent_idx, ok.float()).clamp(min=1)
        e_att = torch.zeros(E, *m_att.shape[1:], device=seq.device).index_add_(
            0, ent_idx, m_att * ok.view(-1, 1, 1)) / cnt.view(-1, 1, 1)  # [E,heads,T]
        hs, ts = ent[batch["pair_h"]], ent[batch["pair_t"]]
        rs = torch.zeros_like(hs)
        evid = "pair_ev_ok" in batch and bool(batch["pair_ev_ok"].any())
        S = batch["pair_evidence"].size(1) if evid else 0
        sent_att = torch.zeros(len(hs), S, device=seq.device) if evid else None
        for b in batch["pair_batch"].unique().tolist():
            sel = batch["pair_batch"] == b
            ht = (e_att[batch["pair_h"][sel]] * e_att[batch["pair_t"][sel]]).mean(1)   # [Pb,T]
            ht = ht / (ht.sum(1, keepdim=True) + 1e-5)
            rs[sel] = (ht @ seq[b]).to(rs.dtype)            # autocast returns bf16
            if evid and batch["pair_ev_ok"][sel].any():
                ts_ = batch["rm_sent_of_tok"][b]
                onehot = F.one_hot(ts_.clamp(min=0), S).float() * (ts_ >= 0).unsqueeze(-1)
                sent_att[sel] = (ht @ onehot).to(sent_att.dtype)
        self._ent = ent                                  # [E,H], read by the fact attribute head
        self._pair_in = (hs, ts, rs)                     # [P,H] each: what the pair vector is built from (probes)
        zs = torch.tanh(self.head_extractor(torch.cat([hs, rs], -1)))
        zo = torch.tanh(self.tail_extractor(torch.cat([ts, rs], -1)))
        if getattr(self, "_parts", False):
            return (zs, zo), sent_att
        P = zs.size(0)
        b1 = zs.view(P, self.emb // self.block, self.block)
        b2 = zo.view(P, self.emb // self.block, self.block)
        bl = (b1.unsqueeze(3) * b2.unsqueeze(2)).view(P, self.emb * self.block)
        return bl, sent_att


class LabelRelationHead(MarkerRelationHead):
    """ATLOP's head with the relation inventory as input: each relation is a
    vector from the label pass (its name and description, read by the
    encoder), so a caller can ask for relations the model never trained on.

    The grouped bilinear's fixed ``[R+1]`` projection becomes ``p =
    pair_proj(bl)`` scored against ``q_r = label_proj(e_r)``, plus a per-label
    bias predicted from ``e_r``; ATLOP's adaptive threshold becomes a learned
    vector ``th`` scored the same way, so it still moves with each pair.
    Column 0 stays the threshold: logits are ``[P, K+1]`` for the batch's K
    labels, the shape ``atlop_loss`` and decoding already use.
    """

    def __init__(self, H: int, label_dim: int = 1024, dim: int = 1024,
                 emb: int = 768, block: int = 64):
        nn.Module.__init__(self)
        self.emb, self.block = emb, block
        self.head_extractor = nn.Linear(2 * H, emb)
        self.tail_extractor = nn.Linear(2 * H, emb)
        self.pair_proj = nn.Linear(emb * block, dim)
        self.label_proj = nn.Linear(label_dim, dim, bias=False)
        self.label_bias = nn.Linear(label_dim, 1)
        nn.init.zeros_(self.label_bias.weight); nn.init.zeros_(self.label_bias.bias)
        self.th = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.th, std=0.02)

    def forward(self, seq, att, batch, label_emb):
        """``label_emb [K, label_dim]`` for the batch's labels, in column order."""
        K = label_emb.size(0)
        if len(batch["ent_batch"]) == 0 or len(batch["pair_h"]) == 0:
            return seq.new_zeros(0, K + 1), None
        bl, sent_att = self.pair_features(seq, att, batch)
        if getattr(self, "kd_w", None) is not None and self.training:
            # The transplanted ATLOP head, frozen: its logits for every known
            # relation, for the distillation term (``kd_margins``).
            self.kd_logits = (bl @ self.kd_w.T + self.kd_b).float()
        p = self.pair_proj(bl).float()                                   # [P,D]
        q = self.label_proj(label_emb).float()                           # [K,D]
        b = self.label_bias(label_emb).float().squeeze(-1)               # [K]
        logits = torch.cat([(p @ self.th.float()).unsqueeze(1), p @ q.T + b], 1)
        return logits, sent_att

    def keep_teacher(self, bilinear: nn.Linear) -> None:
        """Keep the bilinear being replaced, frozen and unsaved, so training
        can distil from it (``--kd-weight``)."""
        self.register_buffer("kd_w", bilinear.weight.detach().clone(), persistent=False)
        self.register_buffer("kd_b", bilinear.bias.detach().clone(), persistent=False)

    @torch.no_grad()
    def transplant(self, bilinear: nn.Linear, label_emb: torch.Tensor) -> float:
        """Reproduce a trained ATLOP bilinear exactly: ``pair_proj``'s first
        ``R+1`` rows take its weights, ``th`` the threshold column, and
        ``label_proj`` is solved by least squares so the R known labels'
        embeddings land on their own columns. Returns the residual."""
        R1 = bilinear.out_features
        if R1 > self.pair_proj.out_features:
            raise ValueError("pair_proj narrower than the bilinear it replaces")
        if label_emb.size(0) != R1 - 1:
            raise ValueError(f"{label_emb.size(0)} label embeddings for {R1 - 1} relations")
        self.pair_proj.weight.zero_(); self.pair_proj.bias.zero_()
        self.pair_proj.weight[:R1] = bilinear.weight
        self.pair_proj.bias[:R1] = bilinear.bias
        self.th.zero_(); self.th[0] = 1.0
        # Solved in float64 on the CPU (MPS has no float64).
        E = label_emb.detach().float().cpu().double()
        target = torch.zeros(R1 - 1, self.pair_proj.out_features, dtype=torch.float64)
        target[torch.arange(R1 - 1), torch.arange(1, R1)] = 1.0           # label r -> column r+1
        sol = torch.linalg.lstsq(E, target).solution                     # [d, D]
        self.label_proj.weight.copy_(sol.T.float().to(self.label_proj.weight.device))
        self.label_bias.weight.zero_(); self.label_bias.bias.zero_()
        return float((E @ sol - target).abs().max())


def _length_buckets(lens: list[int], max_groups: int = 3, call_cost: int = 256) -> list[list[int]]:
    """Split rows into at most ``max_groups`` groups of similar length,
    minimising padded tokens (rows x longest per group) plus ``call_cost``
    tokens per extra encoder call. Returns row indices per group. The search
    runs over distinct lengths (label texts are capped, so a few dozen)."""
    from collections import Counter
    cnt = Counter(lens)
    vals = sorted(cnt)
    m = len(vals)
    pre = [0]
    for v in vals:
        pre.append(pre[-1] + cnt[v])
    INF = float("inf")
    # best[g][j]: cost of the j shortest distinct lengths in g groups
    best = [[INF] * (m + 1) for _ in range(max_groups + 1)]
    cut = [[0] * (m + 1) for _ in range(max_groups + 1)]
    best[0][0] = 0
    for g in range(1, max_groups + 1):
        for j in range(1, m + 1):
            for i in range(g - 1, j):
                c = best[g - 1][i] + (pre[j] - pre[i]) * vals[j - 1]
                if c < best[g][j]:
                    best[g][j], cut[g][j] = c, i
    g = min(range(1, min(max_groups, m) + 1), key=lambda g: best[g][m] + (g - 1) * call_cost)
    bounds, j = [], m
    while g:
        i = cut[g][j]
        bounds.append((vals[i], vals[j - 1]))
        j, g = i, g - 1
    return [[k for k, n in enumerate(lens) if lo <= n <= hi] for lo, hi in bounds[::-1]]


class LabelEncoder(nn.Module):
    """A relation or entity type as a vector: the encoder's last layer over
    its label text, mean-pooled, normalised and projected."""

    def __init__(self, H: int, label_dim: int = 1024, pool: str = "mean"):
        super().__init__()
        self.norm = nn.LayerNorm(H)
        self.proj = nn.Linear(H, label_dim)
        self.pool = pool
        if pool == "attn":
            # a learned query over the label's tokens: the words that carry
            # the relation (in a description, often a few) can outweigh the rest
            self.score = nn.Linear(H, 1)

    def forward(self, hidden, mask):
        m = mask.unsqueeze(-1).to(hidden.dtype)
        if self.pool == "attn":
            a = self.score(hidden.float()).masked_fill(mask.unsqueeze(-1) == 0, NEG).softmax(1)
            pooled = (a * hidden.float()).sum(1)
        else:
            pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1)
        return self.proj(self.norm(pooled.float()))


class SpanTypeHead(nn.Module):
    """Schema-conditioned entity spans: each candidate span (up to 12 words,
    inside a sentence) scored against entity types read as text, with a
    learned threshold column -- the entity counterpart of
    ``LabelRelationHead``, after GLiNER.

    A span is ``[first word; last word; mean; width]`` through an MLP; a type
    is its label-pass embedding projected into the same space. Logits are
    ``[N, K+1]``, column 0 the threshold, so ``atlop_loss`` (with its schema
    mask) trains it and a type is predicted where it beats the threshold."""

    def __init__(self, H: int, label_dim: int = 1024, dim: int = 768,
                 max_width: int = 12, p: float = 0.1, match: str = "dot"):
        super().__init__()
        self.match = match
        self.width = nn.Embedding(max_width, 64)
        self.span = nn.Sequential(nn.Linear(3 * H + 64, dim), nn.GELU(), nn.Dropout(p),
                                  nn.Linear(dim, dim))
        self.type_proj = nn.Linear(label_dim, dim)
        self.th = nn.Parameter(torch.zeros(dim))
        self.type_bias = nn.Linear(label_dim, 1)
        nn.init.zeros_(self.type_bias.weight)
        nn.init.zeros_(self.type_bias.bias)
        if match == "mlp":
            # A span and a type meet in an MLP rather than a dot product: the
            # failure analysis's frozen-vector heads typed CrossNER's gold spans
            # 2-4 points better this way once trained on many type names. The
            # dot product stays in as a residual, so the head starts from it.
            self.m_span, self.m_type = nn.Linear(dim, 256), nn.Linear(dim, 256)
            self.m_px, self.m_pq = nn.Linear(dim, 128, bias=False), nn.Linear(dim, 128, bias=False)
            self.m_prod = nn.Linear(128, 256, bias=False)
            self.m_out = nn.Linear(256, 1)
            nn.init.zeros_(self.m_out.weight)
            nn.init.zeros_(self.m_out.bias)

    def _mlp_scores(self, x: torch.Tensor, q: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
        """``x [N, dim]`` spans, ``q [K, dim]`` types -> ``[N, K]``, spans in
        chunks so ``N x K x 256`` stays small."""
        a, b = self.m_span(x), self.m_type(q)                          # [N,256], [K,256]
        px, pq = self.m_px(x), self.m_pq(q)                            # [N,128], [K,128]
        out = []
        for k in range(0, len(x), chunk):
            h = a[k:k + chunk, None] + b[None] + self.m_prod(px[k:k + chunk, None] * pq[None])
            out.append(self.m_out(F.gelu(h)).squeeze(-1))
        return torch.cat(out)

    def forward(self, words: torch.Tensor, batch: dict, type_emb: torch.Tensor) -> torch.Tensor:
        """``words [B, W, H]`` (one vector per word), the batch's candidate
        spans (``span_batch``, ``span_start``, ``span_end`` exclusive) and
        ``type_emb [K, label_dim]``."""
        b, s, e = batch["span_batch"], batch["span_start"], batch["span_end"]
        if len(b) == 0:
            return words.new_zeros(0, type_emb.size(0) + 1, dtype=torch.float32)
        w = words.float()
        cs = torch.cat([torch.zeros_like(w[:, :1]), w.cumsum(1)], 1)   # [B, W+1, H]
        n = (e - s).clamp(min=1)
        mean = (cs[b, e] - cs[b, s]) / n.unsqueeze(1).float()
        rep = torch.cat([w[b, s], w[b, e - 1], mean,
                         self.width((n - 1).clamp(max=self.width.num_embeddings - 1)).float()], -1)
        x = self.span(rep.to(words.dtype)).float()                     # [N, dim]
        self._x, self._rep = x, rep                                    # span vectors, for probes
        q = self.type_proj(type_emb.to(self.type_proj.weight.dtype)).float()   # [K, dim]
        bias = self.type_bias(type_emb.to(self.type_bias.weight.dtype)).float().squeeze(-1)
        s = x @ q.T + bias
        if self.match == "mlp":
            s = s + self._mlp_scores(x.to(self.m_span.weight.dtype), q.to(self.m_span.weight.dtype)).float()
        return torch.cat([x @ self.th.float().unsqueeze(1), s], 1)


class LabelXBlock(nn.Module):
    """Labels reading the document: label queries attend over the marker
    pass's tokens, then a feed-forward layer; both added through gates that
    start at zero, so the block starts as the identity and its learned gates
    show how much the model uses it."""

    def __init__(self, d: int, heads: int = 8, p: float = 0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        self.g_att = nn.Parameter(torch.zeros(1))
        self.g_ff = nn.Parameter(torch.zeros(1))

    def forward(self, q, doc, pad):
        a, _ = self.att(self.n1(q), doc, doc, key_padding_mask=pad, need_weights=False)
        q = q + torch.tanh(self.g_att) * a
        return q + torch.tanh(self.g_ff) * self.ff(self.n2(q))


class ZeroShotRelationHead(MarkerRelationHead):
    """The label path for relations named at inference (v6.2,
    ``ZERO_SHOT_HEAD.md``): ATLOP's mention pooling, localised context and
    extractors give each pair a head and a tail vector; an MLP over [head;
    tail; head * tail] makes the pair. Labels, embedded from their text,
    attend over the document (``LabelXBlock``) before being scored against
    the pair; a learned threshold vector is column 0. Logits ``[P, K+1]``.
    ``xattn_off`` skips the cross-attention, for measuring what it adds."""

    def __init__(self, H: int, label_dim: int = 1024, d: int = 768, emb: int = 768,
                 layers: int = 2, heads: int = 8, p: float = 0.1):
        nn.Module.__init__(self)
        self.emb, self.block, self._parts = emb, 64, True
        self.head_extractor = nn.Linear(2 * H, emb)
        self.tail_extractor = nn.Linear(2 * H, emb)
        self.pair = nn.Sequential(nn.Linear(3 * emb, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))
        self.lab_in = nn.Linear(label_dim, d)
        self.doc_proj = nn.Linear(H, d)
        self.xattn = nn.ModuleList([LabelXBlock(d, heads, p) for _ in range(layers)])
        self.th = nn.Parameter(torch.randn(d) * 0.02)
        self.bias = nn.Linear(d, 1)
        nn.init.zeros_(self.bias.weight); nn.init.zeros_(self.bias.bias)
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.d = d
        self.xattn_off = False

    def forward(self, seq, att, batch, label_emb):
        K = label_emb.size(0)
        if len(batch["ent_batch"]) == 0 or len(batch["pair_h"]) == 0:
            return seq.new_zeros(0, K + 1, dtype=torch.float32), None
        (zs, zo), sent_att = self.pair_features(seq, att, batch)
        pr = self.pair(torch.cat([zs, zo, zs * zo], -1).to(self.pair[0].weight.dtype)).float()
        q0 = self.lab_in(label_emb.to(self.lab_in.weight.dtype))                # [K, d]
        B = seq.size(0)
        q = q0.unsqueeze(0).expand(B, K, q0.size(-1))
        if not self.xattn_off:
            doc = self.doc_proj(seq.to(self.doc_proj.weight.dtype))             # [B, T, d]
            pad = batch["rm_attention_mask"] == 0
            for blk in self.xattn:
                q = blk(q, doc, pad)
        q = q.float()
        scale = torch.exp(self.log_scale.float()) / self.d ** 0.5
        bias = self.bias(q.to(self.bias.weight.dtype)).float().squeeze(-1)    # [B, K]
        out = pr.new_zeros(len(pr), K)
        for b in batch["pair_batch"].unique().tolist():
            sel = batch["pair_batch"] == b
            out[sel] = (pr[sel] @ q[b].T) * scale + bias[b]
        th = (pr @ self.th.float()) * scale
        self._pair, self._labels = pr, q                 # [P,d], [B,K,d]: the attribute head's input
        return torch.cat([th.unsqueeze(1), out], 1), sent_att

    def gates(self) -> list[float]:
        return [round(float(torch.tanh(g)), 4) for blk in self.xattn for g in (blk.g_att, blk.g_ff)]


class FactAttrHead(nn.Module):
    """Per fact (head, relation, tail): truth polarity, modality, and two
    pointers -- who holds the fact (a speaker or another entity, or none: the
    author) and when it holds (a temporal entity, or none). Reads the zero-shot
    relation head's pair vector, its relation's label vector (after the
    label-to-document cross-attention) and the document's entity vectors."""

    N_POL, N_MOD = 2, 6

    def __init__(self, d: int, H: int, p: float = 0.1):
        super().__init__()
        self.fact = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))
        self.pol = nn.Linear(d, self.N_POL)
        self.mod = nn.Linear(d, self.N_MOD)
        self.ent = nn.Linear(H, d)
        self.q_hold, self.q_time = nn.Linear(d, d), nn.Linear(d, d)
        self.none_hold, self.none_time = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))
        self.d = d

    def forward(self, pair, labels, ent, batch, pairs, cols) -> dict:
        b = batch["pair_batch"][pairs]
        pr, q = pair[pairs].float(), labels[b, cols].float()
        same = batch["ent_batch"].unsqueeze(0) == b.unsqueeze(1)                 # [A,E]
        return self.score(pr, q, ent, same)

    def score(self, pr, q, ent, same) -> dict:
        """From a fact's pair and relation vectors ``[A,d]``, the candidate
        entities ``[E,H]`` and which of them each fact may point to
        ``[A,E]`` (its own window's) -- also run on cached vectors by
        ``attr_finetune``."""
        x = self.fact(torch.cat([pr, q, pr * q], -1).to(self.fact[0].weight.dtype)).float()
        e = self.ent(ent.to(self.ent.weight.dtype)).float()                      # [E,d]

        def pointer(qp, none):
            s = qp(x.to(qp.weight.dtype)).float()
            ent_s = (s @ e.T).masked_fill(~same, -1e4) / self.d ** 0.5
            return torch.cat([(s @ none.float()).unsqueeze(1) / self.d ** 0.5, ent_s], 1)
        return {"polarity": self.pol(x.to(self.pol.weight.dtype)).float(),
                "modality": self.mod(x.to(self.mod.weight.dtype)).float(),
                "holder": pointer(self.q_hold, self.none_hold),                  # col 0: none
                "time": pointer(self.q_time, self.none_time)}


# Class weights: the teacher's facts are 98% positive and 77% asserted, so a
# negation or a plan would otherwise barely register (1 / sqrt(frequency),
# normalised to mean 1 over the classes).
# Teacher counts (513,762 facts): positive 505,276 / negative 8,486; asserted
# 394,547, hypothetical 44,742, planned 25,398, desired 29,993, questioned
# 8,916, reported 10,166 -- in schemas.POLARITIES / MODALITIES order.
ATTR_POL_WEIGHT = (0.229, 1.771)
ATTR_MOD_WEIGHT = (0.246, 0.730, 0.968, 0.891, 1.634, 1.531)


def fact_attr_loss(o: dict, batch: dict) -> torch.Tensor:
    w_pol = o["polarity"].new_tensor(ATTR_POL_WEIGHT)
    w_mod = o["modality"].new_tensor(ATTR_MOD_WEIGHT)
    return (F.cross_entropy(o["polarity"], batch["attr_polarity_ok"], weight=w_pol)
            + F.cross_entropy(o["modality"], batch["attr_modality_ok"], weight=w_mod)
            + F.cross_entropy(o["holder"], batch["attr_holder_ok"] + 1)
            + F.cross_entropy(o["time"], batch["attr_time_ok"] + 1)) / 4


def hybrid_logits(label: torch.Tensor, cols: torch.Tensor, legacy: torch.Tensor) -> torch.Tensor:
    """One relation decision per schema column from two heads: the fixed
    ATLOP head (``legacy [P, R+1]``) for the relations it was trained on
    (bank ids ``< R``), the label head (``label [P, K+1]``) for the rest.

    ATLOP predicts a relation when its logit beats the pair's threshold
    logit, independently per relation, so each column is returned as its
    head's margin (logit minus threshold) with a zero threshold column: the
    two heads' decisions combine without calibrating one to the other.
    Margins are comparable within a head, not across."""
    R = legacy.size(1) - 1
    out = label[:, 1:] - label[:, :1]
    old = cols < R
    if bool(old.any()):
        out[:, old] = legacy[:, 1 + cols[old]] - legacy[:, :1]
    return torch.cat([torch.zeros_like(out[:, :1]), out], 1)


def kd_margin_loss(new: torch.Tensor, old: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Distillation from the transplanted head: the new head's margins (each
    listed relation's logit minus the threshold's) pulled toward the old
    head's for the same relations. ``cols`` are the batch's label-bank ids,
    which for Re-DocRED are the old head's columns minus one; labels the old
    head never had (the rest of the bank) are left out."""
    had = cols < old.size(1) - 1
    if not bool(had.any()):
        return new.sum() * 0.0
    nm = new[:, 1:][:, had] - new[:, :1]
    om = old[:, 1 + cols[had]] - old[:, :1]
    return F.smooth_l1_loss(nm, om.detach())


def distil_loss(logits: torch.Tensor, teacher: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Relation distillation (``kd_teacher``): for each pair the teacher
    scored and each of the batch's columns that is a Re-DocRED relation (bank
    id < 96), the student's decision -- sigmoid of its margin over the
    threshold -- pulled toward the teacher's. A cross-entropy on decisions
    rather than a regression on margins: what matters is the side of the
    threshold, and margins far below it carry nothing.

    ``logits [P, K+1]`` (column 0 the threshold), ``teacher [P, 96]``
    margins (NaN: not scored), ``cols [K]`` the columns' bank ids."""
    sel = cols < teacher.size(1)
    if not bool(sel.any()):
        return logits.sum() * 0.0
    m = logits[:, 1:][:, sel].float() - logits[:, :1].float()
    t = teacher[:, cols[sel]].float()
    ok = torch.isfinite(t)
    if not bool(ok.any()):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(m[ok], torch.sigmoid(t[ok]))


def atlop_loss(logits: torch.Tensor, labels: torch.Tensor,
               mask: torch.Tensor | None = None) -> torch.Tensor:
    """ATLOP's adaptive-threshold loss. ``labels[:, 0]`` marks no-relation
    pairs; positive relations must beat the threshold class and the threshold
    must beat every negative relation.

    ``mask [P, K+1]``: 0 where a relation was not in that pair's schema. Such
    a column is neither a positive nor a negative -- a teacher shown 30
    relations says nothing about the other 66 -- so it is removed from both
    terms. Without a mask every column counts, as in ATLOP."""
    labels = labels.clone()
    th = torch.zeros_like(labels)
    th[:, 0] = 1.0
    labels[:, 0] = 0.0
    if mask is not None:
        mask = mask.to(logits.dtype).clone()
        mask[:, 0] = 1.0
        labels = labels * mask
        logits = logits - (1 - mask) * 1e4
    p_mask, n_mask = labels + th, 1 - labels
    l1 = -(F.log_softmax(logits - (1 - p_mask) * 1e4, -1) * labels).sum(1)
    l2 = -(F.log_softmax(logits - (1 - n_mask) * 1e4, -1) * th).sum(1)
    return (l1 + l2).mean()


def rank_loss(logits: torch.Tensor, labels: torch.Tensor,
              mask: torch.Tensor | None = None) -> torch.Tensor:
    """Label ranking among a pair's (or span's) schema columns: the true
    labels must outscore every other listed label, not only the threshold.
    ATLOP's loss compares each label with the threshold column alone, so two
    near-synonyms (``sport`` / ``competition class``) can both clear it in
    any order -- the "label sink" where one label takes every instance.
    ``-log(sum_true exp l / sum_schema exp l)`` per row with a true label."""
    lab = labels[:, 1:] > 0.5
    ok = torch.ones_like(lab) if mask is None else mask[:, 1:] > 0.5
    lab = lab & ok
    rows = lab.any(1)
    if not bool(rows.any()):
        return logits.sum() * 0.0
    lg = logits[rows, 1:].float().masked_fill(~ok[rows], -1e4)
    pos = lg.masked_fill(~lab[rows], -1e4)
    return (torch.logsumexp(lg, -1) - torch.logsumexp(pos, -1)).mean()


class RelationAdapter(nn.Module):
    """LoRA on the encoder's transformer-layer linears, applied only while
    switched on: the relation pass runs the encoder with it, every other head
    reads the plain pass. Installed as forward hooks, so the encoder's own
    parameter names -- and every existing checkpoint -- are unchanged.

    ``B`` starts at zero, so the adapted pass starts identical to the plain
    one and a trained relation head starts where it was."""

    def __init__(self, encoder: nn.Module, r: int = 16, alpha: float = 32.0, p: float = 0.1):
        super().__init__()
        import math
        import re
        self.on = False
        # Held on through backward in relation-only training: gradient
        # checkpointing re-runs the forward during backward, and a switch
        # turned off by then would recompute the plain pass instead.
        self.sticky = False
        self.scale = alpha / r
        self.drop = nn.Dropout(p)
        self.A, self.B = nn.ParameterDict(), nn.ParameterDict()
        layer = re.compile(r"(^|\.)layers?\.\d+\.")
        for name, m in encoder.named_modules():
            if isinstance(m, nn.Linear) and layer.search(name):
                key = name.replace(".", "__")
                a = nn.Parameter(torch.empty(r, m.in_features))
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                self.A[key] = a
                self.B[key] = nn.Parameter(torch.zeros(m.out_features, r))
                m.register_forward_hook(self._hook(key))
        if not self.A:
            raise ValueError("no transformer-layer linears found for the relation adapter")

    @torch.no_grad()
    def load_grown(self, state: dict, prefix: str, alpha: float = 32.0) -> int:
        """Load a lower-rank adapter's ``A``/``B`` into this one without
        changing its output: the old rows and columns are copied, the new
        ``B`` columns stay zero, and ``B`` is rescaled for the scale
        ``alpha / r`` this adapter applies. Returns the tensors loaded."""
        n = 0
        for key in self.A:
            a, b = state.get(f"{prefix}A.{key}"), state.get(f"{prefix}B.{key}")
            if a is None or b is None:
                continue
            r_old = a.size(0)
            if r_old > self.A[key].size(0):
                raise ValueError("cannot shrink an adapter")
            self.A[key][:r_old] = a.to(self.A[key].dtype)
            self.B[key].zero_()
            self.B[key][:, :r_old] = b.to(self.B[key].dtype) * ((alpha / r_old) / self.scale)
            n += 2
        return n

    def _hook(self, key):
        def hook(module, inputs, output):
            if not self.on:
                return output
            x = self.drop(inputs[0])
            return output + (x @ self.A[key].to(x.dtype).T @ self.B[key].to(x.dtype).T) * self.scale
        return hook


class SrlContextHead(nn.Module):
    """SRL roles from a predicate-aware context over the predicate's sentence:
    the word vectors, projected, plus an "is the predicate" and a relative-
    position embedding, through a small pre-norm transformer; each word is
    classified from its own state and the predicate's. The bilinear head
    scores every word against the predicate independently; on frozen v7
    vectors this head reads 2.7 more role F1 (5 on nominal predicates).
    """

    def __init__(self, H: int, n_tags: int, d: int = 384, layers: int = 2, heads: int = 6,
                 p: float = 0.1, max_rel: int = 32):
        super().__init__()
        self.max_rel = max_rel
        self.proj = nn.Linear(H, d)
        self.is_pred = nn.Embedding(2, d)
        self.rel = nn.Embedding(2 * max_rel + 1, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(2 * d, n_tags)

    def forward(self, words: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``words`` [F,L,H] (each frame's sentence), ``pred`` [F] predicate
        positions in it, ``mask`` [F,L] real words -> logits [F,L,tags]."""
        F_, L, _ = words.shape
        pos = torch.arange(L, device=words.device).unsqueeze(0)
        x = self.proj(words) + self.is_pred((pos == pred.unsqueeze(1)).long()) \
            + self.rel((pos - pred.unsqueeze(1)).clamp(-self.max_rel, self.max_rel) + self.max_rel)
        h = self.enc(x, src_key_padding_mask=~mask)
        hp = h[torch.arange(F_, device=h.device), pred].unsqueeze(1).expand(-1, L, -1)
        return self.out(torch.cat([h, hp], -1))


class NerLSTMHead(nn.Module):
    """NER tags from a BiLSTM over the window's words (v5's NER head was a
    BiLSTM): input projected, packed by length so the backward direction
    starts at each window's last real word, then an MLP. On frozen v7
    vectors it reads 1.1 more v5-dev span F1 than the per-word classifier,
    given ~100k training sentences (none with 45k)."""

    def __init__(self, i: int, n_tags: int, d: int = 256, p: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(i, 2 * d)
        self.rnn = nn.LSTM(2 * d, d, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(2 * d, n_tags))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.proj(x)
        if mask is None:
            r, _ = self.rnn(h)
        else:
            pos = torch.arange(1, mask.size(1) + 1, device=mask.device)
            n = (mask.long() * pos).max(1).values.clamp(min=1).cpu()   # to the last real word
            packed = nn.utils.rnn.pack_padded_sequence(h, n, batch_first=True, enforce_sorted=False)
            r, _ = self.rnn(packed)
            r, _ = nn.utils.rnn.pad_packed_sequence(r, batch_first=True, total_length=x.size(1))
        return self.out(r)


class EntityLinker(nn.Module):
    """Are two entity mentions the same entity? A mention is [start; end;
    mean] of the plain pass's entity-span vectors, projected; a pair is
    [a; b; a*b], cheap name/type/coref features (``entity_link.pair_features``)
    and a sentence-distance bucket, through an MLP to one logit. Mentions are
    grouped by average-link clustering on the probabilities
    (``entity_link.cluster``). Replaces the coreference chains and name rules
    that ``build_entities`` grouped mentions with.
    """

    N_FEAT = 10

    def __init__(self, H: int, d: int = 256, p: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(3 * H, d), nn.GELU(), nn.Dropout(p))
        self.dist = nn.Embedding(8, 32)
        self.mlp = nn.Sequential(nn.Linear(3 * d + self.N_FEAT + 32, d), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(d, 1))

    @staticmethod
    def mention_vectors(words: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
        """``words`` [W,H], spans ``(start, end_exclusive)`` -> [M,3H]."""
        return torch.stack([torch.cat([words[a], words[b - 1], words[a:b].mean(0)])
                            for a, b in spans])

    def forward(self, mvec: torch.Tensor, pairs: torch.Tensor, feats: torch.Tensor,
                dist: torch.Tensor) -> torch.Tensor:
        m = self.proj(mvec)
        a, b = m[pairs[:, 0]], m[pairs[:, 1]]
        return self.mlp(torch.cat([a, b, a * b, feats, self.dist(dist)], -1)).squeeze(-1)


class LinkAux(nn.Module):
    """Training signal for entity grouping (``--link-aux D``): are two gold
    mentions in one window the same entity? Scored from the span vectors
    alone ([start; end; mean] projected, then [a; b; a*b]), so the gradient
    reaches the encoder through the vectors the deployed linker
    (``EntityLinker``, trained afterwards with its name and coreference
    features) reads. Not used at inference."""

    def __init__(self, H: int, d: int = 256, p: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(3 * H, d), nn.GELU(), nn.Dropout(p))
        self.mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, 1))

    def forward(self, mvec: torch.Tensor, pi: torch.Tensor, pj: torch.Tensor) -> torch.Tensor:
        m = self.proj(mvec)
        a, b = m[pi], m[pj]
        return self.mlp(torch.cat([a, b, a * b], -1)).squeeze(-1)


def shared_mentions(batch: dict) -> torch.Tensor:
    """Mentions whose span is listed under more than one entity of its window
    (T-REx does this): ambiguous as grouping targets, so left out."""
    item = batch["ent_batch"][batch["men_ent"]]
    key = torch.stack([item, batch["men_start"], batch["men_end"]], 1)
    _, inv, cnt = torch.unique(key, dim=0, return_inverse=True, return_counts=True)
    return cnt[inv] > 1


LINK_PAIRS_MAX = 4096          # per window: every positive pair, negatives sampled to fill


def link_pairs(men_item: torch.Tensor, men_ent: torch.Tensor, gen: torch.Generator | None = None):
    """Mention pairs (i < j) within each window, with same-entity targets.
    Windows over ``LINK_PAIRS_MAX`` pairs keep every positive and a random
    sample of negatives."""
    pi, pj = [], []
    mi, me = men_item.tolist(), men_ent.tolist()
    by: dict[int, list[int]] = {}
    for k, b in enumerate(mi):
        by.setdefault(b, []).append(k)
    for ks in by.values():
        if len(ks) < 2:
            continue
        a = torch.tensor(ks)
        I, J = torch.triu_indices(len(ks), len(ks), 1)
        I, J = a[I], a[J]
        if len(I) > LINK_PAIRS_MAX:
            same = men_ent[I] == men_ent[J]
            pos, neg = torch.nonzero(same).squeeze(1), torch.nonzero(~same).squeeze(1)
            room = max(LINK_PAIRS_MAX - len(pos), 0)
            neg = neg[torch.randperm(len(neg), generator=gen)[:room]]
            keep = torch.cat([pos, neg])
            I, J = I[keep], J[keep]
        pi.append(I); pj.append(J)
    if not pi:
        e = torch.zeros(0, dtype=torch.long)
        return e, e, torch.zeros(0)
    pi, pj = torch.cat(pi), torch.cat(pj)
    return pi, pj, (men_ent[pi] == men_ent[pj]).float()


class V6Model(nn.Module):
    tree_decode = True          # predicted heads form one tree per sentence (else argmax)

    def __init__(self, hf_id: str, sizes: dict[str, int], dropout: float = 0.1,
                 attn_implementation: str | None = None,
                 arc_dim: int = 512, rel_dim: int = 128, srl_dim: int = 256,
                 pretrained: bool = True, srl_mode: str = "joint",
                 phase2: bool = False, p2_context: int = 0, ent_head: bool = True,
                 rel_adapter: int = 0, rel_markers: bool = False,
                 rel_head: str = "bilinear", label_dim: int = 1024,
                 label_plain: bool = True, legacy_relation: bool = False,
                 span_head: bool = False, label_adapter: int = 0, span_match: str = "dot",
                 legacy_rank: int | None = None, trust_remote_code: bool = False,
                 word_pool: str = "first", attr_head: bool = False,
                 srl_pred_hidden: int = 0, srl_ctx: int = 0, linker: int = 0,
                 ner_lstm: int = 0, rel_xattn_layers: int = 2, coref_adapter: int = 0,
                 last_attn_only: bool = False, early_fusion: int = 0, ent_adapter: int = 0,
                 link_aux: int = 0, type_labels: bool = False):
        super().__init__()
        # Early fusion (v8 W5 ablation): up to ``early_fusion`` tokens of the
        # schema's relation names appended to each item's marker-pass text,
        # so text and labels attend to each other; only the text positions
        # are kept after the pass. 0: off.
        self.early_fusion = int(early_fusion)
        # Word vectors: the first subword (v6), or the mean of all of a word's
        # subwords -- for tokenizers that split words often, with little in
        # the first piece (UltraBERT's BPE: ``re|authorized``).
        if word_pool not in ("first", "mean"):
            raise ValueError(f"word_pool {word_pool!r}")
        self.word_pool = word_pool
        self._word_span = None
        from transformers import AutoConfig, AutoModel
        # fp32 master weights for every encoder; bf16 autocast does the
        # compute. transformers 5 keeps a checkpoint's stored dtype by default,
        # and DeBERTa-v3-large is stored as fp16 while Ettin is fp32: left to
        # the default, DeBERTa trained fp16 weights with no fp32 copy, where
        # AdamW updates at its learning rate are mostly lost to rounding -- a
        # silent handicap in exactly the comparison these runs exist for.
        # last_attn_only: the marker pass reads one attention map, the last
        # layer's. Eager attention everywhere (needed to read maps) stores
        # every layer's [B, heads, T, T] probabilities for backward; instead
        # every layer runs sdpa except the last, which keeps eager and hands
        # its map over through a hook (_last_attn).
        self.last_attn_only = bool(last_attn_only and attn_implementation == "eager")
        if self.last_attn_only:
            attn_implementation = "sdpa"
        kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
        if trust_remote_code:
            kw["trust_remote_code"] = True
        if pretrained:
            self.encoder = AutoModel.from_pretrained(hf_id, dtype=torch.float32, **kw)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(
                hf_id, trust_remote_code=trust_remote_code),
                                                 dtype=torch.float32, **kw)
        self._grab_attn, self._attn_map = False, None
        if self.last_attn_only:
            self._eager_last_layer()
        H = self.encoder.config.hidden_size
        L = self.encoder.config.num_hidden_layers + 1
        self.sizes = dict(sizes)
        p = dropout
        self.drop = nn.Dropout(p)
        self.mix = nn.ModuleDict({k: ScalarMix(L) for k in
                                  ("pos", "morph", "lemma", "ner", "dep", "srl",
                                   "cls", "sentiment")})
        S = sizes
        self.pos = nn.Linear(H, S["pos"])
        self.morph = nn.Linear(H, S["morph"])
        self.lemma = classifier(H, H, S["lemma"], p)
        self.ner = (NerLSTMHead(H + S["pos"], S["ner"], d=ner_lstm, p=p) if ner_lstm
                    else classifier(H + S["pos"], H, S["ner"], p))
        dep_in = H + S["pos"] + S["ner"]
        self.arc_dep, self.arc_head = mlp(dep_in, arc_dim, p), mlp(dep_in, arc_dim, p)
        self.rel_dep, self.rel_head = mlp(dep_in, rel_dim, p), mlp(dep_in, rel_dim, p)
        self.root = nn.Parameter(torch.zeros(1, 1, dep_in))
        self.arc = Bilinear(arc_dim, 1)
        self.rel = Bilinear(rel_dim, S["dep"])
        # The predicate flag. Linear in v6/v7 training; ``srl_pred_hidden``
        # gives it a hidden layer (set by srl_finetune --pred-hidden): a
        # linear read-out of the SRL vectors misses nominal and adjectival
        # predicates an MLP finds in the same vectors (dev F1 0.82 -> 0.89-0.93).
        self.srl_pred = (nn.Sequential(nn.Linear(H, srl_pred_hidden), nn.GELU(), nn.Dropout(p),
                                       nn.Linear(srl_pred_hidden, 2))
                         if srl_pred_hidden else nn.Linear(H, 2))
        # Roles from SrlContextHead instead of the bilinear (srl_finetune
        # --role-ctx); the bilinear's modules stay, unused, so state dicts
        # keep their keys.
        self.srl_ctx = (SrlContextHead(H, S["srl"], d=srl_ctx, p=p) if srl_ctx else None)
        # The entity linker (entity_link.py); it reads the plain pass's
        # entity-span vectors, which the forward then returns as link_words.
        self.linker = EntityLinker(H, d=linker, p=p) if linker else None
        self.link_aux = LinkAux(H, d=link_aux, p=p) if phase2 and link_aux else None
        self.emit_link_words = False
        if srl_mode not in ("joint", "conditioned"):
            raise ValueError(f"srl_mode must be joint or conditioned, not {srl_mode!r}")
        self.srl_mode = srl_mode
        if srl_mode == "joint":
            self.srl_p, self.srl_a = mlp(H, srl_dim, p), mlp(H, srl_dim, p)
            self.srl_role = Bilinear(srl_dim, S["srl"])
        else:
            # v5's design, for the controlled comparison of MODEL_CHANGES §1:
            # mark the predicate at the input so every encoder layer sees it,
            # one pass per predicate over its sentence.
            self.pred_embedding = nn.Embedding(2, H)
            nn.init.zeros_(self.pred_embedding.weight)
            self.mix["srl_cond"] = ScalarMix(L)
            self.srl_cond = classifier(2 * H, H, S["srl"], p)
        self.pool = nn.ModuleDict({k: nn.Linear(H, 1) for k in ("cls", "sentiment")})
        self.phase2 = phase2
        if phase2:
            # Phase 2 (TRAINING.md §4): coreference and relations, each with
            # its own layer mix; relations ride on entity clusters built from
            # NER and coref.
            for k in ("coref", "relation") + (("ent",) if ent_head else ()):
                self.mix[k] = ScalarMix(L)
            # DocRED-style entity mentions, the relation head's entities at
            # inference (OntoNotes NER disagrees with DocRED on boundaries).
            # Off for checkpoints saved before the head existed.
            self.ent = None
            if ent_head:
                from .data import ENT_TAGS
                self.ent = classifier(H, H, len(ENT_TAGS), p)
            self.coref = CorefHead(H, context=p2_context)
            # ATLOP over a marker pass, or the shared-pass head.
            if rel_head not in ("bilinear", "label", "zs"):
                raise ValueError(f"rel_head must be bilinear or label, not {rel_head!r}")
            if rel_head in ("label", "zs") and not rel_markers:
                raise ValueError("the label-conditioned relation head needs rel_markers")
            # ATLOP over a marker pass -- with a fixed relation inventory, or
            # with relations as label texts -- or the shared-pass head.
            if rel_head == "zs":
                self.relation = ZeroShotRelationHead(H, label_dim=label_dim, p=p,
                                                     layers=rel_xattn_layers)
                self.label_enc = LabelEncoder(H, label_dim, pool="attn")
            elif rel_head == "label":
                self.relation = LabelRelationHead(H, label_dim=label_dim)
                self.label_enc = LabelEncoder(H, label_dim)
            else:
                self.relation = (MarkerRelationHead(H, S["relations"]) if rel_markers else
                                 RelationHead(H, S["relations"], p=p, context=p2_context))
        self.rel_kind = rel_head if phase2 else "bilinear"
        self.label_plain = label_plain
        self.p2_context = p2_context
        self.rel_markers = phase2 and rel_markers
        # A rank-``rel_adapter`` LoRA for a second, relation-only encoder pass
        # (0 = none): relations get encoder capacity of their own while every
        # other head keeps the shared pass.
        self.rel_lora = (RelationAdapter(self.encoder, rel_adapter)
                         if phase2 and rel_adapter else None)
        # The hybrid: a frozen ATLOP path (its own adapter and head, from the
        # run that trained them) answers the relations it was trained on;
        # the label head answers every other relation (``hybrid_logits``).
        self.legacy_relation = self.legacy_lora = None
        if legacy_relation:
            if rel_head not in ("label", "zs") or not rel_markers or not rel_adapter:
                raise ValueError("legacy_relation needs a label head over an adapted marker pass")
            self.legacy_lora = RelationAdapter(self.encoder, legacy_rank or rel_adapter)
            self.legacy_relation = MarkerRelationHead(H, S["relations"])
        # Label texts read through their own adapter (v6.2), so learning to
        # read labels moves neither the marker pass nor the plain pass.
        self.label_lora = (RelationAdapter(self.encoder, label_adapter)
                           if phase2 and label_adapter else None)
        # Entity-type label texts through a label path of their own (v8
        # students): a copy of the label encoder and adapter, seeded from the
        # init's and kept frozen, so relation descriptions can retrain the
        # shared path while span typing keeps the init's type embeddings.
        self.type_label_enc = self.type_label_lora = None
        if type_labels:
            if self.label_lora is None:
                raise ValueError("type_labels needs a label adapter")
            import copy
            self.type_label_enc = copy.deepcopy(self.label_enc)
            self.type_label_lora = RelationAdapter(self.encoder, label_adapter)
        # Coreference through its own adapter (v7 students): the coreference
        # head reads a second encoder pass, so it can adapt the encoder while
        # every other head keeps the plain pass bit-identical. Starts as the
        # plain pass (B = 0).
        self.coref_lora = (RelationAdapter(self.encoder, coref_adapter)
                           if phase2 and coref_adapter else None)
        # Entity spans through their own adapter (v8): the span head (and the
        # linker's word vectors) read a second encoder pass, so typed-entity
        # finding can adapt the encoder while the linguistic heads and the
        # entity-mention head keep the plain pass bit-identical. Starts as the
        # plain pass (B = 0).
        self.ent_lora = (RelationAdapter(self.encoder, ent_adapter)
                         if phase2 and ent_adapter else None)
        # Schema-conditioned entity spans, read off the plain pass (or the
        # entity adapter's pass).
        self.span = None
        if span_head:
            if rel_head not in ("label", "zs"):
                raise ValueError("span_head needs the label encoder (a label relation head)")
            self.mix["ent_span"] = ScalarMix(L)
            self.span = SpanTypeHead(H, label_dim, p=p, match=span_match)
        # Fact attributes (v7): polarity, modality, holder, time.
        self.attr = None
        if attr_head:
            if rel_head != "zs":
                raise ValueError("attr_head reads the zero-shot relation head (--rel-head zs)")
            self.attr = FactAttrHead(self.relation.d, H, p=p)
        # Set by a run that trains only heads: the encoder then runs without
        # gradient and without dropout, the features it will give at inference.
        self.freeze_encoder = False
        # v7 knowledge pretraining: the plain pass (span head) trains the
        # encoder too, instead of running without gradient.
        self.plain_grad = False
        # Calibration for relations the label path never trained on
        # (calibrate_zs): label-path relations are predicted when their margin
        # exceeds this offset. Applied at inference only; 0 = uncalibrated.
        self.zs_offset = 0.0
        self.cls = classifier(H, H, S["cls"], p)
        self.sentiment = classifier(H, H, S["sentiment"], p)

    def train(self, mode: bool = True):
        super().train(mode)
        self.__dict__["_label_cache"] = {}       # weights may change once training resumes
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]

    # ── pieces ─────────────────────────────────────────────────────
    def _words(self, layers, mix: str, first: torch.Tensor) -> torch.Tensor:
        h = self.mix[mix](layers)
        span = self._word_span
        if self.word_pool == "mean" and span is not None and first is span[0]:
            # Plain-pass words: mean over [first, end) by cumulative sums (fp32).
            cs = torch.nn.functional.pad(h.float().cumsum(1), (0, 0, 1, 0))
            lo = first.unsqueeze(-1).expand(-1, -1, h.size(-1))
            hi = span[1].unsqueeze(-1).expand(-1, -1, h.size(-1))
            n = (span[1] - first).clamp(min=1).unsqueeze(-1).to(cs.dtype)
            w = ((torch.gather(cs, 1, hi) - torch.gather(cs, 1, lo)) / n).to(h.dtype)
            return self.drop(w)
        idx = first.unsqueeze(-1).expand(-1, -1, h.size(-1))
        return self.drop(torch.gather(h, 1, idx))

    @staticmethod
    def _same_sentence(sent: torch.Tensor, word_mask: torch.Tensor) -> torch.Tensor:
        """``[B, W, W]``: may word j be word i's head / argument?"""
        return (sent.unsqueeze(2) == sent.unsqueeze(1)) & word_mask.unsqueeze(1) \
            & (sent.unsqueeze(2) >= 0)

    def _pool(self, words: torch.Tensor, batch: dict, kind: str) -> torch.Tensor:
        """Attention-pool each sentence's words: ``[B, S, H]``."""
        S = batch["sent_whole"].size(1)
        member = (batch["sent_of_word"].unsqueeze(1)
                  == torch.arange(S, device=words.device).view(1, S, 1)) \
            & batch["word_mask"].unsqueeze(1)                          # [B,S,W]
        score = self.pool[kind](words).squeeze(-1).unsqueeze(1)        # [B,1,W]
        score = score.masked_fill(~member, NEG)
        att = torch.softmax(score.float(), -1).to(words.dtype) * member
        return att @ words

    def _srl_conditioned(self, batch: dict, W: int,
                         max_tokens: int = 8192) -> torch.Tensor:
        """``[F, W, roles]`` logits from one encoder pass per frame over the
        predicate's sentence, predicate marked at the input. Frames run in
        length-sorted chunks of at most ``max_tokens`` subwords; positions
        outside the sentence are NEG, exactly as the joint head masks them."""
        C = self.sizes["srl"]
        if "frame_sent_ids" not in batch:          # a batch with no frames at all
            return torch.full((0, W, C), NEG, device=batch["input_ids"].device)
        ids = batch["frame_sent_ids"]
        F_ = ids.size(0)
        out = torch.full((F_, W, C), NEG, device=ids.device, dtype=torch.float32)
        if F_ == 0:
            return out
        lengths = batch["frame_sent_mask"].sum(1)
        order = torch.argsort(lengths, descending=True)
        embed = self.encoder.get_input_embeddings()
        chunks, cur, cur_len = [], [], 0
        for f in order.tolist():
            n = int(lengths[f])
            if cur and (len(cur) + 1) * max(cur_len, n) > max_tokens:
                chunks.append(cur); cur, cur_len = [], 0
            cur.append(f); cur_len = max(cur_len, n)
        chunks.append(cur)
        for chunk in chunks:
            idx = torch.tensor(chunk, device=ids.device)
            # Rounded up to a multiple of 16: far fewer distinct shapes (the MPS
            # backend caches a graph per shape and ran out of memory on them),
            # and tensor-core friendly on CUDA. Padding is masked.
            Lc = min(-(-int(lengths[idx].max()) // 16) * 16, ids.size(1))
            cid, cmask = ids[idx, :Lc], batch["frame_sent_mask"][idx, :Lc]
            psub = batch["frame_pred_sub"][idx]
            ind = torch.zeros_like(cid)
            ind[torch.arange(len(chunk), device=ids.device), psub] = 1
            emb = embed(cid) + self.pred_embedding(ind)
            hs = self.encoder(inputs_embeds=emb, attention_mask=cmask,
                              output_hidden_states=True).hidden_states
            h = self.mix["srl_cond"](tuple(F.layer_norm(x, x.shape[-1:]) for x in hs))
            first = batch["frame_sent_first"][idx]
            words = self.drop(torch.gather(h, 1, first.unsqueeze(-1).expand(-1, -1, h.size(-1))))
            pred = h[torch.arange(len(chunk), device=ids.device), psub]
            logits = self.srl_cond(torch.cat(
                [words, pred.unsqueeze(1).expand_as(words)], -1)).float()   # [c,Ws,C]
            pos = batch["frame_sent_start"][idx].unsqueeze(1) + torch.arange(
                words.size(1), device=ids.device)
            ok = batch["frame_sent_wmask"][idx] & (pos < W)
            rows = idx.unsqueeze(1).expand_as(pos)
            out[rows[ok], pos[ok]] = logits[ok]
        return out

    # ── forward ────────────────────────────────────────────────────
    def _relation_layers(self, batch: dict):
        """The adapted encoder pass, for the relation and entity heads (the
        plain pass when there is no adapter)."""
        if self.rel_lora is None:
            out = self.encoder(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"],
                               output_hidden_states=True)
            return tuple(F.layer_norm(h, h.shape[-1:]) for h in out.hidden_states)
        self.rel_lora.on = True
        try:
            out = self.encoder(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"],
                               output_hidden_states=True)
        finally:
            if not self.rel_lora.sticky:
                self.rel_lora.on = False
        return tuple(F.layer_norm(h, h.shape[-1:]) for h in out.hidden_states)

    def _ent_layers(self, batch: dict):
        """The entity adapter's encoder pass, every other adapter off (needs
        gradient checkpointing off, as ``_coref_layers``)."""
        others = [a for a in (self.rel_lora, self.legacy_lora, self.label_lora, self.coref_lora,
                              self.type_label_lora) if a is not None]
        prev = [a.on for a in others]
        for a in others:
            a.on = False
        self.ent_lora.on = True
        try:
            out = self.encoder(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"],
                               output_hidden_states=True)
        finally:
            self.ent_lora.on = False
            for a, on in zip(others, prev):
                a.on = on
        return tuple(F.layer_norm(h, h.shape[-1:]) for h in out.hidden_states)

    def _coref_layers(self, batch: dict):
        """The coreference adapter's encoder pass, with every other adapter
        off. Not safe under gradient checkpointing (the switch is off again
        by the time backward recomputes the forward)."""
        others = [a for a in (self.rel_lora, self.legacy_lora, self.label_lora, self.ent_lora,
                              self.type_label_lora) if a is not None]
        prev = [a.on for a in others]
        for a in others:
            a.on = False
        self.coref_lora.on = True
        try:
            out = self.encoder(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"],
                               output_hidden_states=True)
        finally:
            self.coref_lora.on = False
            for a, on in zip(others, prev):
                a.on = on
        return tuple(F.layer_norm(h, h.shape[-1:]) for h in out.hidden_states)

    def _eager_last_layer(self):
        """The last layer's attention module gets its own config copy set to
        eager (the others read the shared one, sdpa), and a hook that keeps
        its probabilities while ``_grab_attn`` is set."""
        import copy
        layers = getattr(self.encoder, "layers", None)
        att = None
        if layers is not None:
            last = layers[-1]
            att = getattr(last, "self_attn", None) or getattr(last, "attn", None)
        if att is None or not hasattr(att, "config"):
            raise ValueError("last_attn_only: no per-layer attention module with a config "
                             f"on {type(self.encoder).__name__}")
        cfg = copy.deepcopy(att.config)
        cfg._attn_implementation = "eager"
        att.config = cfg

        def keep(mod, args, out):
            if self._grab_attn:
                self._attn_map = out[1]
        att.register_forward_hook(keep)

    def _encode_with_attn(self, ids, mask):
        """Encoder pass returning the last hidden layer and the last layer's
        attention probabilities."""
        if not self.last_attn_only:
            out = self.encoder(input_ids=ids, attention_mask=mask, output_attentions=True)
            return out.last_hidden_state, out.attentions[-1]
        self._grab_attn, self._attn_map = True, None
        try:
            out = self.encoder(input_ids=ids, attention_mask=mask)
            att = self._attn_map
        finally:
            self._grab_attn, self._attn_map = False, None
        if att is None:
            raise RuntimeError("last_attn_only: the last layer gave no attention map")
        return out.last_hidden_state, att

    def _fused_input(self, batch: dict):
        """The marker text with the schema's relation names after it (early
        fusion): per item, the names of its own schema (``rel_label_known``;
        every column without it), in column order -- shuffled in training --
        until ``early_fusion`` tokens. The text keeps its positions."""
        ids, mask = batch["rm_input_ids"], batch["rm_attention_mask"]
        fi, fm = batch["rel_fuse_ids"], batch["rel_fuse_mask"].bool()
        rows = [fi[k][fm[k]] for k in range(fi.size(0))]
        known = batch.get("rel_label_known")
        seqs = []
        for b in range(ids.size(0)):
            n = int(mask[b].sum())
            ks = (list(range(len(rows))) if known is None
                  else known[b].nonzero().flatten().tolist())
            if self.training:
                ks = [ks[i] for i in torch.randperm(len(ks)).tolist()]
            lab, used = [], 0
            for k in ks:
                if used + len(rows[k]) > self.early_fusion:
                    break
                lab.append(rows[k]); used += len(rows[k])
            seqs.append(torch.cat([ids[b, :n]] + lab))
        T = max(ids.size(1), max(len(x) for x in seqs))
        new = ids.new_zeros(ids.size(0), T)
        nm = mask.new_zeros(ids.size(0), T)
        for b, x in enumerate(seqs):
            new[b, :len(x)] = x
            nm[b, :len(x)] = 1
        return new, nm

    def _marker_pass(self, batch: dict):
        """The marker pass, through the relation adapter when there is one:
        last hidden layer and last-layer attention (text positions only)."""
        if self.rel_lora is not None:
            self.rel_lora.on = True
        try:
            if self.early_fusion and "rel_fuse_ids" in batch:
                T = batch["rm_input_ids"].size(1)
                seq, att = self._encode_with_attn(*self._fused_input(batch))
                return seq[:, :T], att[:, :, :T, :T]
            return self._encode_with_attn(batch["rm_input_ids"], batch["rm_attention_mask"])
        finally:
            if self.rel_lora is not None and not self.rel_lora.sticky:
                self.rel_lora.on = False

    def label_embeddings(self, ids: torch.Tensor, mask: torch.Tensor, kind: str = "rel") -> torch.Tensor:
        """Label texts to ``[K, label_dim]``. In evaluation (eval mode, no
        gradient) a label set's embeddings are computed once and reused: a
        schema is fixed while it is evaluated, and re-encoding every label
        for every batch made an evaluation outlast the run's heartbeat."""
        if kind == "type" and self.type_label_lora is None:
            kind = "rel"
        if self.training or torch.is_grad_enabled():
            return self._label_embeddings(ids, mask, kind)
        import hashlib
        key = hashlib.sha1(kind.encode() + ids.detach().cpu().numpy().tobytes()
                           + mask.detach().cpu().numpy().tobytes()
                           + str(tuple(ids.shape)).encode()).hexdigest()
        cache = self.__dict__.setdefault("_label_cache", {})
        if key not in cache:
            if len(cache) >= 256:        # bounded: one entry per schema would otherwise
                cache.clear()            # grow without limit over many varied schemas
            cache[key] = self._label_embeddings(ids, mask, kind)
        return cache[key]

    def _label_embeddings(self, ids: torch.Tensor, mask: torch.Tensor, kind: str = "rel") -> torch.Tensor:
        """The label pass in up to three length buckets, each trimmed to its
        longest text: label texts are padded to the longest in the batch, and
        31-47% of the label tokens in a short-text batch were padding. Same
        embeddings (attention masks the padding), fewer tokens."""
        K = ids.shape[0]
        if K < 8:
            return self._label_embeddings_one(ids, mask, kind)
        pos = torch.arange(1, mask.shape[1] + 1, device=mask.device)
        lens = (mask.ne(0) * pos).amax(1).clamp(min=1).tolist()
        groups = _length_buckets(lens)
        if len(groups) == 1 and max(lens) == mask.shape[1]:
            return self._label_embeddings_one(ids, mask, kind)
        outs, order = [], []
        for g in groups:
            L = max(lens[i] for i in g)
            idx = torch.as_tensor(g, device=ids.device)
            outs.append(self._label_embeddings_one(ids[idx, :L], mask[idx, :L], kind))
            order.extend(g)
        emb = torch.cat(outs)
        inv = torch.empty(K, dtype=torch.long, device=ids.device)
        inv[torch.as_tensor(order, device=ids.device)] = torch.arange(K, device=ids.device)
        return emb[inv]

    def _label_embeddings_one(self, ids: torch.Tensor, mask: torch.Tensor, kind: str = "rel") -> torch.Tensor:
        """The label pass: label texts through the encoder into ``[K,
        label_dim]``. At inference a schema's embeddings are computed once and
        passed as ``batch["rel_label_emb"]``.

        ``label_plain`` (default): the plain, frozen encoder reads the label
        texts and only ``label_enc`` learns -- the relation adapter then
        serves the marker pass alone, so learning label embeddings cannot
        move the pair features. Otherwise the texts go through the adapter
        too."""
        if kind == "type" and self.type_label_lora is not None:
            return self._label_lora_pass(ids, mask, self.type_label_lora, self.type_label_enc)
        if self.label_lora is not None:
            return self._label_lora_pass(ids, mask)
        if self.label_plain:
            prev = self.rel_lora.on if self.rel_lora is not None else False
            if self.rel_lora is not None:
                self.rel_lora.on = False
            try:
                with torch.no_grad():
                    out = self.encoder(input_ids=ids, attention_mask=mask)
            finally:
                if self.rel_lora is not None:
                    self.rel_lora.on = prev
            return self.label_enc(out.last_hidden_state, mask)
        if self.rel_lora is not None:
            self.rel_lora.on = True
        try:
            out = self.encoder(input_ids=ids, attention_mask=mask)
        finally:
            if self.rel_lora is not None and not self.rel_lora.sticky:
                self.rel_lora.on = False
        return self.label_enc(out.last_hidden_state, mask)

    def _legacy_logits(self, batch: dict) -> torch.Tensor:
        """The frozen ATLOP path: the marker pass through its own adapter (the
        label path's switched off), then its head. Never trained."""
        prev = self.rel_lora.on
        self.rel_lora.on, self.legacy_lora.on = False, True
        try:
            with torch.no_grad():
                seq, att = self._encode_with_attn(batch["rm_input_ids"], batch["rm_attention_mask"])
                logits, _ = self.legacy_relation(seq, att, batch)
        finally:
            self.legacy_lora.on, self.rel_lora.on = False, prev
        return logits

    def _label_lora_pass(self, ids, mask, lora=None, enc=None):
        """Label texts through the label adapter alone (the relation and
        legacy adapters off), with gradient, and without gradient
        checkpointing: a recomputation in backward would see whichever
        adapters are on by then. Label texts are short, so storing their
        activations is cheap."""
        lora = lora if lora is not None else self.label_lora
        enc = enc if enc is not None else self.label_enc
        adapters = [a for a in (self.rel_lora, self.legacy_lora, self.label_lora, self.type_label_lora)
                    if a is not None and a is not lora]
        prev = [(a.on, a.sticky) for a in adapters]
        ckpt = [(m, m.gradient_checkpointing) for m in self.encoder.modules()
                if hasattr(m, "gradient_checkpointing")]
        for a in adapters:
            a.on, a.sticky = False, False
        for m, _ in ckpt:
            m.gradient_checkpointing = False
        lora.on = True
        try:
            out = self.encoder(input_ids=ids, attention_mask=mask)
        finally:
            lora.on = False
            for a, (on, st) in zip(adapters, prev):
                a.on, a.sticky = on, st
            for m, v in ckpt:
                m.gradient_checkpointing = v
        return enc(out.last_hidden_state, mask)

    def _marker_heads(self, plain_layers, batch: dict, o: dict) -> dict:
        """Marker mode: the entity head reads the plain pass (entities must be
        known before the markers can be placed), relations the marker pass."""
        first = batch["first_subword"]
        if self.ent is not None:
            o["ent"] = self.ent(self._words(plain_layers, "ent", first))
            o["_anchor"] = o["ent"].sum() * 0.0
        want_span = self.span is not None and "span_batch" in batch
        want_aux = (self.link_aux is not None and self.training and "men_link" in batch
                    and bool(batch["men_link"].any()))
        want_link = self.linker is not None or self.emit_link_words or want_aux
        ent_layers = (self._ent_layers(batch) if self.ent_lora is not None and (want_span or want_link)
                      else plain_layers)
        if want_link:
            o["link_words"] = self._words(ent_layers, "ent_span" if "ent_span" in self.mix
                                          else "ent", first)
        if want_aux:
            ok = batch["men_link"] & ~shared_mentions(batch)
            item = batch["ent_batch"][batch["men_ent"][ok]]
            s, e = batch["men_start"][ok], batch["men_end"][ok]
            w = o["link_words"].float()
            cs = F.pad(w.cumsum(1), (0, 0, 1, 0))                     # [B, W+1, H]
            mean = (cs[item, e] - cs[item, s]) / (e - s).clamp(min=1).unsqueeze(-1).to(w.dtype)
            mvec = torch.cat([w[item, s], w[item, (e - 1).clamp(min=0)], mean], -1)
            pi, pj, y = link_pairs(item.cpu(), batch["men_ent"][ok].cpu())
            dev = mvec.device
            o["link"] = self.link_aux(mvec.to(o["link_words"].dtype), pi.to(dev), pj.to(dev))
            o["link_y"] = y.to(dev)
        if want_span:
            temb = batch.get("type_label_emb")
            if temb is None:
                temb = self.label_embeddings(batch["type_label_ids"], batch["type_label_mask"], "type")
            o["span"] = self.span(self._words(ent_layers, "ent_span", first), batch, temb)
            o["_anchor"] = o["span"].sum() * 0.0
        if "rm_input_ids" in batch and bool(batch["rm_ok"].all()):
            seq, att = self._marker_pass(batch)
            if isinstance(self.relation, (LabelRelationHead, ZeroShotRelationHead)):
                emb = batch.get("rel_label_emb")
                if emb is None:
                    emb = self.label_embeddings(batch["rel_label_ids"], batch["rel_label_mask"])
                o["relation"], o["relation_sent_att"] = self.relation(seq, att, batch, emb)
                if self.attr is not None and "attr_pair" in batch and len(o["relation"]):
                    ok = batch["attr_col"] >= 0
                    if bool(ok.any()):
                        o["fact_attr"] = self.attr(self.relation._pair, self.relation._labels,
                                                   self.relation._ent, batch,
                                                   batch["attr_pair"][ok], batch["attr_col"][ok])
                        o["fact_attr_ok"] = ok
                if not self.training and self.zs_offset and len(o["relation"]):
                    o["relation"] = o["relation"].clone()
                    o["relation"][:, 0] += self.zs_offset      # shifts every label-path margin
                if getattr(self.relation, "kd_logits", None) is not None and self.training:
                    o["relation_kd_old"] = self.relation.kd_logits
                    self.relation.kd_logits = None
                if self.legacy_relation is not None and not self.training \
                        and "rel_label_cols" in batch and len(o["relation"]) \
                        and bool((batch["rel_label_cols"]
                                  < self.legacy_relation.bilinear.out_features - 1).any()):
                    o["relation_label"] = o["relation"]
                    o["relation_legacy"] = self._legacy_logits(batch)
                    o["relation"] = hybrid_logits(o["relation"], batch["rel_label_cols"],
                                                  o["relation_legacy"])
            else:
                o["relation"], o["relation_sent_att"] = self.relation(seq, att, batch)
            o["_anchor"] = seq.sum() * 0.0
        return o

    def _relation_heads(self, layers, batch: dict, o: dict) -> dict:
        first = batch["first_subword"]
        rw = self._words(layers, "relation", first)
        o["_anchor"] = rw.sum() * 0.0          # a graph for an all-unsupervised batch
        o["relation"], o["relation_sent_att"] = self.relation(rw, batch)
        if self.ent is not None:
            o["ent"] = self.ent(self._words(layers, "ent", first))
        return o

    def forward(self, batch: dict, predict: bool = False,
                predict_heads: bool | None = None, relation_only: bool = False) -> dict:
        """Logits per head. ``predict`` decodes DEP heads and SRL predicates
        from the model instead of reading them from the batch; dev evaluation
        sets ``predict_heads`` alone, so LAS is scored on predicted arcs while
        SRL roles are still scored on gold predicates."""
        predict_heads = predict if predict_heads is None else predict_heads
        first, wm = batch["first_subword"], batch["word_mask"]
        self._word_span = (first, batch["word_end"]) if "word_end" in batch else None
        if relation_only:
            if self.rel_markers:
                if self.rel_lora is not None:
                    self.rel_lora.on = False      # the plain pass is plain
                with torch.set_grad_enabled(torch.is_grad_enabled() and self.plain_grad):
                    out = self.encoder(input_ids=batch["input_ids"],
                                       attention_mask=batch["attention_mask"],
                                       output_hidden_states=True)
                plain = tuple(F.layer_norm(h, h.shape[-1:]) for h in out.hidden_states)
                return self._marker_heads(plain, batch, {})
            return self._relation_heads(self._relation_layers(batch), batch, {})
        if self.rel_lora is not None and not self.rel_lora.sticky:
            self.rel_lora.on = False              # the plain pass is plain
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoder):
            out = self.encoder(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"],
                               output_hidden_states=True)
        layers = tuple(F.layer_norm(h, h.shape[-1:]) for h in out.hidden_states)
        o = {}
        o["pos"] = self.pos(self._words(layers, "pos", first))
        o["morph"] = self.morph(self._words(layers, "morph", first))
        o["lemma"] = self.lemma(self._words(layers, "lemma", first))
        pos_p = torch.softmax(o["pos"].float(), -1).detach().to(o["pos"].dtype)
        ner_in = torch.cat([self._words(layers, "ner", first), pos_p], -1)
        o["ner"] = (self.ner(ner_in, wm) if isinstance(self.ner, NerLSTMHead)
                    else self.ner(ner_in))
        ner_p = torch.softmax(o["ner"].float(), -1).detach().to(o["ner"].dtype)

        # DEP
        d = torch.cat([self._words(layers, "dep", first), pos_p, ner_p], -1)
        B = d.size(0)
        cand = torch.cat([self.root.expand(B, 1, -1), d], 1)           # [B,W+1,·]
        arc = self.arc.pairwise(self.arc_dep(d), self.arc_head(cand)).squeeze(-1)
        allowed = torch.cat([wm.unsqueeze(-1),
                             self._same_sentence(batch["sent_of_word"], wm)], -1)
        o["arc"] = arc.masked_fill(~allowed, NEG)                      # [B,W,W+1]
        if not predict_heads:
            head = batch["dep_head"].clamp(min=0)
        elif self.tree_decode:
            head = decode_trees(o["arc"], batch["sent_of_word"], wm)
        else:
            head = o["arc"].argmax(-1)
        hrep = torch.gather(self.rel_head(cand), 1,
                            head.unsqueeze(-1).expand(-1, -1, self.rel.U.size(1)))
        o["rel"] = self.rel.paired(self.rel_dep(d), hrep)              # [B,W,53]
        o["rel_head"] = head

        # SRL
        s = self._words(layers, "srl", first)
        o["srl_pred"] = self.srl_pred(s)
        if predict:
            fb, fp = (o["srl_pred"].argmax(-1).bool() & wm).nonzero(as_tuple=True)
        else:
            fb, fp = batch["frame_batch"], batch["frame_pred"]
        o["frame_batch"], o["frame_pred"] = fb, fp
        if self.srl_mode == "conditioned":
            if predict:
                raise NotImplementedError(
                    "the conditioned SRL head scores given predicates; decoding "
                    "predicted ones is the hybrid's job and is not built")
            o["srl_role"] = self._srl_conditioned(batch, s.size(1))
        elif len(fb) and self.srl_ctx is not None:
            same = self._same_sentence(batch["sent_of_word"], wm)[fb, fp]   # [F,W]
            # Each frame's sentence, left-aligned and padded to the longest.
            start = same.float().argmax(1)
            end = same.size(1) - 1 - same.flip(1).float().argmax(1)
            n = end - start + 1
            L = int(n.max())
            W = s.size(1)
            m = torch.arange(L, device=s.device).unsqueeze(0) < n.unsqueeze(1)
            idx = start.unsqueeze(1) + torch.arange(L, device=s.device)
            words = s[fb.unsqueeze(1), idx.clamp(max=W - 1)] * m.unsqueeze(-1)
            lg = self.srl_ctx(words, fp - start, m)                      # [F,L,C]
            # Back to window positions; padding goes to a dummy last column so
            # it can never overwrite a real word of a shorter sentence.
            role = s.new_full((len(fb), W + 1, lg.size(-1)), NEG, dtype=lg.dtype)
            role.scatter_(1, idx.masked_fill(~m, W).unsqueeze(-1).expand(-1, -1, lg.size(-1)), lg)
            o["srl_role"] = role[:, :W].masked_fill(~same.unsqueeze(-1), NEG)  # [F,W,42]
        elif len(fb):
            pr = self.srl_p(s)[fb, fp]                                 # [F,d]
            ar = self.srl_a(s)[fb]                                     # [F,W,d]
            role = self.srl_role.against(pr, ar)
            same = self._same_sentence(batch["sent_of_word"], wm)[fb, fp]
            o["srl_role"] = role.masked_fill(~same.unsqueeze(-1), NEG)  # [F,W,42]
        else:
            o["srl_role"] = s.new_zeros(0, s.size(1), self.sizes["srl"])

        # Sentence layers
        o["cls"] = self.cls(self._pool(self._words(layers, "cls", first), batch, "cls"))
        o["sentiment"] = self.sentiment(
            self._pool(self._words(layers, "sentiment", first), batch, "sentiment"))

        if self.phase2 and "coref_ok" in batch:
            cl = layers if self.coref_lora is None else self._coref_layers(batch)
            cw = self.coref.words(self.mix["coref"](cl), first, wm,
                                  batch["attention_mask"])
            o["coref_scores"], o["coref_cand"] = self.coref.antecedents(cw, wm)
            o["coref_a"] = cw
            if len(batch["coref_head"]):
                o["coref_span"], o["coref_span_pos"] = self.coref.spans(
                    o["coref_a"], batch["coref_batch"], batch["coref_head"],
                    batch["sent_of_word"])
            if self.rel_markers:
                o = self._marker_heads(layers, batch, o)
            else:
                o = self._relation_heads(self._relation_layers(batch) if self.rel_lora is not None
                                         else layers, batch, o)
        return o


# ── losses ──────────────────────────────────────────────────────────
HEADS = ("pos", "morph", "lemma", "ner", "arc", "rel", "srl_pred", "srl_role",
         "cls", "sentiment")
TARGET = {"pos": "pos", "morph": "morph", "lemma": "lemma", "ner": "ner",
          "arc": "dep_head", "rel": "dep_rel", "srl_pred": "srl_pred",
          "srl_role": "frame_roles", "sentiment": "sentiment"}


def _ce(logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Mean CE over supervised positions, and how many there were.

    An all-ignored batch returns a zero that still carries a graph, rather
    than the NaN ``F.cross_entropy`` produces for an empty mean.
    """
    flat_t = target.reshape(-1)
    n = int((flat_t != IGNORE).sum())
    if n == 0:
        return logits.sum() * 0.0, 0
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), flat_t,
                           ignore_index=IGNORE), n


PHASE2_HEADS = ("coref", "coref_span", "relation", "relation_evidence", "ent",
                "ent_span", "relation_rank", "ent_span_rank", "fact_attr", "relation_distil", "link")
RELATION_HEADS = ("relation", "relation_evidence", "ent", "relation_kd", "ent_span",
                  "relation_rank", "ent_span_rank", "fact_attr", "relation_distil", "link")
# Fixed weights on top of the per-head loss scale: DREEAM weighs its evidence
# term at 0.1 of the relation loss.
# The label-ranking terms are off unless asked for (--head-weight relation_rank=0.5).
HEAD_WEIGHT = {"relation_evidence": 0.1, "relation_rank": 0.0, "ent_span_rank": 0.0}


def coref_targets(batch: dict, cand: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """``[B,W,k+1]`` gold antecedent mask; column 0 (dummy) where a word has
    no gold antecedent among its *valid* candidates, including non-mentions.
    Early words have fewer than k real candidates and ``topk`` pads with
    masked ones; a gold match there would put the target on a NEG score."""
    B, W, k = cand.shape
    cl = torch.full((B, W), -1, dtype=torch.long, device=cand.device)
    cl[batch["coref_batch"], batch["coref_head"]] = batch["coref_cluster"]
    cj = torch.gather(cl, 1, cand.view(B, -1)).view(B, W, k)
    gold = (cj == cl.unsqueeze(-1)) & (cl.unsqueeze(-1) >= 0) & (scores[..., 1:] > NEG / 2)
    dummy = ~gold.any(-1, keepdim=True)
    return torch.cat([dummy, gold], -1)


def _zero(o: dict) -> torch.Tensor:
    return (o["pos"] if "pos" in o else o["_anchor"]).sum() * 0.0


def phase2_losses(o: dict, batch: dict) -> dict[str, tuple[torch.Tensor, int]]:
    out = {}
    ok = batch["coref_ok"]
    if "coref_scores" in o and ok.any():
        s = o["coref_scores"]                                          # [B,W,k+1]
        gold = coref_targets(batch, o["coref_cand"], s)
        wm = batch["word_mask"] & ok.unsqueeze(1)
        nll = torch.logsumexp(s, -1) - torch.logsumexp(s.masked_fill(~gold, NEG), -1)
        n = int(wm.sum())
        # wl-coref's auxiliary BCE (weight 0.5) over the real candidates and
        # the dummy: it keeps teaching after the likelihood term has converged.
        real = torch.cat([torch.ones_like(s[..., :1], dtype=torch.bool), s[..., 1:] > NEG / 2], -1)
        real = real & wm.unsqueeze(-1)
        bce = F.binary_cross_entropy_with_logits(s[real].clamp(-50, 50), gold[real].float())
        out["coref"] = (nll[wm].mean() + 0.5 * bce, n)
    else:
        out["coref"] = (_zero(o), 0)
    if "coref_span" in o:
        lg, pos = o["coref_span"], o["coref_span_pos"]
        st = (pos == batch["coref_start"].unsqueeze(1)).float().argmax(1)
        en = (pos == batch["coref_end"].unsqueeze(1)).float().argmax(1)
        r = (lg.size(1) - 1) // 2
        inr = ((batch["coref_start"] - batch["coref_head"]).abs() <= r) & \
              ((batch["coref_end"] - batch["coref_head"]).abs() <= r)
        # A target outside the head's sentence sits on a masked position:
        # LingMess mentions can cross our sentence splits.
        m_ = torch.arange(len(st), device=lg.device)
        inr = inr & (lg[m_, st, 0] > NEG / 2) & (lg[m_, en, 1] > NEG / 2)
        if inr.any():
            loss = F.cross_entropy(lg[inr, :, 0], st[inr]) + F.cross_entropy(lg[inr, :, 1], en[inr])
            out["coref_span"] = (loss, int(inr.sum()))
        else:
            out["coref_span"] = (lg.sum() * 0.0, 0)
    else:
        out["coref_span"] = (_zero(o), 0)
    if "relation" in o and len(o["relation"]):
        out["relation"] = (atlop_loss(o["relation"], batch["pair_labels"],
                                      batch.get("pair_label_mask")), len(o["relation"]))
        out["relation_rank"] = (rank_loss(o["relation"], batch["pair_labels"],
                                          batch.get("pair_label_mask")), len(o["relation"]))
    else:
        out["relation"] = out["relation_rank"] = (_zero(o), 0)
    if "ent" in o and "ent" in batch:
        out["ent"] = _ce(o["ent"], batch["ent"])
    else:
        out["ent"] = (_zero(o), 0)
    if "span" in o and len(o["span"]):
        out["ent_span"] = (atlop_loss(o["span"], batch["span_labels"], batch.get("span_label_mask")),
                           len(o["span"]))
        out["ent_span_rank"] = (rank_loss(o["span"], batch["span_labels"],
                                          batch.get("span_label_mask")), len(o["span"]))
    else:
        out["ent_span"] = out["ent_span_rank"] = (_zero(o), 0)
    kd = o.get("relation_kd_old")
    if kd is not None and len(o.get("relation", [])) and "rel_label_cols" in batch:
        out["relation_kd"] = (kd_margin_loss(o["relation"], kd, batch["rel_label_cols"]),
                              len(o["relation"]))
    else:
        out["relation_kd"] = (_zero(o), 0)
    if "kd_margin" in batch and len(o.get("relation", [])) and "rel_label_cols" in batch:
        ok = torch.isfinite(batch["kd_margin"]).any(1)
        out["relation_distil"] = (distil_loss(o["relation"], batch["kd_margin"],
                                              batch["rel_label_cols"]), int(ok.sum()))
    else:
        out["relation_distil"] = (_zero(o), 0)
    if "fact_attr" in o:
        ok = o["fact_attr_ok"]
        tb = {k + "_ok": batch[k][ok] for k in ("attr_polarity", "attr_modality",
                                                "attr_holder", "attr_time")}
        out["fact_attr"] = (fact_attr_loss(o["fact_attr"], tb), int(ok.sum()))
    else:
        out["fact_attr"] = (_zero(o), 0)
    if "link" in o and len(o["link"]):
        y = o["link_y"]
        pos = y.sum().clamp(min=1)
        wt = torch.where(y > 0.5, (len(y) - pos) / pos, torch.ones_like(y)).clamp(max=20)
        out["link"] = (F.binary_cross_entropy_with_logits(o["link"].float(), y, weight=wt), len(y))
    else:
        out["link"] = (_zero(o), 0)
    sa = o.get("relation_sent_att")
    if sa is not None and batch["pair_ev_ok"].any():
        ok = batch["pair_ev_ok"]
        t = batch["pair_evidence"][ok]
        kl = (t * (torch.log(t.clamp(min=1e-12)) - torch.log(sa[ok].clamp(min=1e-12)))).sum(-1)
        out["relation_evidence"] = (kl.mean(), int(ok.sum()))
    else:
        out["relation_evidence"] = (_zero(o), 0)
    return out


def losses(o: dict, batch: dict) -> dict[str, tuple[torch.Tensor, int]]:
    out = phase2_losses(o, batch) if "coref_ok" in batch else {}
    if "pos" not in o:                         # a relation-only pass
        return {h: v for h, v in out.items() if h in RELATION_HEADS}
    for h in HEADS:
        if h == "cls":
            ok = batch["cls_ok"]
            n = int(ok.sum())
            out[h] = ((F.binary_cross_entropy_with_logits(
                o["cls"][ok].float(), batch["cls"][ok]), n) if n
                else (o["cls"].sum() * 0.0, 0))
        elif h == "rel":
            # Only where the gold arc is supervised: the label is scored on it.
            t = batch["dep_rel"].masked_fill(batch["dep_head"] == IGNORE, IGNORE)
            out[h] = _ce(o["rel"], t)
        else:
            out[h] = _ce(o[h], batch[TARGET[h]])
    return out

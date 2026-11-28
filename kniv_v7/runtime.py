"""kniv v7 inference: text (or conversation turns) to a full analysis.

    from kniv_v7 import Kniv
    k = Kniv("path/to/kniv-v7-xlarge-u-en")                # ONNX, fp32
    out = k.analyse("Ada Lovelace was born in London in 1815.",
                    relations=[{"name": "place of birth", "description": "where the head was born"}])

Per window (text is split into sentences and packed into windows of up to
512 words): tokens; per word POS, morphology, lemma, dependency head and
label; named entities; semantic-role frames; per sentence an utterance class
and sentiment; coreference clusters; entities (six coarse types, or
the caller's entity types) and facts against the caller's relations, each
with polarity, modality, holder and time.

The model runs as eight graphs (``onnx/``); this module is the host code
around them -- windows, subword maps, marker text, and every decoding step
-- and needs only numpy, onnxruntime and tokenizers. ``backend`` swaps the
graphs for another implementation of the same interface (the PyTorch
reference in the kniv-nlp-models repository).
"""
from __future__ import annotations

import bisect
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .entities import bio_spans, build_entities
from .windows import Document, build_windows, tokenize

NEG = -1e4
ENT_TYPES = sorted({"LOC", "MISC", "NUM", "ORG", "PER", "TIME"})
ENT_TAGS = ["O"] + [f"{p}-{t}" for t in ENT_TYPES for p in ("B", "I")]
POLARITIES = ["positive", "negative"]
MODALITIES = ["asserted", "hypothetical", "planned", "desired", "questioned", "reported"]
MARKER = "*"
MARKER_MAX_SUBWORDS = 1024
LABEL_MAX_SUBWORDS = 48
SPAN_MAX_WIDTH = 12


# ── backends ─────────────────────────────────────────────────────────
class OnnxBackend:
    """The eight graphs in onnxruntime. ``variant="fp16"``: the encoder
    graphs in half precision; ``int8=True``: the quantized graphs a release
    ships: 8-bit block-wise (``-q8e``: ``MatMulNBits`` linears, per-row INT8
    embedding tables) where present (v8: ``plain``, ``marker``,
    ``verifier``), else INT8 (``plain`` and ``marker``; in the small
    students the head graphs too), ``label`` in FP16."""

    def __init__(self, onnx_dir: Path, int8: bool = False, providers=None, variant: str | None = None):
        import onnxruntime as ort
        self.dir = Path(onnx_dir)
        # int8: the 8-bit block-wise graphs, else INT8; the label graph (run
        # once per schema) in FP16.
        self.variant = variant or ("q8e,int8,fp16" if int8 else None)
        self.providers = providers or ["CPUExecutionProvider"]
        self._ort, self._sess = ort, {}

    def _session(self, name: str):
        if name not in self._sess:
            # ``variant``: a suffix, or a fallback chain ("int8,fp16"): the
            # first that exists for this graph, else the fp32 graph.
            path = self.dir / f"{name}.onnx"
            for v in (self.variant or "").split(","):
                if v and (self.dir / f"{name}-{v}.onnx").exists():
                    path = self.dir / f"{name}-{v}.onnx"
                    break
            self._sess[name] = self._ort.InferenceSession(str(path), providers=self.providers)
        return self._sess[name]

    def run(self, name: str, **inputs) -> list[np.ndarray]:
        s = self._session(name)
        want = {i.name for i in s.get_inputs()}
        return s.run(None, {k: v for k, v in inputs.items() if k in want})


# ── text to windows and features ─────────────────────────────────────
def windows(text: str | None = None, turns=None) -> list[dict]:
    """Paragraphs (split at blank lines) or ``(speaker, text)`` turns into
    windows of up to 512 words; sentences never cross a window."""
    if turns is not None:
        doc = Document("doc", "conversation", "infer", units=[t for _, t in turns],
                       speakers=[s for s, _ in turns])
    else:
        doc = Document("doc", "text", "infer",
                       units=[p for p in (text or "").split("\n\n") if p.strip()])
    return build_windows(doc, tokenize, max_tokens=512, min_tokens=1)


class Tok:
    """The encoder's tokenizer (``tokenizer.json``), as the training code
    called it."""

    def __init__(self, path: Path, pad_id: int, sep_id: int):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(str(path))
        self.t.no_padding()
        self.t.no_truncation()
        self.pad, self.sep = pad_id, sep_id

    def encode(self, text: str):
        e = self.t.encode(text, add_special_tokens=True)
        return e.ids, e.offsets

    def labels(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Label texts, each cut to 48 subwords (keeping the final special
        token), padded: ``(ids, mask) [K,L]``."""
        rows = []
        for t in texts:
            ids, _ = self.encode(t)
            if len(ids) > LABEL_MAX_SUBWORDS:
                ids = ids[:LABEL_MAX_SUBWORDS - 1] + ids[-1:]
            rows.append(ids)
        L = max(len(r) for r in rows)
        ids = np.full((len(rows), L), self.pad, dtype=np.int64)
        mask = np.zeros((len(rows), L), dtype=np.int64)
        for i, r in enumerate(rows):
            ids[i, :len(r)], mask[i, :len(r)] = r, 1
        return ids, mask


def align(words: list[str], tok: Tok, max_subwords: int):
    """``(ids, first_subword, limit)``: each word's first subword (-1: none),
    and how many leading words fit in ``max_subwords``."""
    starts, pos = [], 0
    for w in words:
        starts.append(pos)
        pos += len(w) + 1
    ids, offs = tok.encode(" ".join(words))
    first = [-1] * len(words)
    for ti, (s, e) in enumerate(offs):
        if e <= s:
            continue
        wi = bisect.bisect_right(starts, e - 1) - 1
        if first[wi] < 0:
            first[wi] = ti
    limit = len(words)
    if len(ids) > max_subwords:
        cut = max_subwords - 1
        ids = list(ids[:cut]) + [tok.sep]
        for i, f in enumerate(first):
            if f >= cut:
                limit = i
                break
    return list(ids), first[:limit], limit


def word_ends(first: np.ndarray, n: int) -> np.ndarray:
    end = np.ones(len(first), dtype=np.int64)
    nxt = n - 1
    for i in range(len(first) - 1, -1, -1):
        f = int(first[i])
        if 0 <= f < nxt:
            end[i], nxt = nxt, f
        else:
            end[i] = min(max(f, 0) + 1, n)
    return end


def marker_input(tokens, sentence_spans, entities, tok: Tok, turns=None, participants=None):
    """The marker text: the window with ``*`` around every
    mention and ``* role * :`` opening each turn; each mention's start-marker
    position (-1 past the limit), speakers' turns first."""
    starts, ends = set(), set()
    for ms in entities:
        for a, b in ms:
            starts.add(int(a)); ends.add(int(b) - 1)
    words, marker_of = [], {}
    turn_at = dict(turns or [])
    spk_word: list[list[int]] = [[] for _ in (participants or [])]
    for i, w in enumerate(tokens):
        if i in turn_at:
            spk_word[turn_at[i]].append(len(words))
            words += [MARKER, participants[turn_at[i]], MARKER, ":"]
        if i in starts:
            marker_of[i] = len(words)
            words.append(MARKER)
        words.append(w)
        if i in ends:
            words.append(MARKER)
    ids, first, limit = align(words, tok, MARKER_MAX_SUBWORDS)
    pos = [[first[marker_of[int(a)]] if marker_of[int(a)] < limit else -1 for a, _ in ms]
           for ms in entities]
    spk = [[first[w] if w < limit else -1 for w in ws] for ws in spk_word]
    return ids, spk + pos


def speaker_turns(sentence_spans, speakers, participants):
    out, last = [], None
    for j, (s, _) in enumerate(sentence_spans):
        who = speakers[j] if speakers and j < len(speakers) else None
        if who and who != last and who in participants:
            out.append((s, participants.index(who)))
        last = who
    return out


# ── decoding ─────────────────────────────────────────────────────────
def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return (x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))).astype(np.float32)


def bio_constraints(tags: list[str]):
    C = len(tags)
    allowed = np.ones((C, C), dtype=bool)
    start = np.ones(C, dtype=bool)
    for j, t in enumerate(tags):
        if t.startswith("I-"):
            start[j] = False
            for i, s in enumerate(tags):
                allowed[i, j] = s in (f"B-{t[2:]}", t)
    return allowed, start


def viterbi(logp, allowed, start, keep=None) -> np.ndarray:
    NEGV = -1e9
    T, C = logp.shape
    lp = logp.copy()
    if keep is not None:
        lp[~keep] = NEGV
    trans = np.where(allowed, 0.0, NEGV)
    score = np.where(start, lp[0], NEGV)
    back = np.zeros((T, C), dtype=np.int32)
    for t in range(1, T):
        cand = score[:, None] + trans
        back[t] = cand.argmax(0)
        score = cand.max(0) + lp[t]
    path = np.zeros(T, dtype=np.int32)
    path[-1] = score.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _cycle(heads):
    state = [0] * len(heads)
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
    N = S.shape[0]
    heads = S.argmax(1)
    heads[0] = -1
    cyc = _cycle(heads)
    if cyc is None:
        return heads
    inC = set(cyc)
    rest = [i for i in range(N) if i not in inC]
    c = len(rest)
    S2 = np.full((c + 1, c + 1), -np.inf)
    S2[:c, :c] = S[np.ix_(rest, rest)]
    held = S[cyc, heads[cyc]]
    enter = S[np.ix_(cyc, rest)] - held[:, None]
    S2[c, :c] = enter.max(0)
    leave = S[np.ix_(rest, cyc)]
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


def decode_trees(arc: np.ndarray, sent: np.ndarray, wm: np.ndarray) -> np.ndarray:
    """One tree per sentence over ``arc [W, W+1]`` (column 0 the root):
    head columns."""
    out = arc.argmax(-1)
    lp = log_softmax(arc)
    for s in np.unique(sent[wm & (sent >= 0)]):
        w = np.nonzero((sent == s) & wm)[0]
        n = len(w)
        S = np.full((n + 1, n + 1), -np.inf)
        S[1:, 0] = lp[w, 0]
        S[1:, 1:] = lp[np.ix_(w, w + 1)]
        np.fill_diagonal(S, -np.inf)
        h = tree_heads(S)
        out[w] = np.where(h[1:] == 0, 0, w[np.maximum(h[1:] - 1, 0)] + 1)
    return out


def apply_script(word: str, script: str) -> str:
    case, strip, append = script.split("|", 2)
    w = word.lower() if case else word
    return w[:len(w) - int(strip)] + append


def link_clusters(antecedent: dict[int, int]) -> list[list[int]]:
    parent: dict[int, int] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for w, a in antecedent.items():
        parent[find(w)] = find(a)
    groups: dict[int, list[int]] = defaultdict(list)
    for w in parent:
        groups[find(w)].append(w)
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def _predicate_text(f: dict) -> str:
    """An open fact's predicate as the label encoder reads it: its words, or
    for a copula or an apposition its phrase ("is the chief executive of")."""
    return (f["predicate"].get("phrase") or f["predicate"]["text"]).lower()


def label_text(rel: dict) -> str:
    return f"relation: {rel['name']}. {rel['description']}" if rel.get("description") \
        else f"relation: {rel['name']}"


def type_text(t: dict) -> str:
    return f"entity type: {t['name']}. {t['description']}" if t.get("description") \
        else f"entity type: {t['name']}"


def span_candidates(sent: np.ndarray, word_ok: np.ndarray) -> list[tuple[int, int]]:
    """Every span of up to 12 words inside one sentence (``TypeCollator``)."""
    out, n = [], len(sent)
    for s in range(n):
        if not word_ok[s] or sent[s] < 0:
            continue
        for e in range(s + 1, min(s + SPAN_MAX_WIDTH, n) + 1):
            if sent[e - 1] != sent[s]:
                break
            if word_ok[e - 1]:
                out.append((s, e))
    return out


def decode_spans(logits: np.ndarray, spans, offset: float = 0.0, proposals: set | None = None,
                 boost: float = 0.0) -> list[tuple[int, int, int]]:
    """Greedy flat decoding (``kdata.decode_spans``), one window.
    ``proposals``: ``(start, end)`` spans the entity-mention head found; their
    margin is raised by ``boost`` before the greedy pass."""
    if not len(logits):
        return []
    margin = logits[:, 1:] - logits[:, :1] - offset
    best, j = margin.max(1), margin.argmax(1)
    if proposals and boost:
        best = best + boost * np.array([sp in proposals for sp in spans], dtype=best.dtype)
    taken = np.zeros(max(e for _, e in spans) + 1, dtype=bool)
    out = []
    for i in np.argsort(-best, kind="stable"):
        if best[i] <= 0:
            break
        s, e = spans[i]
        if taken[s:e].any():
            continue
        taken[s:e] = True
        out.append((s, e, int(j[i])))
    return sorted(out)


PROFORMS = {"there", "here", "it", "its", "this", "that", "these", "those", "they", "them", "their", "he", "him",
            "his", "she", "her", "hers", "we", "us", "our", "you", "your", "i", "me", "my", "which", "who", "what"}


SPATIAL_PROFORMS = {"there", "here"}


def drop_proforms(tokens, ents, mode=True):
    """Entities whose every mention is a single pro-form word dropped: with no named mention the entity
    carries no name. ``mode`` "spatial": only "there" and "here" (the setting v8 ships: dropping pronouns as
    well cost 1-3 points of M1 precision, the relation pass losing their markers); True / "all": every
    pro-form (``PROFORMS``). An entity coreference links to a named mention keeps every mention."""
    words = SPATIAL_PROFORMS if mode == "spatial" else PROFORMS
    return [e for e in ents if not all(b - a == 1 and tokens[a].lower() in words for a, b in e["mentions"])]


ARTICLES = {"the", "a", "an"}


def trim_articles(tokens, sp, nodes):
    """The returned mentions without a leading article, on mentions of two words or more: always when lower
    case, at a sentence start when capitalised. Speakers and nodes without spans are left as they are."""
    starts = {int(s) for s, _ in sp}

    def cut(a, b):
        t = tokens[a]
        return (a + 1, b) if b - a > 1 and (t in ARTICLES or (a in starts and t.lower() in ARTICLES)) else (a, b)
    out = []
    for n in nodes:
        if n.get("speaker") or not n.get("spans"):
            out.append(n)
            continue
        ms = [cut(int(a), int(b)) for a, b in n["spans"]]
        out.append({**n, "text": " ".join(tokens[ms[0][0]:ms[0][1]]),
                    "mentions": [" ".join(tokens[a:b]) for a, b in ms], "spans": [list(m) for m in ms]})
    return out


# ── the pipeline ─────────────────────────────────────────────────────
class Kniv:
    """A released kniv v7 model directory (``onnx/``, ``tokenizer.json``,
    ``calibration.json``, ``label_bank.json``), or any ``backend`` with the
    same graphs."""

    def __init__(self, path, backend=None, int8: bool = False, providers=None,
                 variant: str | None = None, verifier: bool = True):
        self.path = Path(path)
        self.meta = json.loads((self.path / "onnx" / "onnx_meta.json").read_text())
        self.labels = self.meta["labels"]
        self.tok = Tok(self.path / "tokenizer.json", self.meta["pad_token_id"],
                       self.meta["sep_token_id"])
        self.backend = backend or OnnxBackend(self.path / "onnx", int8, providers, variant)
        cal_path = self.path / "calibration.json"
        self.cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
        bank_path = self.path / "label_bank.json"
        rd = []
        if bank_path.exists():
            rd = [r["name"] for r in json.loads(bank_path.read_text())["relations"]
                  if r.get("calibrated")]
        # Relations calibrated one by one: their own dev-tuned offset, else the global
        # one; every other relation: unseen_offset (the two never stack).
        self.rel_offsets = ({n: float(self.cal["rel_offset"]) for n in rd}
                            if "rel_offset" in self.cal else {})
        self.rel_offsets.update(self.cal.get("rel_offsets") or {})
        self.unseen_offset = float(self.cal.get("unseen_offset", 0.0))
        self.zs_offset = float(self.cal.get("offset", 0.0))
        self.top = int(self.cal.get("rel_top", 4))
        self.ent_o_bias = float(self.cal.get("ent_o_bias", 0.0))
        self.coref_bias = float(self.cal.get("coref_link_bias", 0.0))
        self.entity_coref = self.cal.get("entity_coref", "all")
        self.span_offset = float(self.cal.get("span_offset", 0.0))
        self.span_boost = self.cal.get("span_boost")     # None: the span head alone
        self._label_cache: dict[tuple, np.ndarray] = {}
        self._rd = set(rd)
        # Entity types through their own label graph where the model has one (v8).
        self.type_graph = "type_label" if "type_label" in self.meta["graphs"] else "label"
        # A second type label path, where the release has one: it names the type of each entity the first
        # path kept. The entities, and so the facts, are the same with and without it.
        self.relabel_graph = "type_relabel" if "type_relabel" in self.meta["graphs"] else None
        # v8: the fact verifier, where the release has one. It decides the
        # relations it was trained on (candidates down to ``floor`` under the
        # bar, kept at P >= ``threshold``), may veto Re-DocRED's relations in
        # prose below ``veto`` (0: off), and filters schema-free facts at
        # ``open_threshold``. Settings: calibration.json's "verifier".
        vc = self.cal.get("verifier") or {}
        self.ver_threshold = float(vc.get("threshold", 0.6))
        self.ver_floor = float(vc.get("floor", 3.0))
        self.ver_veto = float(vc.get("veto", 0.05))
        self.open_threshold = float(vc.get("open_threshold", 0.2))
        # "margin": candidates with a speaker argument keep the margin rule
        self.ver_speakers = vc.get("speakers", "verifier")
        # which relations the verifier decides: "trained" (the ones it was trained on; the margin or the route
        # decides the rest), "conversation" (in a conversation, every relation; elsewhere the trained ones) or
        # "all" (every relation everywhere)
        self.ver_scope = vc.get("scope", "trained")
        # v8: the route for never-trained relations, where the release has one:
        # relations the verifier does not decide and that have no offset of their
        # own go to another run's relation step (its label, marker and attribute
        # graphs, sharing the encoder body) at that run's bar, which moves with
        # this one's (calibration.json's "route").
        self.route = self.cal.get("route") if "route_marker" in self.meta["graphs"] else None
        # v8: a leading article dropped from the reported mentions of two words or more ("the relationship" ->
        # "relationship"; capitalised only at a sentence start, so "The Hague" mid-sentence stays). The relation
        # and verifier passes read the entity step's spans; only what is returned changes.
        self.trim_articles = bool(self.cal.get("trim_articles", False))
        # v8: entities made only of single pro-form words ("there", "it") dropped (drop_proforms above)
        self.drop_proforms = self.cal.get("drop_proforms", False)      # True / "all", or "spatial"
        self._unseen0 = self.unseen_offset
        self.verifier = None
        if verifier and (self.path / "onnx" / "verifier_meta.json").exists():
            from .verifier import Verifier
            self.verifier = Verifier(self)

    def run(self, name, **x):
        return self.backend.run(name, **x)

    # ── public ──────────────────────────────────────────────────────
    def analyse(self, text: str | None = None, turns=None, relations=(), entity_types=None,
                linguistic: bool = True, top: int | None = None, open_facts: bool = False) -> list[dict]:
        """``text`` (paragraphs separated by blank lines) or ``turns``
        (``(speaker, text)`` pairs); ``relations`` and ``entity_types`` as
        ``{"name", "description"?}``. One result per window. ``open_facts``:
        also schema-free facts decoded from the linguistic layer
        (``kniv_v7.open_facts``), each with its nearest known relation."""
        out = []
        for w in windows(text, turns):
            r = self.window(w, list(relations), entity_types, linguistic or open_facts, top or self.top)
            if open_facts:
                from .open_facts import decode
                facts = decode(r)
                if self.verifier is not None:
                    facts = self.verify_open(w, facts, self.open_threshold)
                r["open_facts"] = self.nearest_relations(facts, list(relations))
                if not linguistic:
                    for k in ("words", "ner", "srl", "sentence_layers", "coref"):
                        r.pop(k, None)
            out.append(r)
        return out

    def nearest_relations(self, facts: list[dict], relations=()) -> list[dict]:
        """Each open fact's nearest relation by the label encoder: among
        ``relations`` if given, else the label bank's; ``{"name", "similarity"}``
        (cosine of "relation: <predicate lemma>" and the relation's text)."""
        if not facts:
            return facts
        rels = list(relations) or getattr(self, "_bank_relations", None)
        if not rels:
            bank = self.path / "label_bank.json"
            rels = self._bank_relations = ([{"name": r["name"], "description": r.get("description")}
                                            for r in json.loads(bank.read_text())["relations"]
                                            if "DEPRECATED" not in r["name"]]
                                           if bank.exists() else [])
        if not rels:
            return facts
        R = self._relation_matrix(rels)
        P = self.label_emb([f"relation: {_predicate_text(f)}" for f in facts]).astype(np.float32)
        P = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-6)
        S = P @ R.T
        for f, row in zip(facts, S):
            j = int(row.argmax())
            f["nearest_relation"] = {"name": rels[j]["name"], "similarity": round(float(row[j]), 4)}
        return facts

    def extract(self, text=None, turns=None, relations=(), entity_types=None, top=None):
        """Entities and facts only (no linguistic layer in the output)."""
        return self.analyse(text, turns, relations, entity_types, linguistic=False, top=top)

    # ── one window ──────────────────────────────────────────────────
    def window(self, w: dict, relations, entity_types, linguistic: bool, top: int) -> dict:
        tokens, sp = w["tokens"], [tuple(x) for x in w["sentence_spans"]]
        ids, first, W = align(tokens, self.tok, self.meta["max_subwords"])
        sent = np.full(W, -1, dtype=np.int64)
        for j, (s, e) in enumerate(sp):
            sent[s:min(e, W)] = j
        first = np.asarray(first, dtype=np.int64)
        wm = first >= 0
        x = {"input_ids": np.asarray([ids], dtype=np.int64),
             "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
             "first_subword": np.maximum(first, 0)[None], "word_end": word_ends(first, len(ids))[None],
             "word_mask": wm[None], "sent_of_word": sent[None],
             "sent_ids": np.arange(len(sp), dtype=np.int64)}
        o = dict(zip(self.meta["graphs"]["plain"]["outputs"], self.run("plain", **x)))
        out = {"tokens": tokens, "analysed_words": W,
               "sentences": [{"start": s, "end": e} for s, e in sp]}
        if w.get("sentence_speakers") and any(w["sentence_speakers"]):
            for d, who in zip(out["sentences"], w["sentence_speakers"]):
                d["speaker"] = who
        coref = self.coref(o, sent, wm, W)
        if linguistic:
            out.update(self.linguistic(o, tokens, sp, sent, wm, W))
            out["coref"] = [[list(m) for m in c] for c in coref]
        ents = self.entities(o, tokens, sp, sent, wm, W, coref, entity_types)
        out["entities"], out["facts"] = self.relations(w, tokens, sp, ents, relations, top)
        if self.trim_articles:
            out["entities"] = trim_articles(tokens, sp, out["entities"])
        return out

    def linguistic(self, o, tokens, sp, sent, wm, W) -> dict:
        L = self.labels
        pos = o["pos"][0].argmax(-1)
        morph = o["morph"][0].argmax(-1)
        lemma = o["lemma"][0].argmax(-1)
        head = decode_trees(o["arc"][0], sent, wm)
        rel = self.run("dep_rel", rel_dep=o["rel_dep"], rel_head=o["rel_head"],
                       head=head[None].astype(np.int64))[0][0].argmax(-1)
        words = [{"pos": L["pos"][pos[i]], "morph": L["morph"][morph[i]],
                  "lemma": apply_script(tokens[i], L["lemma"][lemma[i]]),
                  "head": int(head[i]), "deprel": L["dep"][rel[i]]} for i in range(W)]
        ner_tags = L["ner"]
        al, st = bio_constraints(ner_tags)
        ner = [[ner_tags[k] for k in viterbi(log_softmax(o["ner"][0, s:min(e, W)]), al, st)]
               for s, e in sp if s < W]
        ner_spans = [(t, s + a, s + b) for (s, _), tags in zip(sp, ner) for t, a, b in bio_spans(tags)]
        cls = 1 / (1 + np.exp(-o["cls"][0].astype(np.float64)))
        senti = o["sentiment"][0].argmax(-1)
        sentences = [{"cls": [L["cls"][k] for k in np.nonzero(cls[j] > 0.5)[0]],
                      "sentiment": L["sentiment"][senti[j]], "whole": bool(e <= W)}
                     for j, (s, e) in enumerate(sp)]
        return {"words": words, "ner": [list(x) for x in ner_spans],
                "srl": self.srl(o, sent, wm, W), "sentence_layers": sentences}

    def srl(self, o, sent, wm, W) -> list[dict]:
        tags = self.labels["srl"]
        preds = [int(p) for p in np.nonzero((o["srl_pred"][0].argmax(-1) == 1) & wm)[0]]
        if not preds:
            return []
        s = o["srl_words"][0]
        same = [(sent == sent[p]) & wm & (sent[p] >= 0) for p in preds]
        start = [int(np.argmax(m)) for m in same]
        end = [len(m) - 1 - int(np.argmax(m[::-1])) for m in same]
        n = [e - a + 1 for a, e in zip(start, end)]
        L = max(n)
        words = np.zeros((len(preds), L, s.shape[-1]), dtype=np.float32)
        mask = np.zeros((len(preds), L), dtype=bool)
        for f, (a, k) in enumerate(zip(start, n)):
            words[f, :k] = s[a:a + k]
            mask[f, :k] = True
        lg = self.run("srl_roles", words=words, pred=np.asarray(
            [p - a for p, a in zip(preds, start)], dtype=np.int64), mask=mask)[0]
        al, st = bio_constraints(tags)
        v = tags.index("V")
        frames = []
        for f, p in enumerate(preds):
            role = np.full((W, len(tags)), NEG, dtype=np.float32)
            idx = start[f] + np.arange(n[f])
            role[idx] = lg[f, :n[f]]
            role[~same[f]] = NEG
            lp = log_softmax(role)
            keep = np.ones_like(lp, dtype=bool)
            keep[:, v] = False
            keep[p, :] = False
            keep[p, v] = True
            path = [tags[k] for k in viterbi(lp, al, st, keep)]
            frames.append({"predicate": p, "args": [list(x) for x in bio_spans(path) if x[0] != "V"]})
        return frames

    def coref(self, o, sent, wm, W) -> list[list[tuple[int, int]]]:
        """Clusters of inclusive word spans, as ``gold_eval.run_phase2``."""
        sc = o["coref_scores"][0].astype(np.float32).copy()
        sc[:, 0] += self.coref_bias
        best = sc.argmax(-1)
        cand = o["coref_cand"][0]
        ante = {w: int(cand[w, best[w] - 1]) for w in range(W) if best[w] > 0}
        clusters = link_clusters(ante)
        heads = [w for c in clusters for w in c]
        if not heads:
            return []
        lg, pos = self.run("coref_spans", coref_words=o["coref_words"],
                           heads=np.asarray(heads, dtype=np.int64), sent_of_word=sent[None])
        h = np.asarray(heads)[:, None]
        st = np.where(pos > h, -1e9, lg[..., 0]).argmax(1)
        en = np.where(pos < h, -1e9, lg[..., 1]).argmax(1)
        span = {w: (int(pos[i, st[i]]), int(pos[i, en[i]])) for i, w in enumerate(heads)}
        return [[span[w] for w in c] for c in clusters]

    def _relation_matrix(self, rels: list[dict]) -> np.ndarray:
        """Unit label vectors of ``rels``, 64 at a time; cached in memory, and
        on disk (``~/.cache/kniv``) for the label bank's (about a minute on CPU)."""
        import hashlib
        texts = [label_text(r) for r in rels]
        key = hashlib.sha1(("\n".join(texts) + str(self.path.resolve())).encode()).hexdigest()[:16]
        mem = self.__dict__.setdefault("_rel_mats", {})
        if key in mem:
            return mem[key]
        disk = Path.home() / ".cache" / "kniv" / f"relations-{key}.npy"
        if len(texts) > 64 and disk.exists():
            R = np.load(disk)
        else:
            R = np.concatenate([self.run("label", **dict(zip(("label_ids", "label_mask"),
                                                              self.tok.labels(texts[i:i + 64]))))[0]
                                for i in range(0, len(texts), 64)]).astype(np.float32)
            R = R / np.maximum(np.linalg.norm(R, axis=-1, keepdims=True), 1e-6)
            if len(texts) > 64:
                try:
                    disk.parent.mkdir(parents=True, exist_ok=True)
                    np.save(disk, R)
                except OSError:
                    pass
        mem[key] = R
        return R

    def label_emb(self, texts: list[str], graph: str = "label") -> np.ndarray:
        key = (graph,) + tuple(texts)
        if key not in self._label_cache:
            if len(self._label_cache) >= 256:
                self._label_cache.clear()
            ids, mask = self.tok.labels(texts)
            self._label_cache[key] = self.run(graph, label_ids=ids, label_mask=mask)[0]
        return self._label_cache[key]

    def entities(self, o, tokens, sp, sent, wm, W, coref, entity_types) -> list[dict]:
        """Typed spans (the caller's types through the span head, else the
        default entity head), grouped by ``build_entities``."""
        span_type: dict[tuple[int, int], str] = {}
        if entity_types:
            names = [t["name"] for t in entity_types]
            cands = span_candidates(sent, wm)
            if cands:
                # "entity type: <name>. <description>", as the span head trained
                # (no description: the name alone)
                temb = self.label_emb([type_text(t) for t in entity_types], self.type_graph)
                lg = self.run("span", span_words=o["span_words"],
                              start=np.asarray([s for s, _ in cands], dtype=np.int64),
                              end=np.asarray([e for _, e in cands], dtype=np.int64), type_emb=temb)[0]
                props = None
                if self.span_boost:             # the mention head's spans (BIO over the window's words)
                    al, st = bio_constraints(ENT_TAGS)
                    tags = [ENT_TAGS[x] for x in viterbi(log_softmax(o["ent"][0])[:W], al, st)]
                    props = {(a, b) for _, a, b in bio_spans(tags)}
                pred = decode_spans(lg, cands, self.span_offset, props, self.span_boost or 0.0)
                if pred and self.relabel_graph:
                    temb2 = self.label_emb([type_text(t) for t in entity_types], self.relabel_graph)
                    lg2 = self.run("span", span_words=o["span_words"],
                                   start=np.asarray([s for s, _, _ in pred], dtype=np.int64),
                                   end=np.asarray([e for _, e, _ in pred], dtype=np.int64), type_emb=temb2)[0]
                    pred = [(s, e, int(j)) for (s, e, _), j in zip(pred, lg2[:, 1:].argmax(1))]
            else:
                pred = []
            ner = []
            for s, e in sp:
                tags = ["O"] * (e - s)
                for a, b, t in pred:
                    if s <= a and b <= e:
                        span_type[(a, b)] = names[t]
                        tags[a - s] = "B-MISC"
                        for i in range(a + 1, b):
                            tags[i - s] = "I-MISC"
                ner.append(tags if s < W else None)
        else:
            al, st = bio_constraints(ENT_TAGS)
            lp = log_softmax(o["ent"][0])
            lp[:, 0] += self.ent_o_bias
            ner = [[ENT_TAGS[x] for x in viterbi(lp[s:min(e, W)], al, st)] if s < W else None
                   for s, e in sp]
        _, vertex = build_entities(tokens, [list(x) for x in sp], ner,
                                   [[list(m) for m in c] for c in coref], coref=self.entity_coref,
                                   min_entities=1)
        ents = []
        for v in vertex or []:
            ms = sorted({(sp[m["sent_id"]][0] + m["pos"][0], sp[m["sent_id"]][0] + m["pos"][1])
                         for m in v})
            ty = [span_type[m] for m in ms if m in span_type]
            ents.append({"type": max(set(ty), key=ty.count) if ty else v[0].get("type"),
                         "mentions": ms})
        return drop_proforms(tokens, ents, self.drop_proforms) if self.drop_proforms else ents

    def relations(self, w, tokens, sp, ents, relations, top):
        """Entities (speakers first in a conversation) and facts with their
        attributes."""
        _, first, W = align(tokens, self.tok, self.meta["max_subwords"])
        ok = [f >= 0 for f in first]
        speakers = w.get("sentence_speakers") or []
        parts = list(dict.fromkeys(s for s in speakers if s))
        turns = [(s, p) for s, p in speaker_turns(sp, speakers, parts) if s < W and ok[s]]
        nodes, spans = [], []
        for p, who in enumerate(parts):
            ms = [(s, s + 1) for s, q in turns if q == p]
            if ms:
                nodes.append({"type": "speaker", "text": who, "speaker": True})
                spans.append(ms)
        n_part = len(nodes)
        for e in ents:
            ms = [(a, b) for a, b in e["mentions"] if b <= W and ok[a]]
            if ms:
                nodes.append({"type": e["type"], "text": " ".join(tokens[ms[0][0]:ms[0][1]]),
                              "mentions": [" ".join(tokens[a:b]) for a, b in ms],
                              "spans": [list(m) for m in ms]})
                spans.append(ms)
        if len(spans) < 2 or not relations:
            return nodes, []
        part_turns = [(s, p) for s, p in turns if p < n_part]
        ids, men_pos = marker_input(tokens, sp, spans[n_part:], self.tok, turns=part_turns,
                                    participants=parts[:n_part])
        men_ent = [k for k, ms in enumerate(spans) for _ in ms]
        pos = [x for k in range(len(spans)) for x in men_pos[k]]
        E = len(spans)
        pairs = [(h, t) for h in range(E) for t in range(E) if h != t]
        routed = []
        wide = self.verifier is not None and (self.ver_scope == "all" or (self.ver_scope == "conversation" and bool(parts)))
        if self.route is not None and self.verifier is not None and not wide:
            routed = [r for r in relations if r["name"] not in self.verifier.trained and r["name"] not in self.rel_offsets]
            if routed:
                names_r = {r["name"] for r in routed}
                relations = [r for r in relations if r["name"] not in names_r]
        marker_in = dict(rm_input_ids=np.asarray([ids], dtype=np.int64),
                         rm_attention_mask=np.ones((1, len(ids)), dtype=np.int64),
                         men_pos=np.asarray(pos, dtype=np.int64), men_ent=np.asarray(men_ent, dtype=np.int64),
                         ent_ids=np.arange(E, dtype=np.int64),
                         pair_h=np.asarray([h for h, _ in pairs], dtype=np.int64),
                         pair_t=np.asarray([t for _, t in pairs], dtype=np.int64))
        route_facts = self._route(marker_in, pairs, routed, top) if routed else []
        if not relations:
            return nodes, route_facts
        temb = self.label_emb([label_text(r) for r in relations])
        logits, pair, labels, entv = self.run("marker", **marker_in, label_emb=temb)
        facts, keep = [], []
        ver = self.verifier
        names = [r["name"] for r in relations]
        off = np.array([self.rel_offsets.get(n, -self.unseen_offset) for n in names])
        veto_rd = not parts                       # Re-DocRED's relations in prose: the margin decides
        veto_on = veto_rd and self.ver_veto > 0
        decide = [ver is not None and (wide or n in ver.trained) and not (veto_rd and n in self._rd) for n in names]
        vetoable = [ver is not None and veto_on and n in self._rd and n in ver.trained for n in names]
        vc = []                                   # (pair index, relation index, margin, vetoable)
        for pi, ((h, t), row) in enumerate(zip(pairs, logits)):
            m = row[1:] - (row[0] + self.zs_offset) + off
            order = np.argsort(-m, kind="stable")
            spk = self.ver_speakers == "margin" and (nodes[h].get("speaker") or nodes[t].get("speaker"))
            if ver is not None and not spk:
                for k in [k for k in order if decide[k]][:top]:
                    if m[k] > -self.ver_floor:
                        vc.append((pi, int(k), float(m[k]), False))
                for k in order[:top]:
                    if vetoable[k] and m[k] > 0:
                        vc.append((pi, int(k), float(m[k]), True))
                order = [k for k in order if not decide[k] and not vetoable[k]]
            for k in order[:top]:
                if m[k] > 0:
                    facts.append({"head": h, "relation": relations[k]["name"], "tail": t,
                                  "margin": round(float(m[k]), 3)})
                    keep.append((pi, int(k)))
        verdicts = {}
        if vc:
            rec = {"tokens": tokens, "sentence_spans": [list(x) for x in sp], "speakers": w.get("sentence_speakers"),
                   "participants": parts, "entities": [[tuple(int(x) for x in m) for m in ms] for ms in spans],
                   "names": [n["text"] for n in nodes]}
            ver.extra = {r["name"]: r.get("description") or "" for r in relations} if wide else {}
            got = ver.score(rec, [(pairs[pi][0], pairs[pi][1], names[k]) for pi, k, _, _ in vc])
            lt = float(np.log(self.ver_threshold) - np.log1p(-self.ver_threshold))
            lv = float(np.log(self.ver_veto) - np.log1p(-self.ver_veto)) if self.ver_veto > 0 else 0.0
            for (pi, k, m, veto), v in zip(vc, got):
                p = None
                if v is not None:
                    p = 1 - v[1]
                    q = min(max(p, 1e-6), 1 - 1e-6)
                    lo = float(np.log(q) - np.log1p(-q))
                    m = min(m, lo - lv) if veto else lo - lt
                if m > 0:
                    h, t = pairs[pi]
                    f = {"head": h, "relation": names[k], "tail": t, "margin": round(m, 3)}
                    if p is not None:
                        f["verifier"] = round(p, 4)
                        verdicts[len(facts)] = v
                    facts.append(f)
                    keep.append((pi, k))
        if facts:
            pol, mod, hold, tim = self.run(
                "attr", pair=pair[[p for p, _ in keep]], labels=labels[[k for _, k in keep]], ent=entv)
            for f, a, b, c, d in zip(facts, pol, mod, hold, tim):
                f["polarity"] = POLARITIES[int(a.argmax())]
                f["modality"] = MODALITIES[int(b.argmax())]
                f["holder"] = None if c.argmax() == 0 else int(c.argmax()) - 1
                f["time"] = None if d.argmax() == 0 else int(d.argmax()) - 1
            from .verifier import VERDICTS, verdict_attributes
            for j, v in verdicts.items():         # a verified fact: polarity and modality from its verdict
                facts[j]["polarity"], facts[j]["modality"] = verdict_attributes(v)
                facts[j]["verdict"] = VERDICTS[int(np.argmax(v))]
        return nodes, facts + route_facts

    def _route(self, marker_in: dict, pairs, relations, top) -> list[dict]:
        """The routed relations' facts: the route's label and marker graphs, its
        bar (``unseen_offset``, moved by as much as this model's is moved from
        its calibration) and label-path offset, the margin rule, its attribute
        graph."""
        temb = self.label_emb([label_text(r) for r in relations], graph="route_label")
        logits, pair, labels, entv = self.run("route_marker", **marker_in, label_emb=temb)
        bar = float(self.route.get("unseen_offset", 0.0)) - (self._unseen0 - self.unseen_offset)
        zs = float(self.route.get("offset", 0.0))
        facts, keep = [], []
        for pi, ((h, t), row) in enumerate(zip(pairs, logits)):
            m = row[1:] - (row[0] + zs) - bar
            for k in np.argsort(-m, kind="stable")[:top]:
                if m[k] > 0:
                    facts.append({"head": h, "relation": relations[k]["name"], "tail": t,
                                  "margin": round(float(m[k]), 3)})
                    keep.append((pi, int(k)))
        if facts:
            pol, mod, hold, tim = self.run(
                "route_attr", pair=pair[[p for p, _ in keep]], labels=labels[[k for _, k in keep]], ent=entv)
            for f, a, b, c, d in zip(facts, pol, mod, hold, tim):
                f["polarity"] = POLARITIES[int(a.argmax())]
                f["modality"] = MODALITIES[int(b.argmax())]
                f["holder"] = None if c.argmax() == 0 else int(c.argmax()) - 1
                f["time"] = None if d.argmax() == 0 else int(d.argmax()) - 1
        return facts

    def verify_open(self, w: dict, facts: list[dict], threshold: float | None = None) -> list[dict]:
        """Schema-free facts through the verifier, each as ``subject |
        predicate | object`` with its arguments found by their words; sets
        ``verifier`` (None: does not fit) and, from the verdict, negative
        polarity and ``hedged``; returns those at or above ``threshold``."""
        low = [x.lower() for x in w["tokens"]]
        idx, ents, enames = {}, [], []

        def ent(ms):
            key = tuple(sorted(ms))
            if key not in idx:
                spans_ = []
                for m_ in ms:
                    mt = m_.lower().split()
                    spans_ += [(a, a + len(mt)) for a in range(len(low) - len(mt) + 1) if low[a:a + len(mt)] == mt]
                if not spans_:
                    return None
                idx[key] = len(ents); ents.append(sorted(set(spans_))); enames.append(max(ms, key=len))
            return idx[key]
        cands, at = [], []
        for j, f in enumerate(facts):
            h = ent(f["subject"]["names"] or [f["subject"]["text"]])
            t = ent(f["object"]["names"] or [f["object"]["text"]])
            f["verifier"] = None
            if h is not None and t is not None and h != t:
                cands.append((h, t, f["predicate"]["text"])); at.append(j)
        if cands:
            rec = {"tokens": w["tokens"], "sentence_spans": [list(x) for x in w["sentence_spans"]],
                   "speakers": w.get("sentence_speakers"), "participants": [], "entities": ents, "names": enames}
            for j, v in zip(at, self.verifier.score(rec, cands)):
                if v is not None:
                    hedged = sum(v[3:])
                    facts[j]["verifier"] = round(1 - v[1], 4)
                    if v[2] > v[0] and v[2] >= hedged:
                        facts[j]["polarity"] = "negative"
                    facts[j]["hedged"] = bool(hedged > v[0] and hedged > v[2])
        if threshold is None:
            return facts
        return [f for f in facts if f["verifier"] is not None and f["verifier"] >= threshold]

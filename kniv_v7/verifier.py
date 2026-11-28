"""The fact verifier (v8): reads each candidate fact in context and gives
the probability that the text states it, with a verdict (supported, not
supported, negated, or one of five hedge kinds).

One ONNX pass per chunk and candidate list. The chunk is the shortest run
of sentences holding a mention of both arguments, every mention marked as
the relation pass marks them (a whole conversation window when there are
speakers, or when the chunk is longer than ``cap`` subwords); then up to
``budget`` subwords of candidates ``head | relation | tail``, each closed by
the separator, then a legend of the relations present (``name:
description``). A list of one candidate is read as ``head | relation | tail
| description``. Lists are in a fixed order (head's first mention, tail's,
relation), so verdicts do not depend on the caller's order.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

VERDICTS = ["supported", "not_supported", "negated", "hypothetical", "planned", "desired", "questioned",
            "reported"]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class Verifier:
    """``onnx/verifier[-int8].onnx`` and ``onnx/verifier_meta.json`` of a
    release directory, run with the model's tokenizer."""

    def __init__(self, kniv):
        self.meta = json.loads((kniv.path / "onnx" / "verifier_meta.json").read_text())
        self.kn = kniv
        self.tok = kniv.tok
        self.budget, self.cap, self.max_pass = self.meta["budget"], self.meta["cap"], self.meta["max_pass"]
        self.trained = set(self.meta.get("trained", []))
        self.legend = self.meta.get("descriptions", {})
        self.extra: dict = {}      # the caller's descriptions, for relations the legend has none for (scope beyond "trained")

    def _plain(self, text: str) -> list[int]:
        return self.tok.t.encode(text, add_special_tokens=False).ids

    def _desc(self, rel: str) -> str:
        return self.legend.get(rel) or self.extra.get(rel, "")

    # ── inputs ──────────────────────────────────────────────────────
    def _markers(self, rec: dict, swap=None):
        from .runtime import marker_input, speaker_turns
        sp = [tuple(x) for x in rec["sentence_spans"]]
        parts = rec.get("participants") or []
        ents = [[tuple(m) for m in ms] for ms in rec["entities"]]
        n_part = len(parts)
        turns = speaker_turns(sp, rec.get("speakers"), parts) if parts else []
        ids, men = marker_input(rec["tokens"], sp, ents[n_part:], self.tok, turns=turns, participants=parts)
        return ids, [np.asarray(m, dtype=np.int64) for m in men]

    @staticmethod
    def _chunk(rec, h, t):
        sp = rec["sentence_spans"]
        so = {}
        for k, (a, b) in enumerate(sp):
            for i in range(a, b):
                so[i] = k
        best, last = None, len(sp) - 1
        for a in rec["entities"][h]:
            for b in rec["entities"][t]:
                ks = [so.get(x, 0 if x < sp[0][0] else last) for x in (a[0], a[1] - 1, b[0], b[1] - 1)]
                s = (min(ks), max(ks))
                if best is None or s[1] - s[0] < best[1] - best[0]:
                    best = s
        return best

    @staticmethod
    def _chunk_rec(rec, P, a, b):
        sp = rec["sentence_spans"]
        s0, e0 = sp[a][0], sp[b][1]
        ents, names, ix = [], [], {}
        for k, ms in enumerate(rec["entities"]):
            if k < P:
                continue
            inside = [(m[0] - s0, m[1] - s0) for m in ms if m[0] >= s0 and m[1] <= e0]
            if inside:
                ix[k] = len(ents); ents.append(inside); names.append(rec["names"][k])
        return ({"tokens": rec["tokens"][s0:e0], "sentence_spans": [[x - s0, y - s0] for x, y in sp[a:b + 1]],
                 "speakers": None, "participants": [], "entities": ents, "names": names}, ix)

    def passes(self, rec: dict, cands: list[dict], cache: dict | None = None) -> list[dict]:
        """``cands``: ``{"h", "t", "rel", "key"}`` over ``rec``'s entities."""
        P = len(rec.get("participants") or [])
        groups = defaultdict(list)
        for c in cands:
            if P or rec.get("speakers"):
                groups[("window",)].append(c)
            else:
                groups[("chunk",) + self._chunk(rec, c["h"], c["t"])].append(c)
        cache = {} if cache is None else cache
        sep = self.tok.sep
        out = []
        for key, cs in groups.items():
            cr = None
            if key[0] == "chunk":
                if key not in cache:
                    cr, ix = self._chunk_rec(rec, P, key[1], key[2])
                    rm = self._markers(cr)
                    cache[key] = (cr, ix, rm) if len(rm[0]) <= self.cap else None
                if cache[key] is None:
                    key = ("window",)
            if key[0] == "chunk":
                cr, ix, rm = cache[key]
                cs = [dict(c, h=ix[c["h"]], t=ix[c["t"]]) for c in cs]
                names = cr["names"]
            else:
                if key not in cache:
                    cache[key] = (None, None, self._markers(rec), list(rec["names"]))
                _, _, rm, names = cache[key]
            base, men = rm
            cs = [c for c in cs if not any(len(men[k]) == 0 or men[k].max() < 0 for k in (c["h"], c["t"]))]
            if not cs:
                continue
            ent = cr["entities"] if key[0] == "chunk" else rec["entities"]
            cs.sort(key=lambda c: (min(ent[c["h"]])[0], min(ent[c["t"]])[0], c["rel"], c["h"], c["t"]))
            out += self._pack(cs, names, list(base), men, sep, rec, cache)
        return out

    def _pack(self, cs, names, base, men, sep, rec, cache):
        segs = [self._plain(f"{names[c['h']]} | {c['rel']} | {names[c['t']]}") for c in cs]
        packs, cur, n = [], [], 0
        for c, s in zip(cs, segs):
            if cur and n + len(s) + 1 > self.budget:
                packs.append(cur); cur, n = [], 0
            cur.append((c, s)); n += len(s) + 1
        if cur:
            packs.append(cur)
        out = []
        for pk in packs:
            if len(pk) == 1:
                c, _ = pk[0]
                seg = self._plain(f"{names[c['h']]} | {c['rel']} | {names[c['t']]} | {self._desc(c['rel'])}")[:96]
                ids = base + seg + [sep]
                slots = [(len(base), len(ids) - 1)]
            else:
                ids, slots = list(base), []
                for c, s in pk:
                    a = len(ids); ids += s + [sep]; slots.append((a, len(ids)))
                rels = sorted({c["rel"] for c, _ in pk})
                ids += self._plain(" ; ".join(f"{r}: {self._desc(r)}" for r in rels))[:192] + [sep]
            if len(ids) > self.max_pass:
                if len(pk) == 1:
                    continue
                half = len(pk) // 2
                for sub in (pk[:half], pk[half:]):
                    out += self._pack([c for c, _ in sub], names, base, men, sep, rec, cache)
                continue
            men_ent, men_pos = [], []
            for k, pos in enumerate(men):
                for q in (pos.tolist() if len(pos) else [-1]):
                    men_ent.append(k); men_pos.append(q)
            out.append({"ids": ids, "men_pos": men_pos, "men_ent": men_ent, "E": len(men),
                        "slots": [(c["h"], c["t"], a, b, c["key"]) for (c, _), (a, b) in zip(pk, slots)]})
        return out

    # ── scoring ─────────────────────────────────────────────────────
    def score(self, rec: dict, cands: list[tuple]) -> list[list[float] | None]:
        """Verdict probabilities (``VERDICTS``) per candidate ``(head, tail,
        relation)`` over ``rec``'s entities; None where it does not fit."""
        cs = [{"h": h, "t": t, "rel": r, "key": j} for j, (h, t, r) in enumerate(cands)]
        out: list = [None] * len(cands)
        for p in self.passes(dict(rec, id="w"), cs):
            sl = p["slots"]
            lg = self.kn.run(
                "verifier", ids=np.asarray([p["ids"]], dtype=np.int64),
                mask=np.ones((1, len(p["ids"])), dtype=np.int64),
                men_pos=np.asarray(p["men_pos"], dtype=np.int64), men_ent=np.asarray(p["men_ent"], dtype=np.int64),
                ent_ids=np.arange(p["E"], dtype=np.int64),
                pair_h=np.asarray([s[0] for s in sl], dtype=np.int64), pair_t=np.asarray([s[1] for s in sl], dtype=np.int64),
                seg_a=np.asarray([s[2] for s in sl], dtype=np.int64), seg_b=np.asarray([s[3] for s in sl], dtype=np.int64))[0]
            for s, pr in zip(sl, _softmax(lg.astype(np.float64))):
                out[s[4]] = pr.tolist()
        return out


def verdict_attributes(v: list[float]) -> tuple[str, str]:
    """Polarity and modality of a verified fact from its verdict ``v``
    (``VERDICTS`` order): negated -> negative and asserted; hedged -> the
    verifier's most probable hedge kind; supported -> positive, asserted."""
    from .runtime import MODALITIES
    hedged = sum(v[3:])
    k = int(np.argmax([v[0], v[2], hedged]))
    if k == 1:
        return "negative", "asserted"
    if k == 0:
        return "positive", "asserted"
    s = sum(v[3:]) or 1.0
    m = [0.0] + [x / s for x in v[3:]]
    return "positive", MODALITIES[int(np.argmax(m))]

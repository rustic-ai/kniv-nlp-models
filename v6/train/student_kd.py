"""Distillation from both v7 teachers into a student (docs/v7-students-plan.md,
step 4): the student windows as training items, each carrying the two
teachers' targets mixed per head; a collate step that lays the mixtures out
on the student's own words, frames, spans and entity pairs; and the losses.

Mixture per head: ``p = w * p_UltraBERT + (1 - w) * p_DeBERTa`` with the
weights measured in step 1 (``WEIGHTS``). A position one teacher did not read
(its encoder stopped earlier) takes the other's target alone.

Loss per head (``kd_<head>``, normalised like every head by its mean over
the first steps, weighted by ``--head-weight``):
- POS, morphology, lemma, NER, DocRED entity tags, DEP arcs, DEP labels (at
  the mixed head), SRL predicates and roles, sentiment: soft cross-entropy;
- dialogue acts: binary cross-entropy against the mixed sigmoids;
- coreference: soft cross-entropy over the teachers' antecedents that are
  among the student's candidates;
- spans and relations: binary cross-entropy on the decision
  (``sigmoid(margin)``), teacher margins mixed with ``FLOOR`` where absent.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..schemas import MODALITIES, POLARITIES
from .data import FEATURES, IGNORE, USED_CACHES, file_digest
from .student_targets import FLOOR

TEACHERS = ("ultrabert-380m-v7b8ev", "deberta-v3-large-v7b8ev")
WEIGHTS = {"pos": .5, "morph": .5, "lemma": .5, "arc": .5, "deprel": .5, "srl": .5, "rel": .5,
           "ner": .75, "ent": .75, "cls": .75, "sentiment": .75, "coref": .75, "span": .75,
           "attr": .75}
KD_HEADS = ("kd_pos", "kd_morph", "kd_lemma", "kd_ner", "kd_ent", "kd_arc", "kd_deprel",
            "kd_srl_pred", "kd_srl", "kd_cls", "kd_sentiment", "kd_coref", "kd_span", "kd_rel",
            "kd_rel_rank", "kd_span_rank", "kd_label")
# Ranking distillation reads rows where the teachers see a plausible answer:
# a row whose best teacher margin is below this says "none", not an order.
RANK_MIN = -1.0
# v8 (plan r4 stage 6, decision 16): the knowledge layer from the v8
# teachers' labels (``teacher_labels``), the linguistic heads from v7's targets
# (the v8 teachers' are v7's, identical). DeBERTa leads on mentions, negation
# and hedging, long windows and business relations; UltraBERT is the only
# source of the other relations on short texts.
V8_TEACHERS = ("ultrabert-380m-v8p3-d123", "deberta-v3-large-v8p3-d123")
V8_LABELS = "teacher-labels-v8"
V8_KEYS = ("ent", "coref", "span", "rel", "rel_ents", "attr")
V8_WEIGHTS = dict(WEIGHTS, ent=.25, span=.25, attr=.25)
V8_SETS = ("student", "s4", "news")
BUSINESS = frozenset(("supplier of", "customer of", "acquired", "holds stake in", "sued", "fined by",
                      "board member of", "priced at"))
REL_SHORT, REL_DEBERTA = 1.0, .25


def v8_rel_weight(set_name: str):
    """UltraBERT's weight for a relation (by name) in a window of ``set_name``."""
    if set_name == "s4":
        return lambda name: REL_DEBERTA
    return lambda name: REL_DEBERTA if name in BUSINESS else REL_SHORT


def apply_route(t: dict) -> dict:
    """The teacher as deployed: the margins of its routed relations are the route's."""
    routed = set(int(x) for x in t.get("routed") or [])
    if not routed or "rel" not in t:
        return t
    h, tl, r, m = t["rel"]
    keep = np.array([int(x) not in routed for x in r], dtype=bool)
    parts = [(h[keep], tl[keep], r[keep], m[keep])]
    if "rel_route" in t:
        rh, rt, rr, rm = t["rel_route"]
        ok = rm.astype(np.float32) > FLOOR
        parts.append((rh[ok], rt[ok], rr[ok], rm[ok]))
    t = dict(t)
    t["rel"] = tuple(np.concatenate([p[k] for p in parts]).astype(dt)
                     for k, dt in enumerate((np.int32, np.int32, np.int16, np.float16)))
    return t


def align(ents_from: list, ents_to: list) -> dict:
    """One teacher's end-to-end entity ids to the other's: the first entity of
    ``ents_to`` sharing a mention."""
    at: dict = {}
    for j, e in enumerate(ents_to):
        for m in e["spans"]:
            at.setdefault(tuple(m), j)
    out = {}
    for i, e in enumerate(ents_from):
        for m in e["spans"]:
            if tuple(m) in at:
                out[i] = at[tuple(m)]
                break
    return out


def remap_entities(t: dict, to: dict) -> dict:
    """A teacher's entity ids rewritten by ``to`` (speakers, ``-1-p``, keep
    theirs); facts on an unmatched entity are dropped."""
    f = lambda e: int(e) if e < 0 else to.get(int(e), -999)
    t = dict(t)
    if "rel" in t:
        h, tl, r, m = t["rel"]
        hh = np.array([f(x) for x in h], dtype=np.int32)
        tt = np.array([f(x) for x in tl], dtype=np.int32)
        ok = (hh != -999) & (tt != -999)
        t["rel"] = (hh[ok], tt[ok], r[ok], m[ok])
    if "rel_ents" in t:
        t["rel_ents"] = np.array([f(x) for x in t["rel_ents"] if f(x) != -999], dtype=np.int32)
    if t.get("attr"):
        a = dict(t["attr"])
        hh = np.array([f(x) for x in a["h"]], dtype=np.int32)
        tt = np.array([f(x) for x in a["t"]], dtype=np.int32)
        ok = (hh != -999) & (tt != -999)
        for k in ("r", "polarity", "modality", "holder", "time"):
            a[k] = a[k][ok]
        a["h"], a["t"] = hh[ok], tt[ok]
        a["pointer_ids"] = np.array([x if x == -99 else f(x) for x in a["pointer_ids"]], dtype=np.int32)
        t["attr"] = a
    return t


def v8_pair(v7: tuple | None, v8: tuple) -> tuple:
    """Both teachers' targets for one window: v7's linguistic keys (none for the
    stage 4 and news windows) under the v8 teachers' knowledge keys, as deployed."""
    out = []
    for a7, a8 in zip(v7 or (None, None), v8):
        t = dict(a7) if a7 is not None else {"W": a8["W"]}
        for k in V8_KEYS:
            t.pop(k, None)
            if k in a8:
                t[k] = a8[k]
        t["routed"], t["rel_route"] = a8.get("routed"), a8.get("rel_route")
        if "rel_route" not in a8:
            t.pop("rel_route")
        out.append(apply_route(t))
    return tuple(out)


SIZES = {"pos": "pos", "morph": "morph", "lemma": "lemma", "ner": "ner", "deprel": "dep"}


def load_targets(paths: list[Path]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in paths:
        out.update(pickle.loads(Path(p).read_bytes()))
    return out


def _mix_topk(a, b, Wa, Wb, Ws, w):
    """Two top-k tables ``(idx [W,k], prob [W,k])`` -> concatenated weighted
    entries in student word positions ``(idx [Ws,2k], prob [Ws,2k])``; a
    position past one teacher's ``W`` takes the other's alone."""
    k = a[0].shape[1]
    idx = np.zeros((Ws, 2 * k), dtype=np.int32)
    pr = np.zeros((Ws, 2 * k), dtype=np.float32)
    for i in range(Ws):
        wa = w if i < Wa else 0.0
        wb = (1 - w) if i < Wb else 0.0
        z = wa + wb
        if z == 0:
            continue
        if wa:
            idx[i, :k], pr[i, :k] = a[0][i], a[1][i].astype(np.float32) * wa / z
        if wb:
            idx[i, k:], pr[i, k:] = b[0][i], b[1][i].astype(np.float32) * wb / z
    return idx, pr


def window_features(w: dict, tA: dict, tB: dict, tok, spec, vocab, rel_id: dict, type_id: dict,
                    markers: bool = True, n_rel: int = 0, weights: dict | None = None,
                    rel_weight=None) -> dict | None:
    """A training item for one student window: no hard labels, the teachers'
    mixed targets under ``kd``. Without the linguistic keys (``pos`` ...: the v8
    labels of the stage 4 and news windows) only the knowledge targets are set.
    ``weights``: UltraBERT's weight per head (default ``WEIGHTS``);
    ``rel_weight``: its weight per relation name (default ``weights["rel"]``)."""
    from .data import blank_window
    W8 = weights or WEIGHTS
    rw = rel_weight or (lambda name: W8["rel"])
    ling = "pos" in tA and "pos" in tB
    tokens, sp = w["tokens"], [tuple(x) for x in w["sentence_spans"]]
    preds = sorted({int(p) for p, *_ in tA["srl"]} | {int(p) for p, *_ in tB["srl"]}) if ling else []
    f = blank_window(tokens, sp, tok, spec.max_subwords, vocab.size("cls"), predicates=preds)
    Ws, Wa, Wb = f["_W"], tA["W"], tB["W"]
    kd: dict = {"W": Ws}
    for h in (("pos", "morph", "lemma", "ner") if ling else ()) + ("ent",):
        kd[h] = _mix_topk(tA[h], tB[h], Wa, Wb, Ws, W8[h])
    if ling:
        _linguistic(kd, f, tA, tB, Ws, Wa, Wb, sp, W8)
    _knowledge(kd, f, w, tA, tB, Ws, Wa, Wb, sp, tokens, tok, vocab, rel_id, type_id, markers, n_rel, W8, rw)
    f["kd"] = kd
    return f


def _nm(x) -> str:
    return x if isinstance(x, str) else x["name"]


def _linguistic(kd, f, tA, tB, Ws, Wa, Wb, sp, WEIGHTS):
    kd["arc"] = _mix_topk(tA["arc"], tB["arc"], Wa, Wb, Ws, WEIGHTS["arc"])
    # DEP labels at the mixed arc's best head, from the teachers whose tree
    # head it is.
    ai, ap = kd["arc"]
    head = np.full(Ws, -1, dtype=np.int64)
    lab_i = np.zeros((Ws, 10), dtype=np.int32)
    lab_p = np.zeros((Ws, 10), dtype=np.float32)
    for i in range(Ws):
        acc = defaultdict(float)
        for j, p in zip(ai[i], ap[i]):
            if p > 0 and j <= Ws:
                acc[int(j)] += float(p)
        if not acc:
            continue
        hb = max(acc, key=acc.get)
        src = [(t, wt) for t, wt, Wt in ((tA, WEIGHTS["deprel"], Wa), (tB, 1 - WEIGHTS["deprel"], Wb))
               if i < Wt and int(t["tree_head"][i]) == hb]
        if not src:
            continue
        head[i] = hb
        z = sum(wt for _, wt in src)
        for n, (t, wt) in enumerate(src):
            lab_i[i, 5 * n:5 * n + 5] = t["deprel"][0][i]
            lab_p[i, 5 * n:5 * n + 5] = t["deprel"][1][i].astype(np.float32) * wt / z
    f["dep_head"] = np.where(head >= 0, head, IGNORE).astype(np.int16)   # the student's DEP labels are read here
    kd["deprel"] = (lab_i, lab_p, head >= 0)
    pa = np.zeros(Ws, np.float32); pb = np.zeros(Ws, np.float32)
    na, nb = min(Wa, Ws), min(Wb, Ws)
    pa[:na], pb[:nb] = tA["srl_pred"][:na], tB["srl_pred"][:nb]
    wts = np.where(np.arange(Ws) < Wa, WEIGHTS["srl"], 0) + np.where(np.arange(Ws) < Wb, 1 - WEIGHTS["srl"], 0)
    kd["srl_pred"] = ((np.where(np.arange(Ws) < Wa, WEIGHTS["srl"], 0) * pa
                       + np.where(np.arange(Ws) < Wb, 1 - WEIGHTS["srl"], 0) * pb) / np.maximum(wts, 1e-9),
                      wts > 0)
    frames = []
    ra = {int(p): (s, i, q) for p, s, i, q in tA["srl"]}
    rb = {int(p): (s, i, q) for p, s, i, q in tB["srl"]}
    for p, _, _ in f["frames"]:
        ent = [(r[p], wt) for r, wt in ((ra, WEIGHTS["srl"]), (rb, 1 - WEIGHTS["srl"])) if p in r]
        z = sum(wt for _, wt in ent)
        frames.append([(s, i, q.astype(np.float32) * wt / z) for (s, i, q), wt in ent])
    kd["srl"] = frames
    S = len(sp)
    kd["cls"] = (WEIGHTS["cls"] * tA["cls"].astype(np.float32) + (1 - WEIGHTS["cls"]) * tB["cls"].astype(np.float32))[:S]
    kd["sentiment"] = (WEIGHTS["sentiment"] * tA["sentiment"].astype(np.float32)
                       + (1 - WEIGHTS["sentiment"]) * tB["sentiment"].astype(np.float32))[:S]


def _knowledge(kd, f, w, tA, tB, Ws, Wa, Wb, sp, tokens, tok, vocab, rel_id, type_id, markers, n_rel,
               WEIGHTS, rw):
    from .data import marker_features, speaker_turns
    from .kdata import span_targets
    co_i = np.full((Ws, 16), -2, dtype=np.int32)
    co_p = np.zeros((Ws, 16), dtype=np.float32)
    for i in range(Ws):
        acc = defaultdict(float)
        for t, wt, Wt in ((tA, WEIGHTS["coref"], Wa), (tB, 1 - WEIGHTS["coref"], Wb)):
            if i < Wt:
                for c, p in zip(t["coref"][0][i], t["coref"][1][i]):
                    if c < Ws:
                        acc[int(c)] += wt * float(p)
        z = sum(acc.values())
        for n, (c, p) in enumerate(sorted(acc.items(), key=lambda x: -x[1])[:16]):
            co_i[i, n], co_p[i, n] = c, p / z
    kd["coref"] = (co_i, co_p)
    f.update(coref=None, rel=None, _n_rel=n_rel or vocab.size("relations"))   # columns index the whole bank
    # Typed spans: the window's types by bank id.
    if w.get("types") and "span" in tA and "span" in tB:
        cols = [type_id.get(_nm(n)) for n in w["types"]]
        f["ents"] = span_targets([], Ws, f["word_ok"], [c for c in cols if c is not None], True)
        f["ents"]["unlabelled_keep"] = 0.0          # no hard "not an entity" labels: the targets teach
        acc: dict = defaultdict(lambda: [FLOOR, FLOOR])
        for k_, t in enumerate((tA, tB)):
            s_, e_, j_, m_ = t["span"]
            for s, e, j, m in zip(s_, e_, j_, m_):
                if cols[j] is not None and e <= Ws:
                    acc[(int(s), int(e), cols[j])][k_] = float(m)
        kd["span"] = {key: WEIGHTS["span"] * a + (1 - WEIGHTS["span"]) * b for key, (a, b) in acc.items()}
    # Relations: the entities both teachers kept, in the runtime's order.
    if w.get("entities") and w.get("relations") and "rel" in tA and "rel" in tB:
        both = set(tA["rel_ents"].tolist()) & set(tB["rel_ents"].tolist())
        ok = f["word_ok"]
        speakers = w.get("speakers") or []
        parts = list(dict.fromkeys(s for s in speakers if s))
        turns = [(s, p) for s, p in speaker_turns(sp, speakers, parts) if s < Ws and ok[s]]
        ids, spans = [], []
        for p, _ in enumerate(parts):
            ms = [(s, s + 1) for s, q in turns if q == p]
            if ms and (-1 - p) in both:
                ids.append(-1 - p); spans.append(np.asarray(ms, dtype=np.int32))
        n_part = len(spans)
        for ei, e in enumerate(w["entities"]):
            ms = [(int(a), int(b)) for a, b in e["spans"] if b <= Ws and ok[a]]
            if ms and ei in both:
                ids.append(ei); spans.append(np.asarray(ms, dtype=np.int32))
        if len(spans) >= 2:
            cols = [rel_id.get(_nm(n)) for n in w["relations"]]
            schema = [c for c in cols if c is not None]
            f["rel"] = {"spans": spans, "types": np.zeros(len(spans), dtype=np.int32), "triples": [],
                        "evidence": [], "schema": schema, "partial": True, "unlabelled_keep": 0.0,
                        "ids": ids}
            if markers:
                part_turns = [(s, p) for s, p in turns if p < n_part]
                f["rm"] = marker_features(tokens, sp, spans[n_part:], tok, turns=part_turns,
                                          participants=parts[:n_part])
            pos = {e: k for k, e in enumerate(ids)}
            acc = defaultdict(lambda: [FLOOR, FLOOR])
            for k_, t in enumerate((tA, tB)):
                for h, tl, r, m in zip(*t["rel"]):
                    if int(h) in pos and int(tl) in pos and cols[r] is not None:
                        acc[(pos[int(h)], pos[int(tl)], cols[r])][k_] = float(m)
            wr = {c: rw(_nm(n)) for n, c in zip(w["relations"], cols) if c is not None}
            kd["rel"] = {key: wr[key[2]] * a + (1 - wr[key[2]]) * b for key, (a, b) in acc.items()}
            kd["rel_n"] = len(spans)
            f["rel"]["attrs"] = _attr_targets(tA, tB, pos, cols, kd["rel"], WEIGHTS["attr"])



def _attr_targets(tA: dict, tB: dict, pos: dict, cols: list, rel: dict, wa: float | None = None) -> list[dict]:
    """Fact attributes from both teachers, as the hard labels the attribute
    head trains on (the distributions mixed at ``WEIGHTS["attr"]``, argmax, under its class
    weights): for every fact the mixture accepts (margin > 0) that a teacher
    described, on the student's entity positions. A holder or time the
    student does not see (an entity it dropped) leaves the fact out."""
    acc: dict = {}
    wa = WEIGHTS["attr"] if wa is None else wa
    for t, w in ((tA, wa), (tB, 1 - wa)):
        a = t.get("attr")
        if not a:
            continue
        ptr = a["pointer_ids"]
        for i in range(len(a["r"])):
            h, tl, r = int(a["h"][i]), int(a["t"][i]), int(a["r"][i])
            if h not in pos or tl not in pos or cols[r] is None:
                continue
            key = (pos[h], pos[tl], cols[r])
            if rel.get(key, FLOOR) <= 0:
                continue
            d = acc.setdefault(key, {k: np.zeros(a[k].shape[1], np.float32)
                                     for k in ("polarity", "modality")} | {"holder": {}, "time": {}})
            for k in ("polarity", "modality"):
                d[k] += w * a[k][i].astype(np.float32)
            for k in ("holder", "time"):            # pointer columns -> entity ids (-99: none)
                for c, p in enumerate(a[k][i].astype(np.float32)):
                    d[k][int(ptr[c])] = d[k].get(int(ptr[c]), 0.0) + w * float(p)
    out = []
    for (h, tl, r), d in acc.items():
        x = {"h": h, "t": tl, "r": r, "polarity": POLARITIES[int(d["polarity"].argmax())],
             "modality": MODALITIES[int(d["modality"].argmax())]}
        for k in ("holder", "time"):
            e = max(d[k], key=d[k].get)
            if e != -99 and e not in pos:
                break
            x[k] = None if e == -99 else pos[e]
        else:
            out.append(x)
    return out


def has_negation(f: dict) -> bool:
    return any(a["polarity"] == "negative" for a in ((f.get("rel") or {}).get("attrs") or []))


def build(windows_path: Path, target_paths: dict[str, list[Path]], tok, spec, vocab, bank,
          markers: bool = True, limit: int | None = None) -> list[dict]:
    """Training items for every student window both teachers scored."""
    T = {r: load_targets(ps) for r, ps in target_paths.items()}
    A, B = (T[r] for r in TEACHERS)
    rel_id = {r["name"]: r["id"] for r in bank["relations"]}
    type_id = {t["name"]: t["id"] for t in bank["entity_types"]}
    out = []
    for line in windows_path.read_text().splitlines():
        w = json.loads(line)
        if w["id"] in A and w["id"] in B:
            f = window_features(w, A[w["id"]], B[w["id"]], tok, spec, vocab, rel_id, type_id, markers,
                                n_rel=len(bank["relations"]))
            if f is not None:
                out.append(f)
        if limit and len(out) >= limit:
            break
    return out


def build_v8(windows_path: Path, v7_paths: dict[str, list[Path]], v8_paths: dict[str, dict[str, list[Path]]],
             tok, spec, vocab, bank, markers: bool = True, limit: int | None = None) -> list[dict]:
    """v8 training items: the student windows both teachers labelled (v7's
    linguistic targets beside the v8 knowledge layer), then the stage 4 and
    news windows (knowledge only, the DeBERTa teacher's entities: it leads on
    mentions; UltraBERT's facts on the entities matched by a mention)."""
    from .teacher_labels import windows as tl_windows
    rel_id = {r["name"]: r["id"] for r in bank["relations"]}
    type_id = {t["name"]: t["id"] for t in bank["entity_types"]}
    out, counts = [], {}
    for set_name in V8_SETS:
        if not all(v8_paths.get(t, {}).get(set_name) for t in V8_TEACHERS):
            continue
        A8, B8 = (load_targets(v8_paths[t][set_name]) for t in V8_TEACHERS)
        rw = v8_rel_weight(set_name)
        n0 = len(out)
        if set_name == "student":
            A7, B7 = (load_targets(v7_paths[t]) for t in TEACHERS)
            src = (json.loads(x) for x in windows_path.read_text().splitlines())
        else:
            src = iter(tl_windows(set_name))
        for w in src:
            i = w["id"]
            if i not in A8 or i not in B8 or i.startswith("_"):
                continue
            if set_name == "student":
                if i not in A7 or i not in B7:
                    continue
                tA, tB = v8_pair((A7[i], B7[i]), (A8[i], B8[i]))
            else:
                ents = B8[i].get("entities") or []
                w = dict(w, entities=ents)
                a8 = remap_entities(A8[i], align(A8[i].get("entities") or [], ents))
                tA, tB = v8_pair(None, (a8, B8[i]))
            f = window_features(w, tA, tB, tok, spec, vocab, rel_id, type_id, markers,
                                n_rel=len(bank["relations"]), weights=V8_WEIGHTS, rel_weight=rw)
            if f is not None:
                f["v8_set"] = set_name
                out.append(f)
            if limit and len(out) - n0 >= limit:
                break
        counts[set_name] = len(out) - n0
    print("v8 student items: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()), flush=True)
    return out


def _sha256(path: Path) -> str:
    """Content hash of a target shard, remembered beside it -- the same value
    the hub reports for the uploaded file, so a cache keyed on it is found
    whether the targets were read locally or never downloaded."""
    st = path.stat()
    side = path.with_name(path.name + ".sha256")
    if side.exists():
        rec = json.loads(side.read_text())
        if rec.get("size") == st.st_size and rec.get("mtime_ns") == st.st_mtime_ns:
            return rec["sha256"]
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    side.write_text(json.dumps({"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                "sha256": h.hexdigest()}))
    return h.hexdigest()


def student_features(st_dir: Path, tok, spec, vocab, bank, markers: bool = True,
                     limit: int | None = None, windows: Path | None = None,
                     name: str = "student-targets") -> list[dict]:
    """``build``, cached in the corpus feature directory (and listed in
    ``USED_CACHES``, so ``--hub-data`` ships it). Targets come from
    ``st_dir/<teacher>/shard-*.pkl`` when present, else from the runs repo;
    the key uses the hub's checksums then, so a VM that has the cache never
    downloads the targets."""
    from .student_targets import WINDOWS
    windows = Path(windows or WINDOWS)
    local = {t: sorted((st_dir / t).glob("shard-*.pkl")) for t in TEACHERS}
    if all(local.values()):
        digests = {t: [(p.name, _sha256(p)) for p in ps] for t, ps in local.items()}
    else:
        from huggingface_hub import HfApi
        from .gold_eval import HF_REPO
        digests = {}
        for t in TEACHERS:
            files = [f for f in HfApi().list_repo_tree(HF_REPO, path_in_repo=f"{t}/{name}")
                     if f.path.endswith(".pkl")]
            digests[t] = sorted((Path(f.path).name, f.lfs.sha256) for f in files)
    h = hashlib.sha256(json.dumps([spec.hf_id, spec.max_subwords, markers, limit,
                                   vocab.to_json()["labels"], digests, WEIGHTS, FLOOR, "student-v2"]
                                  ).encode())
    h.update(json.dumps([[r["id"], r["name"]] for r in bank["relations"]]
                        + [[t["id"], t["name"]] for t in bank["entity_types"]]).encode())
    h.update(file_digest(windows).encode())
    path = FEATURES / f"{spec.name}-student-{h.hexdigest()[:16]}.pkl"
    USED_CACHES.append(path)
    if path.exists():
        with path.open("rb") as fh:
            return pickle.load(fh)
    if not all(local.values()):
        from huggingface_hub import snapshot_download
        from .gold_eval import HF_REPO
        hub = st_dir.parent / "hub"
        snapshot_download(HF_REPO, allow_patterns=[f"{t}/{name}/*" for t in TEACHERS],
                          local_dir=str(hub))
        local = {t: sorted((hub / t / name).glob("shard-*.pkl")) for t in TEACHERS}
    out = build(windows, local, tok, spec, vocab, bank, markers=markers, limit=limit)
    FEATURES.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    return out


def student_features_v8(st_dir: Path, tok, spec, vocab, bank, markers: bool = True,
                        limit: int | None = None, windows: Path | None = None,
                        name: str = "student-targets", v8_name: str = V8_LABELS,
                        sets: tuple = V8_SETS, fix: str | None = None, fix_sets: tuple = ("s4", "news"),
                        fix_runs: dict | None = None) -> list[dict]:
    """``build_v8``, cached like ``student_features``: v7's targets from
    ``st_dir/<teacher>/shard-*.pkl`` or the runs repo, the v8 labels from
    ``st_dir/<v8 teacher>/<set>-shard-*.pkl`` or ``<v8 teacher>/<v8_name>/`` there.
    ``fix``: the ``fix_sets`` from ``<run>/<fix>/`` instead, ``run`` the teacher's
    entry in ``fix_runs`` (a teacher released under another run name) or the teacher."""
    from .student_targets import WINDOWS
    windows = Path(windows or WINDOWS)
    fix_runs = fix_runs or {}
    # where each labelled set comes from: (runs-repo directory, label set name)
    src = {t: {st: ((fix_runs.get(t, t), fix) if fix and st in fix_sets else (t, v8_name)) for st in sets}
           for t in V8_TEACHERS}
    v7dirs = {t: (t, name) for t in TEACHERS}
    dirs = sorted(set(v7dirs.values()) | {d for t in src for d in src[t].values()})
    local_ok = all(sorted((st_dir / t).glob("shard-*.pkl")) for t in TEACHERS) and not fix and all(
        sorted((st_dir / t).glob("*-shard-*.pkl")) for t in V8_TEACHERS)
    if local_ok:
        local7 = {t: sorted(p for p in (st_dir / t).glob("shard-*.pkl") if not p.name.endswith(".progress.pkl"))
                  for t in TEACHERS}
        local8 = {t: {st: sorted((st_dir / t).glob(f"{st}-shard-*.pkl")) for st in sets} for t in V8_TEACHERS}
        digests = {t: [(p.name, _sha256(p)) for p in ps] for t, ps in local7.items()}
        digests |= {f"{t}:{st}": [(p.name, _sha256(p)) for p in ps] for t, d in local8.items() for st, ps in d.items()}
    else:
        from huggingface_hub import HfApi
        from .gold_eval import HF_REPO
        listing = {d: sorted((Path(f.path).name, f.lfs.sha256) for f in HfApi().list_repo_tree(
            HF_REPO, path_in_repo=f"{d[0]}/{d[1]}") if f.path.endswith(".pkl")) for d in dirs}
        digests = {t: listing[v7dirs[t]] for t in TEACHERS}
        digests |= {f"{t}:{st}": [x for x in listing[d] if x[0].startswith(f"{st}-shard-")]
                    for t in V8_TEACHERS for st, d in src[t].items()}
    h = hashlib.sha256(json.dumps([spec.hf_id, spec.max_subwords, markers, limit, list(sets),
                                   vocab.to_json()["labels"], digests, WEIGHTS, V8_WEIGHTS, sorted(BUSINESS),
                                   REL_SHORT, REL_DEBERTA, FLOOR, "student-v8-1"]).encode())
    h.update(json.dumps([[r["id"], r["name"]] for r in bank["relations"]]
                        + [[t["id"], t["name"]] for t in bank["entity_types"]]).encode())
    h.update(file_digest(windows).encode())
    path = FEATURES / f"{spec.name}-student8-{h.hexdigest()[:16]}.pkl"
    USED_CACHES.append(path)
    if path.exists():
        with path.open("rb") as fh:
            return pickle.load(fh)
    if local_ok:
        v7, v8 = local7, local8
    else:
        from huggingface_hub import snapshot_download
        from .gold_eval import HF_REPO
        hub = st_dir.parent / "hub"
        snapshot_download(HF_REPO, allow_patterns=[f"{d[0]}/{d[1]}/*" for d in dirs], local_dir=str(hub))
        v7 = {t: sorted((hub / t / name).glob("shard-*.pkl")) for t in TEACHERS}
        v8 = {t: {st: sorted((hub / d[0] / d[1]).glob(f"{st}-shard-*.pkl")) for st, d in src[t].items()}
              for t in V8_TEACHERS}
    for t in V8_TEACHERS:
        for st in sets:
            assert v8[t][st], f"no {st} labels for {t} in {src[t][st]}"
    out = build_v8(windows, v7, v8, tok, spec, vocab, bank, markers=markers, limit=limit)
    FEATURES.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    return out


# ── collate: targets on the batch's own layout ──────────────────────
def kd_collate(items: list[dict], b: dict, vocab) -> dict:
    """Dense target tensors for a collated (and label-collated) batch."""
    if not any("kd" in x for x in items):
        return b
    B = len(items)
    W = b["first_subword"].size(1)
    S = b["sent_whole"].size(1)
    out = {}
    for h in ("pos", "morph", "lemma", "ner", "ent"):
        C = len(vocab.labels[SIZES.get(h, "ner")]) if h != "ent" else 13
        t = torch.zeros(B, W, C)
        for j, x in enumerate(items):
            if h not in x.get("kd", {}):
                continue
            idx, pr = x["kd"][h]
            n = idx.shape[0]
            t[j, :n].scatter_add_(1, torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(pr))
        out[f"kd_{h}"] = t
    t = torch.zeros(B, W, W + 1)
    for j, x in enumerate(items):
        if "arc" in x.get("kd", {}):
            idx, pr = x["kd"]["arc"]
            n = idx.shape[0]
            keep = idx <= W
            t[j, :n].scatter_add_(1, torch.from_numpy(np.where(keep, idx, 0).astype(np.int64)),
                                  torch.from_numpy(np.where(keep, pr, 0)))
    out["kd_arc"] = t
    C = len(vocab.labels["dep"])
    t, m = torch.zeros(B, W, C), torch.zeros(B, W, dtype=torch.bool)
    for j, x in enumerate(items):
        if "deprel" in x.get("kd", {}):
            li, lp, ok = x["kd"]["deprel"]
            n = li.shape[0]
            t[j, :n].scatter_add_(1, torch.from_numpy(li.astype(np.int64)), torch.from_numpy(lp))
            m[j, :n] = torch.from_numpy(ok)
    out["kd_deprel"], out["kd_deprel_mask"] = t, m
    t, m = torch.zeros(B, W), torch.zeros(B, W, dtype=torch.bool)
    for j, x in enumerate(items):
        if "srl_pred" in x.get("kd", {}):
            p, ok = x["kd"]["srl_pred"]
            t[j, :len(p)], m[j, :len(p)] = torch.from_numpy(p), torch.from_numpy(ok)
    out["kd_srl_pred"], out["kd_srl_pred_mask"] = t, m
    C = len(vocab.labels["srl"])
    rows = []
    for x in items:
        for fr in (x["kd"]["srl"] if "srl" in x.get("kd", {}) else [None] * len(x["frames"])):
            r = torch.zeros(W, C)
            for s, idx, pr in fr or []:
                n = idx.shape[0]
                r[s:s + n].scatter_add_(1, torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(pr))
            rows.append(r)
    out["kd_srl"] = torch.stack(rows) if rows else torch.zeros(0, W, C)
    C = len(vocab.labels["cls"])
    t, m = torch.zeros(B, S, C), torch.zeros(B, S, dtype=torch.bool)
    t2 = torch.zeros(B, S, len(vocab.labels["sentiment"]))
    for j, x in enumerate(items):
        if "cls" in x.get("kd", {}):
            c = x["kd"]["cls"]
            t[j, :len(c)] = torch.from_numpy(c)
            t2[j, :len(c)] = torch.from_numpy(x["kd"]["sentiment"])
            m[j, :len(c)] = torch.from_numpy(x["sent_whole"][:len(c)])
    out["kd_cls"], out["kd_sentiment"], out["kd_sent_mask"] = t, t2, m
    ci, cp = torch.full((B, W, 16), -2, dtype=torch.long), torch.zeros(B, W, 16)
    for j, x in enumerate(items):
        if "kd" in x:
            i_, p_ = x["kd"]["coref"]
            ci[j, :len(i_)], cp[j, :len(p_)] = torch.from_numpy(i_.astype(np.int64)), torch.from_numpy(p_)
    out["kd_coref_cand"], out["kd_coref_p"] = ci, cp
    if "span_batch" in b and "type_label_cols" in b:
        col = {int(c): k for k, c in enumerate(b["type_label_cols"].tolist())}
        t = torch.full((len(b["span_batch"]), len(col)), float("nan"))
        where = {(int(bb), int(s), int(e)): n for n, (bb, s, e) in
                 enumerate(zip(b["span_batch"].tolist(), b["span_start"].tolist(), b["span_end"].tolist()))}
        for j, x in enumerate(items):
            sp = x.get("kd", {}).get("span")
            if not sp:
                continue
            types = [c for c in col]
            for (s, e, c), mg in sp.items():
                n = where.get((j, s, e))
                if n is not None and c in col:
                    t[n, col[c]] = mg
            # every candidate of this window, for its own types, not above the floor: the floor
            rows_j = [n for (bb, _, _), n in where.items() if bb == j]
            own = [col[c] for c in set(c for (_, _, c) in sp) if c in col]
            if rows_j and own:
                sub = t[rows_j][:, own]
                t[torch.tensor(rows_j).unsqueeze(1), torch.tensor(own)] = torch.where(
                    torch.isnan(sub), torch.full_like(sub, FLOOR), sub)
            del types
        out["kd_span"] = t
    if "pair_batch" in b and "rel_label_cols" in b and len(b["pair_batch"]):
        col = {int(c): k for k, c in enumerate(b["rel_label_cols"].tolist())}
        t = torch.full((len(b["pair_batch"]), len(col)), float("nan"))
        base, pair_base = 0, 0
        pair_of = defaultdict(dict)
        for n, (bb, h, tl) in enumerate(zip(b["pair_batch"].tolist(), b["pair_h"].tolist(),
                                            b["pair_t"].tolist())):
            pair_of[bb][(h, tl)] = n
        ent_base = 0
        for j, x in enumerate(items):
            r = x.get("rel")
            if r is None:
                continue
            kdr = x.get("kd", {}).get("rel")
            if kdr is not None:
                own = [col[c] for c in r["schema"] if c in col]
                rows = [pair_of[j][(ent_base + h, ent_base + tl)] for h in range(len(r["spans"]))
                        for tl in range(len(r["spans"])) if h != tl]
                if rows and own:
                    t[torch.tensor(rows).unsqueeze(1), torch.tensor(own)] = FLOOR
                for (h, tl, c), mg in kdr.items():
                    if c in col:
                        t[pair_of[j][(ent_base + h, ent_base + tl)], col[c]] = mg
            ent_base += len(r["spans"])
        out["kd_rel"] = t
    b.update(out)
    return b


# ── losses ──────────────────────────────────────────────────────────
def _soft_ce(logits, target, mask):
    """Mean over masked positions of ``-sum target * log_softmax(logits)``."""
    z = target.sum(-1)
    m = mask & (z > 0)
    if not bool(m.any()):
        return logits.sum() * 0.0, 0
    lp = F.log_softmax(logits.float(), -1)
    tgt = target / z.clamp(min=1e-9).unsqueeze(-1)
    return -(tgt * lp).sum(-1)[m].mean(), int(m.sum())


def _decision(margins, teacher):
    ok = torch.isfinite(teacher)
    if not bool(ok.any()):
        return margins.sum() * 0.0, 0
    return F.binary_cross_entropy_with_logits(margins[ok].float(), torch.sigmoid(teacher[ok].float())), int(ok.sum())


def _ranking(margins, teacher, T: float = 1.0):
    """Listwise distillation: per row (an entity pair, or a span) whose best
    teacher margin is above ``RANK_MIN``, the student's distribution over the
    row's schema columns pulled toward the teachers' (KL). Zero-shot is a
    ranking among the listed labels; the decision loss teaches only each
    label's yes/no."""
    ok = torch.isfinite(teacher)
    rows = ok.any(1) & (torch.where(ok, teacher, torch.full_like(teacher, -1e4)).amax(1) > RANK_MIN)
    if not bool(rows.any()):
        return margins.sum() * 0.0, 0
    t = teacher[rows].float()
    m = ok[rows]
    s = margins[rows].float()
    p = torch.softmax(torch.where(m, t / T, torch.full_like(t, -1e4)), -1)
    lp = torch.log_softmax(torch.where(m, s / T, torch.full_like(s, -1e4)), -1)
    return -(p * lp).sum(-1).mean() + (p * torch.log(p.clamp(min=1e-12))).sum(-1).mean(), int(rows.sum())


class LabelDistiller:
    """Label-vector distillation: the student's label pass over a sample of
    the bank's relation and type texts must reproduce the teachers' cosine
    similarity structure among them (relational distillation: no projection
    between the vector spaces, and both teachers mix by ``WEIGHTS["rel"]``)."""

    def __init__(self, tok, n: int = 128, seed: int = 0):
        from .student_targets import LABEL_TEXTS
        d = pickle.loads(Path(LABEL_TEXTS).read_bytes())
        self.texts = d["texts"]
        self.ta, self.tb = (torch.from_numpy(d[t].astype(np.float32)) for t in TEACHERS)
        self.tok, self.n = tok, n
        self.rng = np.random.default_rng(seed)
        self._ids = {}

    def loss(self, model, device):
        idx = self.rng.choice(len(self.texts), size=min(self.n, len(self.texts)), replace=False)
        enc = self.tok([self.texts[i] for i in idx], padding=True, truncation=True, max_length=48,
                       return_tensors="pt")
        e = model.label_embeddings(enc["input_ids"].to(device), enc["attention_mask"].to(device)).float()
        e = F.normalize(e, dim=-1)
        w = WEIGHTS["rel"]
        sa, sb = self.ta[idx].to(device), self.tb[idx].to(device)
        target = w * (sa @ sa.T) + (1 - w) * (sb @ sb.T)
        iu = torch.triu_indices(len(idx), len(idx), 1, device=device)
        sim = e @ e.T
        return F.mse_loss(sim[iu[0], iu[1]], target[iu[0], iu[1]]), len(idx)


def student_losses(o: dict, b: dict, rank: bool = False) -> dict:
    out = {}
    # A knowledge-only scope (--train-scope relation) runs no linguistic heads:
    # their terms are zero then.
    zero = (next(v for v in o.values() if torch.is_tensor(v)).sum() * 0.0, 0)
    if "kd_pos" not in b:
        return {h: zero for h in KD_HEADS}
    wm = b["word_mask"]
    if "pos" not in o:
        for h in ("kd_pos", "kd_morph", "kd_lemma", "kd_ner", "kd_ent", "kd_arc", "kd_deprel",
                  "kd_srl_pred", "kd_srl", "kd_cls", "kd_sentiment"):
            out[h] = zero
    for h in (("pos", "morph", "lemma", "ner") if "pos" in o else ()):
        out[f"kd_{h}"] = _soft_ce(o[h], b[f"kd_{h}"], wm)
    if "pos" in o:
        out["kd_ent"] = (_soft_ce(o["ent"], b["kd_ent"], wm) if "ent" in o and o["ent"] is not None
                         else zero)
        out["kd_arc"] = _soft_ce(o["arc"], b["kd_arc"], wm)
        out["kd_deprel"] = _soft_ce(o["rel"], b["kd_deprel"], wm & b["kd_deprel_mask"])
        sp = torch.stack([1 - b["kd_srl_pred"], b["kd_srl_pred"]], -1)
        out["kd_srl_pred"] = _soft_ce(o["srl_pred"], sp, wm & b["kd_srl_pred_mask"])
        if len(o["srl_role"]) and len(b["kd_srl"]) == len(o["srl_role"]):
            out["kd_srl"] = _soft_ce(o["srl_role"], b["kd_srl"], b["kd_srl"].sum(-1) > 0)
        else:
            out["kd_srl"] = zero
        m = b["kd_sent_mask"]
        if bool(m.any()):
            out["kd_cls"] = (F.binary_cross_entropy_with_logits(o["cls"][m].float(), b["kd_cls"][m]), int(m.sum()))
        else:
            out["kd_cls"] = zero
        out["kd_sentiment"] = _soft_ce(o["sentiment"], b["kd_sentiment"], m)
    if "coref_scores" in o:
        lp = F.log_softmax(o["coref_scores"].float(), -1)                     # [B,W,k+1]
        cand = torch.cat([torch.full_like(o["coref_cand"][..., :1], -1), o["coref_cand"]], -1)
        hit = (b["kd_coref_cand"].unsqueeze(-1) == cand.unsqueeze(-2))        # [B,W,16,k+1]
        hit = hit & (b["kd_coref_cand"] >= -1).unsqueeze(-1)
        lp_t = (lp.unsqueeze(-2) * hit).sum(-1)                               # log-prob of each target
        got = hit.any(-1)
        p = b["kd_coref_p"] * got
        z = p.sum(-1)
        msk = wm & (z > 0)
        out["kd_coref"] = ((-(p * lp_t).sum(-1) / z.clamp(min=1e-9))[msk].mean(), int(msk.sum())) \
            if bool(msk.any()) else zero
    else:
        out["kd_coref"] = zero
    if "span" in o and "kd_span" in b and len(o["span"]):
        out["kd_span"] = _decision(o["span"][:, 1:] - o["span"][:, :1], b["kd_span"])
    else:
        out["kd_span"] = zero
    if "relation" in o and "kd_rel" in b and len(o["relation"]):
        out["kd_rel"] = _decision(o["relation"][:, 1:] - o["relation"][:, :1], b["kd_rel"])
    else:
        out["kd_rel"] = zero
    out["kd_rel_rank"] = (_ranking(o["relation"][:, 1:] - o["relation"][:, :1], b["kd_rel"])
                          if rank and "relation" in o and "kd_rel" in b and len(o["relation"]) else zero)
    out["kd_span_rank"] = (_ranking(o["span"][:, 1:] - o["span"][:, :1], b["kd_span"])
                           if rank and "span" in o and "kd_span" in b and len(o["span"]) else zero)
    out["kd_label"] = zero          # filled by the loop (LabelDistiller), once per micro-batch
    return out

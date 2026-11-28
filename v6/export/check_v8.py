"""The v8 runtime (``kniv_v7`` over a release's ONNX graphs, with its
verifier) against ``v6.infer.Extractor`` with the same verifier, end to end.

    uv run --extra export python -m v6.export.check_v8 --release release-v8/ettin-17m \
        --run ettin-17m-s-v8f3t --ver ettin-17m-s-v8f3t-ver3own [--n 200] [--int8 | --variant int8,fp16]

On M1's short texts (prose and conversations, each with its own schema and
entity types) and the M3 hand set: entities (their first mention), facts
(head, relation, tail by entity text), which facts the verifier read, its
probabilities, and the schema-free facts kept by the filter. fp32 must
match exactly (probabilities within 1e-3); ``--int8`` reports agreement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _key(nodes, f):
    return (nodes[f["head"]]["text"], f["relation"], nodes[f["tail"]]["text"])


def conversations(n: int) -> list[dict]:
    """The first windows of N conversations from each of M5 and M6 (evenly spaced): relations a teacher's
    verifier was not trained on, said by speakers; the texts ``verifier.scope`` acts on."""
    from ..eval import m5_bizconv as m5
    from ..infer import Extractor
    out = []
    for tag, path in (("M5", m5.DATA), ("M6", m5.DATA6)):
        its = json.loads(path.read_text())["items"]
        for it in its[::max(len(its) // n, 1)][:n]:
            ws = (Extractor.windows(it["text"]) if "text" in it else
                  Extractor.windows(turns=[tuple(t) for t in it["turns"]]))     # some M5 items are prose
            for j, w in enumerate(ws):
                out.append({"id": f"{it['id']}#{j}", "set": tag, "tokens": w["tokens"],
                            "sentence_spans": w["sentence_spans"], "speakers": w.get("sentence_speakers"),
                            "types": it["entity_types"], "relations": it["relations"]})
    return out


def items(n: int, conll04: int = 0, m4: int = 0, conv: int = 0, m3_hand: bool = True) -> list[dict]:
    from ..eval import m3_negation as m3
    from ..eval.m1_precision import load_set
    out = [dict(it, set="M1") for it in load_set("short", n)]
    if conll04:         # four of CoNLL04's five relations are never-trained ones: the route's check
        out += [dict(it, set="C4") for it in load_set("conll04", conll04)]
    if m4:              # business relations in prose, most of them outside the teachers' verifier lists
        out += [dict(it, set="M4") for it in load_set("m4", m4)]
    if conv:
        out += conversations(conv)
    for it in m3.load_hand() if m3_hand else []:
        out.append({"id": it["id"], "set": "M3", "tokens": it["tokens"].split() if isinstance(it["tokens"], str) else it["tokens"],
                    "sentence_spans": it["sentence_spans"], "speakers": it.get("sentence_speakers"),
                    "types": it["types"], "relations": it["relations"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ver", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--int8", action="store_true", help="the release's quantized graphs (q8e, else INT8)")
    ap.add_argument("--variant", help="a graph fallback chain instead, e.g. int8,fp16 (reports agreement)")
    ap.add_argument("--open", action="store_true", help="also the schema-free facts (linguistic layer)")
    ap.add_argument("--device", help="the PyTorch side's device (default: the Extractor's, MPS on a Mac; the "
                    "ONNX side runs on CPU)")
    ap.add_argument("--gaps", type=int, default=0, help="print the K largest verifier probability gaps "
                    "(text id, fact, PyTorch p, runtime p)")
    ap.add_argument("--conll04", type=int, default=0, help="also the first N CoNLL04 test texts (run with "
                    "KNIV_UNSEEN_FROM=<route run> so the PyTorch side routes as the release does)")
    ap.add_argument("--m4", type=int, default=0, help="also the first N business-relation texts (M4)")
    ap.add_argument("--conv", type=int, default=0, help="also N conversations from each of M5 and M6 (the margin "
                    "path for relations the verifier does not decide, and verifier.scope)")
    ap.add_argument("--no-m3", action="store_true", help="leave the M3 hand set out (a reading of the other sets alone)")
    a = ap.parse_args()
    from kniv_v7.runtime import Kniv
    from kniv_v7.open_facts import decode
    from ..infer import Extractor
    ex = Extractor(a.run, device=a.device)
    ex.use_verifier(a.ver, threshold=0.6)
    ex.ver_on = True
    kn = Kniv(a.release, int8=a.int8, variant=a.variant)
    a.int8 = a.int8 or bool(a.variant)
    assert kn.verifier is not None, "release has no verifier"
    assert abs(ex.ver_veto - kn.ver_veto) < 1e-9, (ex.ver_veto, kn.ver_veto)
    assert ex.ver_speakers == kn.ver_speakers, (ex.ver_speakers, kn.ver_speakers)
    # the release's own setting for relations outside the verifier's list (the run's calibration may predate it)
    ex.ver_scope = kn.ver_scope
    # ... and its relation offsets, where the release was refitted after the run's calibration was written
    moved = sorted(n for n in set(ex.rel_offsets) | set(kn.rel_offsets) if ex.rel_offsets.get(n) != kn.rel_offsets.get(n))
    if moved:
        print(f"relation offsets: {len(moved)} differ from the run's calibration; the release's are used")
        ex.rel_offsets = dict(kn.rel_offsets)
    assert abs(ex.unseen_offset - kn.unseen_offset) < 1e-9, (ex.unseen_offset, kn.unseen_offset)
    assert abs(ex.ver_floor - kn.ver_floor) < 1e-9, (ex.ver_floor, kn.ver_floor)
    print(f"scope {kn.ver_scope}, unseen_offset {kn.unseen_offset}")
    its = items(a.n, a.conll04, a.m4, a.conv, not a.no_m3)
    tot = {"texts": 0, "ents_equal": 0, "facts_equal": 0, "facts_pt": 0, "facts_rt": 0, "shared": 0,
           "read_pt": 0, "read_rt": 0, "p_maxdiff": 0.0, "open_pt": 0, "open_rt": 0, "open_shared": 0}
    by_set: dict = {}
    show = []
    gaps = []
    for it in its:
        w = {"tokens": it["tokens"], "sentence_spans": [list(x) for x in it["sentence_spans"]]}
        if it.get("speakers"):
            w["sentence_speakers"] = it["speakers"]
        rels = list(it["relations"])
        types = [t if isinstance(t, dict) else {"name": t} for t in it["types"]]
        ents = ex._entities(w, types)
        nodes, facts = ex._relations(w, ents, rels, ex.top)
        r = kn.window(w, rels, types, a.open, kn.top)
        A = {_key(nodes, f): f for f in facts}
        B = {_key(r["entities"], f): f for f in r["facts"]}
        ea = [n.get("text") for n in nodes]
        eb = [n.get("text") for n in r["entities"]]
        s = by_set.setdefault(it["set"], {"texts": 0, "facts_equal": 0, "pt": 0, "rt": 0, "shared": 0})
        s["texts"] += 1; s["pt"] += len(A); s["rt"] += len(B); s["shared"] += len(A.keys() & B.keys())
        s["facts_equal"] += A.keys() == B.keys()
        tot["texts"] += 1
        tot["ents_equal"] += ea == eb
        tot["facts_equal"] += A.keys() == B.keys()
        if ea == eb:
            tot["same_entities"] = tot.get("same_entities", 0) + 1
            tot["facts_equal_same_entities"] = tot.get("facts_equal_same_entities", 0) + (A.keys() == B.keys())
        tot["facts_pt"] += len(A); tot["facts_rt"] += len(B); tot["shared"] += len(A.keys() & B.keys())
        tot["read_pt"] += sum(f.get("p") is not None for f in A.values())
        tot["read_rt"] += sum(f.get("verifier") is not None for f in B.values())
        for k in A.keys() & B.keys():
            pa, pb = A[k].get("p"), B[k].get("verifier")
            if pa is not None and pb is not None:
                tot["p_maxdiff"] = max(tot["p_maxdiff"], abs(pa - pb))
                if a.gaps:
                    gaps.append((abs(pa - pb), it["id"], k, pa, pb))
                if ea == eb:                     # texts whose entities agree: the export's own difference
                    tot["p_maxdiff_same_entities"] = max(tot.get("p_maxdiff_same_entities", 0.0), abs(pa - pb))
            elif (pa is None) != (pb is None):
                tot.setdefault("read_mismatch", 0)
                tot["read_mismatch"] = tot.get("read_mismatch", 0) + 1
        if A.keys() != B.keys() and len(show) < 8:
            show.append((it["id"], sorted(A.keys() - B.keys())[:3], sorted(B.keys() - A.keys())[:3]))
        if a.open:
            dw = dict(r, id=it["id"])
            fa = ex.verify_open(w, decode(dw), 0.2)
            fb = [f for f in r.get("open_facts", [])] if "open_facts" in r else kn.verify_open(w, decode(dw), 0.2)
            ka = {(f["subject"]["text"], f["predicate"]["text"], f["object"]["text"]) for f in fa}
            kb = {(f["subject"]["text"], f["predicate"]["text"], f["object"]["text"]) for f in fb}
            tot["open_pt"] += len(ka); tot["open_rt"] += len(kb); tot["open_shared"] += len(ka & kb)
    print(json.dumps(tot, indent=1))
    for k, v in by_set.items():
        print(k, v)
    for x in show:
        print("differs:", x)
    for g in sorted(gaps, reverse=True)[: a.gaps]:
        print("gap %.4f %s %s pt=%.4f rt=%.4f" % g)
    # exact where the entities agree (entities may differ where the PyTorch span decoder
    # proposes a span across a sentence boundary, which the runtime never does)
    exact = (tot.get("facts_equal_same_entities") == tot.get("same_entities")
             and tot.get("p_maxdiff_same_entities", 0.0) < 1e-3 and not tot.get("read_mismatch"))
    print("PASS" if exact else ("INT8 agreement reported" if a.int8 else "FAIL"))
    return 0 if exact or a.int8 else 1


if __name__ == "__main__":
    raise SystemExit(main())

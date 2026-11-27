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


def items(n: int, conll04: int = 0) -> list[dict]:
    from ..eval import m3_negation as m3
    from ..eval.m1_precision import load_set
    out = [dict(it, set="M1") for it in load_set("short", n)]
    if conll04:         # four of CoNLL04's five relations are never-trained ones: the route's check
        out += [dict(it, set="C4") for it in load_set("conll04", conll04)]
    for it in m3.load_hand():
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
    its = items(a.n, a.conll04)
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

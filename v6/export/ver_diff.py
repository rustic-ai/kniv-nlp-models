"""Where the runtime's verifier probabilities differ from PyTorch's (texts whose entities agree):
the largest differences, with each text's length in tokens and sentences.

    uv run --extra export python -m v6.export.ver_diff --release release-v8/ultrabert-380m \
        --run ultrabert-380m-v8p3-d123 --ver ultrabert-380m-v8p3-d123-ver3g [--n 500]
"""
from __future__ import annotations

import argparse

from .check_v8 import _key, items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ver", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    from kniv_v7.runtime import Kniv
    from ..infer import Extractor
    ex = Extractor(a.run)
    ex.use_verifier(a.ver, threshold=0.6)
    ex.ver_on = True
    kn = Kniv(a.release)
    rows, by_len = [], {}
    for it in items(a.n):
        w = {"tokens": it["tokens"], "sentence_spans": [list(x) for x in it["sentence_spans"]]}
        if it.get("speakers"):
            w["sentence_speakers"] = it["speakers"]
        types = [t if isinstance(t, dict) else {"name": t} for t in it["types"]]
        ents = ex._entities(w, types)
        nodes, facts = ex._relations(w, ents, list(it["relations"]), ex.top)
        r = kn.window(w, list(it["relations"]), types, False, kn.top)
        if [n.get("text") for n in nodes] != [n.get("text") for n in r["entities"]]:
            continue
        A = {_key(nodes, f): f for f in facts}
        B = {_key(r["entities"], f): f for f in r["facts"]}
        n = len(it["tokens"])
        b = "<=128" if n <= 128 else "<=256" if n <= 256 else "<=512" if n <= 512 else ">512"
        for k in A.keys() & B.keys():
            pa, pb = A[k].get("p"), B[k].get("verifier")
            if pa is None or pb is None:
                continue
            d = abs(pa - pb)
            rows.append((d, it["id"], n, len(it["sentence_spans"]), k, pa, pb))
            s = by_len.setdefault(b, [0, 0, 0.0])
            s[0] += 1; s[1] += d > 1e-3; s[2] = max(s[2], d)
    rows.sort(reverse=True)
    for d, i, n, ns, k, pa, pb in rows[:a.top]:
        print(f"{d:.4f}  {i}  tokens {n}  sentences {ns}  {k}  pt {pa:.4f} rt {pb:.4f}")
    print("by text length: facts, facts off by > 1e-3, max difference")
    for b in ("<=128", "<=256", "<=512", ">512"):
        if b in by_len:
            print(f"  {b}: {by_len[b][0]}, {by_len[b][1]}, {by_len[b][2]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stratified sample of fact candidates for the gold-filter pilot.

Reads the V3 verifier dataset (records with candidate facts and their judged
verdicts) and draws a sample stratified by candidate source, verdict and
whether the text is a conversation. Allocation is proportional to the square
root of the stratum size, so rare strata (negated, hedged, conversational)
are over-represented relative to their share; each item keeps its stratum
weight so pooled estimates can be reweighted.

Only the `train` split is sampled: the verifier's held-out records stay out.

    python -m v6.goldfilter.sample_pilot --n 50000 --out data/gold-pilot/sample.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

from v6.goldfilter.common import with_swap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="data/gold-pilot/sample.jsonl")
    a = ap.parse_args()

    d = json.loads(Path(a.src).read_text())
    verdicts = d["verdicts"]
    strata: dict[tuple, list] = collections.defaultdict(list)
    for ri, r in enumerate(d["records"]):
        if r["split"] != "train":
            continue
        conv = r["speakers"] is not None
        for ci, c in enumerate(r["cands"]):
            v = verdicts[c["y"]] if c["y"] >= 0 else "unjudged"
            strata[(c["src"], v, conv)].append((ri, ci))

    total = sum(len(v) for v in strata.values())
    root = {k: math.sqrt(len(v)) for k, v in strata.items()}
    z = sum(root.values())
    alloc = {k: min(len(strata[k]), max(1, round(a.n * root[k] / z))) for k in strata}
    # hand back what capped strata could not use, in proportion, to the rest
    for _ in range(5):
        short = a.n - sum(alloc.values())
        open_ = [k for k in strata if alloc[k] < len(strata[k])]
        if short <= 0 or not open_:
            break
        zo = sum(root[k] for k in open_)
        for k in open_:
            alloc[k] = min(len(strata[k]), alloc[k] + round(short * root[k] / zo))

    rng = random.Random(a.seed)
    recs = d["records"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w") as f:
        for k in sorted(strata, key=str):
            pick = rng.sample(strata[k], alloc[k])
            w = len(strata[k]) / alloc[k]
            for ri, ci in pick:
                r, c = recs[ri], recs[ri]["cands"][ci]
                r = with_swap(r, c)
                f.write(json.dumps({
                    "ri": ri, "rid": r["id"], "ci": ci, "stratum": list(k), "weight": w,
                    "head": r["names"][c["h"]], "tail": r["names"][c["t"]],
                    "rel": c["rel"], "swap": c.get("swap", False),
                    "verdict": k[1],
                }) + "\n")
                n += 1
    print(f"{n} sampled of {total} train candidates in {len(strata)} strata -> {out}")
    for k in sorted(strata, key=lambda k: -len(strata[k])):
        print(f"  {str(k):55s} {len(strata[k]):8d} -> {alloc[k]:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

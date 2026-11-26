"""Summarise one voter's outputs against the stored (judge) verdicts, by stratum.

    python -m v6.goldfilter.report_votes data/gold-pilot/votes-nli-mlaurer.jsonl
"""
from __future__ import annotations

import collections
import json
import sys


def main() -> int:
    S = {(j["ri"], j["ci"]): j for j in map(json.loads, open("data/gold-pilot/sample.jsonl"))}
    V = [json.loads(l) for l in open(sys.argv[1])]
    key = "fact_entail" if "fact_entail" in V[0] else "score" if "score" in V[0] else "verdict"
    by = collections.defaultdict(list)
    for v in V:
        s = S[(v["ri"], v["ci"])]
        src = s["stratum"][0]
        grp = "synthetic-false" if src.startswith("neg:") else "kept"
        by[(grp, s["verdict"])].append(v)
    print(f"{'group':16s} {'stored verdict':15s} {'n':>6s}  mean  >0.5  " + ("neg>0.5 contra>0.5" if key == "fact_entail" else ""))
    for k in sorted(by):
        xs = by[k]
        if key == "verdict":
            c = collections.Counter(x["verdict"] for x in xs)
            print(f"{k[0]:16s} {k[1]:15s} {len(xs):6d}  same {c[k[1]] / len(xs):.2f}  top {c.most_common(3)}")
            continue
        sc = [x[key] for x in xs if x[key] is not None]
        if not sc:
            continue
        line = f"{k[0]:16s} {k[1]:15s} {len(xs):6d}  {sum(sc) / len(sc):.2f}  {sum(e > 0.5 for e in sc) / len(sc):.2f}"
        if key == "fact_entail":
            ne = [x["neg_entail"] for x in xs]
            fc = [x["fact_contra"] for x in xs if x["fact_contra"] is not None]
            line += f"  {sum(e > 0.5 for e in ne) / len(ne):.2f}"
            if fc:
                line += f"    {sum(e > 0.5 for e in fc) / len(fc):.2f}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

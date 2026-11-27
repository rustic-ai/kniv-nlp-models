"""Score the stored judge verdicts and each voter against the hand checks.

Core decision: stated (any verdict but not_supported) or not. Also the exact
verdict for the judge, and each voter's accuracy at 0.5, split by why the item
was drawn. Calibration items are a stratified draw, so pooled numbers are
reported per reason, not as one population estimate.

    uv run python -m v6.goldfilter.score_checks [--answers data/gold-pilot/hand-checks-1-answers.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import json

STATED = {"supported", "negated", "hypothetical", "planned", "desired", "questioned", "reported"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="data/gold-pilot/hand-checks-1-answers.jsonl")
    ap.add_argument("--checks", default="data/gold-pilot/hand-checks-1.jsonl")
    a = ap.parse_args()
    k = lambda j: (j["ri"], j["ci"])
    A = {k(j): j for j in map(json.loads, open(a.answers))}
    C = {k(j): j for j in map(json.loads, open(a.checks))}
    P = {k(j): j for j in map(json.loads, open("data/gold-pilot/posterior.jsonl"))}
    try:
        Q = {k(j): j for j in map(json.loads, open("data/gold-pilot/votes-qwen3-4b.jsonl"))}
    except FileNotFoundError:
        Q = {}
    groups = collections.defaultdict(list)
    for key, ans in A.items():
        why = C[key]["why"]
        g = "calibration" if why.startswith("calibration") else why
        groups[g].append(key)
        groups["all"].append(key)
    voters = ["nli", "factcg", "gliclass", "glidre"]
    hdr = f"{'group':44s} {'n':>4s} {'hand stated':>11s} {'judge':>6s} {'judge exact':>11s} {'post>0.5':>8s} " + \
          " ".join(f"{v:>8s}" for v in voters) + f" {'qwen':>6s} {'args ok':>7s}"
    print(hdr)
    for g in ["calibration", "synthetic negative", "disagree: judge stated, voters not",
              "disagree: judge not stated, voters stated", "high posterior, split outside vote", "all"]:
        ks = groups.get(g, [])
        if not ks:
            continue
        hs = [A[x]["verdict"] in STATED for x in ks]
        jv = [C[x]["stored_verdict"] for x in ks]
        jj = [(v in STATED) == h for v, h, x in zip(jv, hs, ks) if v != "unjudged"]
        je = [v == A[x]["verdict"] for v, x in zip(jv, ks) if v != "unjudged"]
        pp = [(P[x]["post"] > 0.5) == h for x, h in zip(ks, hs)]
        vs = []
        for v in voters:
            r = [(P[x]["votes"][v] > 0.5) == h for x, h in zip(ks, hs) if P[x]["votes"][v] is not None]
            vs.append(f"{sum(r) / len(r):8.2f}" if r else f"{'-':>8s}")
        qq = [(Q[x]["verdict"] in STATED) == h for x, h in zip(ks, hs) if x in Q and Q[x].get("verdict")]
        ok = [A[x]["arg_ok"] for x in ks]
        f = lambda r: f"{sum(r) / len(r):.2f}" if r else "-"
        print(f"{g:44s} {len(ks):4d} {f(hs):>11s} {f(jj):>6s} {f(je):>11s} {f(pp):>8s} " + " ".join(vs) +
              f" {f(qq):>6s} {f(ok):>7s}")
    # confusion of the judge's exact verdict on items both labelled
    cm = collections.Counter((C[x]["stored_verdict"], A[x]["verdict"]) for x in groups["all"]
                             if C[x]["stored_verdict"] != "unjudged")
    print("\njudge -> hand (most common disagreements):")
    for (j, h), n in cm.most_common():
        if j != h:
            print(f"  {j:14s} -> {h:14s} {n}")
    print("\nbroken arguments by hand verdict:",
          dict(collections.Counter(A[x]["verdict"] for x in groups["all"] if not A[x]["arg_ok"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

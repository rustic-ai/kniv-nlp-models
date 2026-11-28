"""Draw the certification sample for the gold-filter accept rule.

Accept rule (facts layer, rubric r1): the stored judge verdict is a stated
verdict and ``arg_check.flags`` is empty. The draw is a fresh random sample of
the accepted, non-synthetic facts in the pilot sample, excluding hand-checked
facts. It is drawn with probability proportional to each fact's sampling
weight, so the hit rate estimates the corpus-level precision of the accepted
set. One fact per record.

    uv run python -m v6.goldfilter.cert_sample --n 300                      # cert-1 (seed 11)
    uv run python -m v6.goldfilter.cert_sample --n 300 --name cert-2 --seed 23 --exclude cert-1
    uv run python -m v6.goldfilter.cert_sample --name cert-2 --score data/gold-pilot/cert-2-answers.jsonl

A later sample excludes the facts and records of every earlier one, so it is
fresh for a filter tuned on them.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from scipy.stats import beta

from v6.goldfilter.arg_check import flags

D = Path("data/gold-pilot")
STATED = {"supported", "negated", "hypothetical", "planned", "desired", "questioned", "reported"}


def clopper_pearson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def draw(n: int, seed: int, name: str, exclude: list[str]) -> None:
    recs = json.loads(Path("data/v6-corpus/verifier_v3full.json").read_text())["records"]
    S = [json.loads(l) for l in open(D / "sample.jsonl")]
    used = {(j["ri"], j["ci"]) for j in map(json.loads, open(D / "hand-checks-1.jsonl"))}
    seen_rids = set()
    for e in exclude:
        for j in map(json.loads, open(D / f"{e}.jsonl")):
            used.add((j["ri"], j["ci"])); seen_rids.add(j["rid"])
    pool = [s for s in S if not s["stratum"][0].startswith("neg:") and s["verdict"] in STATED
            and (s["ri"], s["ci"]) not in used and s["rid"] not in seen_rids and not flags(recs[s["ri"]], recs[s["ri"]]["cands"][s["ci"]])]
    rnd = random.Random(seed)
    # weighted sampling without replacement (Efraimidis-Spirakis keys)
    keyed = sorted(pool, key=lambda s: -rnd.random() ** (1.0 / max(s["weight"], 1e-9)))
    out, rids = [], set()
    for s in keyed:
        if s["rid"] in rids:
            continue
        rids.add(s["rid"]); out.append(s)
        if len(out) == n:
            break
    with open(D / f"{name}.jsonl", "w") as f:
        for i, s in enumerate(out):
            f.write(json.dumps({"n": i, "ri": s["ri"], "ci": s["ci"], "rid": s["rid"], "why": "certification",
                                "stratum": s["stratum"], "stored_verdict": s["verdict"]}) + "\n")
    print("accepted pool", len(pool), "drawn", len(out), dict(collections.Counter(s["stratum"][0] for s in out)))


def score(answers: str, name: str) -> None:
    A = [json.loads(l) for l in open(answers)]
    C = {(j["ri"], j["ci"]): j for j in map(json.loads, open(D / f"{name}.jsonl"))}
    A = [j for j in A if j.get("verdict") is not None]
    ok = [j["verdict"] in STATED and bool(j["arg_ok"]) for j in A]
    ex = [j["verdict"] == C[(j["ri"], j["ci"])]["stored_verdict"] and bool(j["arg_ok"]) for j in A]
    for name, r in (("stated, arguments OK", ok), ("exact verdict, arguments OK", ex)):
        k, n = sum(r), len(r)
        lo, hi = clopper_pearson(k, n)
        print(f"{name:28s} {k}/{n} = {k / n:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    by = collections.defaultdict(list)
    for j, o in zip(A, ok):
        by[C[(j["ri"], j["ci"])]["stratum"][0]].append(o)
    for s, r in sorted(by.items(), key=lambda x: -len(x[1])):
        print(f"  {s:10s} {sum(r)}/{len(r)}")
    fails = collections.Counter((C[(j["ri"], j["ci"])]["stored_verdict"], j["verdict"], bool(j["arg_ok"]))
                                for j, o in zip(A, ok) if not o)
    print("failures (judge, hand, arg_ok):", dict(fails))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--name", default="cert-1")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--score")
    a = ap.parse_args()
    score(a.score, a.name) if a.score else draw(a.n, a.seed, a.name, a.exclude)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

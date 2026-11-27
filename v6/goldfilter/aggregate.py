"""Combine the gold-filter pilot's votes: voter reliability, a provisional
posterior per fact, and the hand-check sample.

No hand checks exist yet, so two references stand in, and both are reported
apart:

- **synthetic negatives** (``neg:*`` candidates: a wrong relation, reversed
  direction or a cut/widened argument) are false by construction, apart from
  the odd accidental truth; they measure each voter's false-support rate with
  no labeller at all;
- **the stored judge verdicts** (GPT-6 / DeepSeek, kniv's own label family)
  measure agreement with the family that taught kniv, not accuracy.

The provisional posterior is a logistic combiner of the outside voters fitted
on the judge verdicts. It is used only to stratify the hand-check sample, never
to accept facts: after the hand checks, the voters' confusion matrices are
re-fitted on them (Dawid-Skene initialised from gold) and the threshold is
certified on a fresh random sample of the accepted set.

Core question per fact: does the passage state it at all (any verdict but
``not_supported``)? Polarity and modality are a separate, attribute-level vote.

    uv run python -m v6.goldfilter.aggregate [--checks 200]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

import numpy as np

D = Path("data/gold-pilot")
VOTERS = {   # file stem -> how to read P(stated)
    "nli": "votes-nli-mlaurer.jsonl",
    "factcg": "votes-factcg.jsonl",
    "gliclass": "votes-gliclass-v4edge.jsonl",
    "glidre": "votes-glidre-multiv2.jsonl",
}
STATED_KINDS = {"supported", "negated", "hypothetical", "planned", "desired", "questioned", "reported"}


def stated_score(name: str, v: dict) -> float | None:
    if name in ("nli", "factcg"):
        # the fact or its negation entailed: the passage takes a stance on the fact
        fe, ne = v.get("fact_entail"), v.get("neg_entail")
        if fe is None:
            return None
        return fe if name == "factcg" else max(fe, ne or 0.0)
    if name == "gliclass":
        if v.get("verdict") is None:
            return None
        p = max(v.get("scores", {}).values() or [0.0])
        return p if v["verdict"] in STATED_KINDS else 1.0 - p
    if name == "glidre":
        return v.get("score")
    raise KeyError(name)


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    x = np.array(pos + neg)
    r = x.argsort().argsort().astype(float) + 1
    # average ranks for ties
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    n1 = len(pos)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg)))


def fit_logit(X: np.ndarray, y: np.ndarray, w: np.ndarray, steps: int = 400, lr: float = 0.5) -> np.ndarray:
    Xb = np.hstack([X, np.ones((len(X), 1))])
    b = np.zeros(Xb.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Xb @ b))
        g = Xb.T @ (w * (p - y)) / w.sum() + 1e-3 * np.r_[b[:-1], 0]
        b -= lr * g
    return b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", type=int, default=200, help="hand checks to draw now (calibration + disagreements)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    S = [json.loads(l) for l in open(D / "sample.jsonl")]
    key = lambda j: (j["ri"], j["ci"])
    V = {n: {key(j): j for j in map(json.loads, open(D / f))} for n, f in VOTERS.items()}
    names = list(VOTERS)
    X = np.full((len(S), len(names)), np.nan)
    for i, s in enumerate(S):
        for k, n in enumerate(names):
            v = V[n].get(key(s))
            sc = stated_score(n, v) if v else None
            if sc is not None:
                X[i, k] = sc
    syn = np.array([s["stratum"][0].startswith("neg:") for s in S])
    ver = [s["verdict"] for s in S]
    judged = np.array([x != "unjudged" for x in ver])
    stated = np.array([x in STATED_KINDS for x in ver])
    w = np.array([s["weight"] for s in S], dtype=float)
    out: dict = {"n": len(S), "synthetic": int(syn.sum()), "judged": int(judged.sum())}

    # 1. reliability per voter
    rel = {}
    real = ~syn & judged
    for k, n in enumerate(names):
        col = X[:, k]
        ok = ~np.isnan(col)
        r = {
            "coverage": round(float(ok.mean()), 3),
            "auc_judge": round(auc(list(col[ok & real & stated]), list(col[ok & real & ~stated])), 3),
            "auc_vs_synthetic": round(auc(list(col[ok & real & stated]), list(col[ok & syn])), 3),
            "false_support_synthetic@0.5": round(float((col[ok & syn] > 0.5).mean()), 3),
            "support_judge_stated@0.5": round(float((col[ok & real & stated] > 0.5).mean()), 3),
        }
        by = {}
        for st in sorted({s["stratum"][0] for s in S}):
            m = ok & np.array([s["stratum"][0] == st for s in S])
            by[st] = round(float((col[m] > 0.5).mean()), 3) if m.any() else None
        r["support_rate_by_source@0.5"] = by
        rel[n] = r
    out["voters"] = rel

    # 2. error correlation between voters, on synthetic negatives (errors = false support)
    E = (np.nan_to_num(X, nan=0.0) > 0.5) & syn[:, None]
    cor = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pi, pj = E[syn, i].mean(), E[syn, j].mean()
            both = (E[syn, i] & E[syn, j]).mean()
            cor[f"{names[i]}~{names[j]}"] = round(float(both / (pi * pj)), 2) if pi * pj > 0 else None
    out["error_lift_synthetic"] = cor

    # 3. provisional posterior: logistic combiner on the judge verdicts (stratification only)
    Xf = np.nan_to_num(X, nan=0.5)
    lo = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    Z = lo(Xf)
    fit = real | syn
    y = np.where(syn, 0.0, stated.astype(float))
    b = fit_logit(Z[fit], y[fit], w[fit])
    post = 1 / (1 + np.exp(-(np.hstack([Z, np.ones((len(Z), 1))]) @ b)))
    out["combiner_coef"] = dict(zip(names + ["bias"], [round(float(x), 3) for x in b]))
    out["combiner_auc_judge"] = round(auc(list(post[real & stated]), list(post[real & ~stated])), 3)
    out["combiner_auc_vs_synthetic"] = round(auc(list(post[real & stated]), list(post[syn])), 3)
    outside = (Xf > 0.5).sum(1)
    agree = (post > 0.5) == stated
    out["judge_vs_outside_disagree"] = round(float((~agree & real).sum() / real.sum()), 3)
    out["posterior_bins"] = {f"{x / 10:.1f}": int(((post >= x / 10) & (post < (x + 1) / 10 + (x == 9))).sum())
                             for x in range(10)}

    # 4. hand-check sample: half calibration across posterior bins (heavier near the
    #    likely threshold), half disagreements (judge vs outside voters, and
    #    high-posterior items with a split outside vote); a few synthetic negatives
    rnd = random.Random(a.seed)
    idx = list(range(len(S)))
    rnd.shuffle(idx)
    picked: list[tuple[int, str]] = []
    seen = set()

    def take(pool, k, why):
        for i in pool:
            if k <= 0:
                break
            rid = S[i]["rid"]
            if i in seen or rid in {S[j]["rid"] for j, _ in picked}:
                continue
            seen.add(i); picked.append((i, why)); k -= 1

    n_cal = a.checks // 2
    weights = [0.5, 0.5, 0.7, 0.9, 1.1, 1.4, 1.6, 1.6, 1.3, 1.0]   # heavier at 0.5-0.9
    tot = sum(weights)
    for x in range(10):
        pool = [i for i in idx if not syn[i] and x / 10 <= post[i] < (x + 1) / 10 + (x == 9)]
        take(pool, round(n_cal * 0.94 * weights[x] / tot), f"calibration bin {x / 10:.1f}")
    take([i for i in idx if syn[i]], n_cal - len(picked), "synthetic negative")
    dis1 = [i for i in idx if real[i] and stated[i] and post[i] < 0.3]          # judge yes, voters no
    dis2 = [i for i in idx if real[i] and not stated[i] and post[i] > 0.7]      # judge no, voters yes
    dis3 = [i for i in idx if not syn[i] and post[i] > 0.7 and outside[i] == 2]  # split outside vote
    rest = a.checks - len(picked)
    take(dis1, rest * 4 // 10, "disagree: judge stated, voters not")
    take(dis2, rest * 4 // 10, "disagree: judge not stated, voters stated")
    take(dis3, a.checks - len(picked), "high posterior, split outside vote")
    by_why = collections.Counter(w for _, w in picked)
    out["hand_check_sample"] = dict(by_why)

    with open(D / "posterior.jsonl", "w") as f:
        for i, s in enumerate(S):
            f.write(json.dumps({"ri": s["ri"], "ci": s["ci"], "post": round(float(post[i]), 4),
                                "votes": {n: (None if math.isnan(X[i, k]) else round(float(X[i, k]), 4))
                                          for k, n in enumerate(names)}}) + "\n")
    with open(D / "hand-checks-1.jsonl", "w") as f:
        for n, (i, why) in enumerate(picked):
            s = S[i]
            f.write(json.dumps({"n": n, "ri": s["ri"], "ci": s["ci"], "rid": s["rid"], "why": why,
                                "stratum": s["stratum"], "post": round(float(post[i]), 4),
                                "stored_verdict": s["verdict"]}) + "\n")
    (D / "aggregate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

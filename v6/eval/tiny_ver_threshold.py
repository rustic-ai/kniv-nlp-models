"""The tiny's verifier threshold, read on the judged short-dev texts 500-999
(none of M1's 500; never trained on).

    KNIV_VERIFIER=ettin-17m-s-v8f3t-ver3ff1 \
        uv run python -m v6.eval.tiny_ver_threshold --run ettin-17m-s-v8f3t

The run predicts end to end with its verifier deciding trained relations down
to p >= 0.05, once; each candidate keeps its probability. A threshold then
keeps verified facts at p >= t (facts the verifier did not read keep the
margin rule). Precision is judged on the facts that match a judged fact of
the dev set (d123's nested decode with V1b, GPT-6 and DeepSeek); unmatched
facts are reported, and counted as not expressed in the lower-bound column.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

from . import heldout_zs as hz
from .m1_precision import OUT, POSITIVE, _configure, _same, labels_path, load_set

GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def run_preds(run: str, n: int, path: Path) -> list[list[dict]]:
    if path.exists():
        return pickle.loads(path.read_bytes())
    from ..infer import Extractor
    os.environ["KNIV_VER_THRESHOLD"] = "0.05"
    items = load_set("dev:500", n)
    ex = Extractor(run)
    boost0, dep = ex.span_boost, ex.unseen_offset
    ex.rel_offsets = {k: v + hz.SHIFT for k, v in ex.rel_offsets.items()}
    ex.unseen_offset = dep - hz.SHIFT
    ex.top = max(ex.top, 4)
    _configure(ex, "base+ver", boost0)
    rows = hz.predict(ex, items, "e2e")
    out = [[{"key": c["key"], "m": c["m"], "p": c["p"]} for c in r["cand"] if c["m"] > 0] for r in rows]
    path.write_bytes(pickle.dumps({"ids": [it["id"] for it in items], "cands": out}))
    return pickle.loads(path.read_bytes())


SAMPLE = "tinythr"     # judged as m1_precision's run "tinythr-dev-500"


def sample_name(run: str) -> str:
    """The judged sample's name: the tiny's first sample kept "tinythr"; any
    other run gets its own (the judge's item ids and label files carry it)."""
    return SAMPLE if run == "ettin-17m-s-v8f3t" else f"thr-{run}"


def build_sample(P: dict, n: int, cut: float, name: str = SAMPLE) -> None:
    """Preds file of ``n`` random dev texts (seed 7) with every candidate at p >= ``cut``,
    for ``m1_precision judge --run tinythr --set dev:500``."""
    import random
    items = {it["id"]: it for it in load_set("dev:500", 500)}
    ids = sorted(i for i, c in zip(P["ids"], P["cands"]) if any((x["p"] or 1) >= cut for x in c))
    pick = sorted(random.Random(7).sample(ids, n))
    by_id = dict(zip(P["ids"], P["cands"]))
    keep = [[c for c in by_id[i] if c["p"] is None or c["p"] >= cut] for i in pick]
    d = {"run": name, "items": [items[i] for i in pick],
         "preds": {"ver": [sorted({c["key"] for c in k}, key=str) for k in keep]},
         "margins": {"ver": [{c["key"]: c["p"] if c["p"] is not None else 1.0 for c in k} for k in keep]}}
    (OUT / f"preds-{name}-dev-500.pkl").write_bytes(pickle.dumps(d))
    print(f"sample: {n} texts, {sum(map(len, keep))} candidates at p >= {cut}")


def read_sample(name: str = SAMPLE, margins: dict | None = None) -> None:
    """Precision, true facts per text and recall against the judged pool of the
    sampled texts (teacher facts plus the tiny's candidates), per threshold."""
    d = pickle.loads((OUT / f"preds-{name}-dev-500.pkl").read_bytes())
    ms = d["margins"]["ver"] if margins is None else [margins.get(it["id"], {}) for it in d["items"]]
    for judge in ("astra", "deepseek", "both"):
        L = json.loads(labels_path(f"{name}-dev-500", judge, "c3").read_text())
        texts = [(t, ms[i]) for i, t in enumerate(L["texts"]) if t["judged"]]
        pool = sum(f["verdict"] in POSITIVE for t, _ in texts for f in t["facts"])
        print(f"## {judge}: {len(texts)} judged texts, pool {pool} expressed facts")
        print("| threshold | kept | P | true facts per text | R (pool) | F1 |\n|---|---|---|---|---|---|")
        for thr in GRID[2:]:
            k = tp = 0
            for t, ps in texts:
                for f in t["facts"]:
                    if "ver" not in f["src"]:
                        continue
                    p = next((v for key, v in ps.items() if _same((set(f["key"][0]), f["key"][1], set(f["key"][2])), key)), None)
                    if p is not None and p >= thr:
                        k += 1; tp += f["verdict"] in POSITIVE
            P, R = tp / max(k, 1), tp / max(pool, 1)
            print(f"| {thr:.2f} | {k} | {P:.3f} | {tp / len(texts):.2f} | {R:.3f} | {2 * P * R / max(P + R, 1e-9):.3f} |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="ettin-17m-s-v8f3t")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--ref", default="ultrabert-380m-v8p3-d123-dev-500")
    ap.add_argument("--sample", type=int, help="write a judging sample of this many texts")
    ap.add_argument("--cut", type=float, default=0.2)
    ap.add_argument("--read", action="store_true", help="read the judged sample")
    ap.add_argument("--rescore", action="store_true",
                    help="with --read: the sample's candidates at KNIV_VERIFIER's probabilities "
                         "(another verifier on the same extractor and texts)")
    a = ap.parse_args()
    ver = os.environ.get("KNIV_VERIFIER", f"{a.run}-ver1")
    if a.read:
        margins = None
        if a.rescore:
            P = run_preds(a.run, a.n, OUT / f"thr-{ver}-dev-500.pkl")
            margins = {i: {c["key"]: c["p"] if c["p"] is not None else 1.0 for c in cs}
                       for i, cs in zip(P["ids"], P["cands"])}
        read_sample(sample_name(a.run), margins)
        return 0
    P = run_preds(a.run, a.n, OUT / f"thr-{ver}-dev-500.pkl")
    if a.sample:
        build_sample(P, a.sample, a.cut, sample_name(a.run))
        return 0
    by_id = dict(zip(P["ids"], P["cands"]))
    res = {}
    for judge in ("astra", "deepseek", "both"):
        L = json.loads(labels_path(a.ref, judge, "c3").read_text())
        rows = []  # (p or None, matched, expressed)
        for t in L["texts"]:
            if not t.get("judged", True) or t["id"] not in by_id:
                continue
            for c in by_id[t["id"]]:
                f = next((f for f in t["facts"] if _same((set(f["key"][0]), f["key"][1], set(f["key"][2])), c["key"])), None)
                rows.append((c["p"], f is not None, f is not None and f["verdict"] in POSITIVE))
        print(f"## {judge}: {len(rows)} facts at p >= 0.05, {sum(r[1] for r in rows)} matched to a judged fact, "
              f"{sum(r[0] is None for r in rows)} not read by the verifier")
        print("| threshold | kept | matched | P on matched | P lower bound | true facts |")
        print("|---|---|---|---|---|---|")
        res[judge] = []
        for thr in GRID:
            k = [r for r in rows if r[0] is None or r[0] >= thr]
            m = [r for r in k if r[1]]
            tp = sum(r[2] for r in k)
            pm = tp / max(len(m), 1)
            pl = tp / max(len(k), 1)
            res[judge].append({"thr": thr, "kept": len(k), "matched": len(m), "p_matched": pm, "p_lower": pl, "tp": tp})
            print(f"| {thr:.2f} | {len(k)} | {len(m)} | {pm:.3f} | {pl:.3f} | {tp} |")
    (OUT / f"thr-{ver}-dev-500.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU cost of a v8 release against a v7.1 release, on schemas the verifier
decides (the latency budget: 3x on short texts, 7x at 500 words).

    uv run --extra export python -m v6.export.bench_v8 --release release-v8/ettin-17m \
        --base ~/.cache/.../kniv-v7-tiny-en/snapshots/<rev> [--variant int8] [--n 100]

- **short**: the first ``n`` M1 short texts (mean ~64 words), each with its
  own schema and entity types, as ``Kniv.window`` (linguistic layer on).
- **500 words**: Re-DocRED dev text in windows of 200 and 500 words, with
  M1's 24 most frequent trained relations outside Re-DocRED's (the
  verifier decides them) and entity types person, organization, location,
  date.

Per setting: the v7.1 release, the v8 release without its verifier, and
with it; total seconds (one warm-up pass, then the median of three), the
verifier's share, and the facts returned. INT8: ``--variant int8`` (each
release's INT8 graphs, label graphs FP16).
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


class Timed:
    def __init__(self, inner):
        self.inner, self.t = inner, defaultdict(float)

    def run(self, name, **x):
        t0 = time.perf_counter()
        out = self.inner.run(name, **x)
        self.t[name] += time.perf_counter() - t0
        return out


def short_items(n: int) -> list[dict]:
    from ..eval.m1_precision import load_set
    out = []
    for it in load_set("short", n):
        w = {"tokens": it["tokens"], "sentence_spans": [list(x) for x in it["sentence_spans"]]}
        if it.get("speakers"):
            w["sentence_speakers"] = it["speakers"]
        out.append((w, list(it["relations"]), [t if isinstance(t, dict) else {"name": t} for t in it["types"]]))
    return out


def long_items(trained: set) -> dict:
    from kniv_v7.runtime import windows
    from ..gold.redocred import load_rel_items
    from ..label_bank import load as load_bank
    from ..eval.m1_precision import load_set
    bank = {r["name"]: r for r in load_bank()["relations"]}
    rd = {n for n, r in bank.items() if r["source"] == "redocred"}
    freq = Counter(r["name"] for it in load_set("short", 500) for r in it["relations"]
                   if r["name"] in trained and r["name"] not in rd)
    rels = [{"name": n, "description": bank[n].get("description") or ""} for n, _ in freq.most_common(24)]
    types = [{"name": t} for t in ("person", "organization", "location", "date")]
    words = [w for it in load_rel_items("dev")[:60] for w in it.tokens]
    out = {}
    for n in (200, 500):
        out[n] = [(w, rels, types) for w in windows(" ".join(words[:n]))]
    return out


def run_set(k, tb, items, reps: int = 3) -> dict:
    def once():
        f = 0
        for w, rels, types in items:
            f += len(k.window(w, rels, types, True, k.top)["facts"])
        return f
    once()                                          # warm-up
    runs, graphs, facts = [], [], 0
    for _ in range(reps):
        tb.t.clear()
        t0 = time.perf_counter()
        facts = once()
        runs.append(time.perf_counter() - t0)
        graphs.append(dict(tb.t))
    i = int(np.argsort(runs)[len(runs) // 2])
    return {"total_s": runs[i], "verifier_s": graphs[i].get("verifier", 0.0), "facts": facts,
            "graphs_s": {n: round(v, 3) for n, v in sorted(graphs[i].items(), key=lambda kv: -kv[1])}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True, help="the v7.1 release directory")
    ap.add_argument("--variant", default="", help="int8: INT8 graphs, label graphs FP16")
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    from kniv_v7.runtime import Kniv, OnnxBackend
    variant = "int8,fp16" if a.variant == "int8" else (a.variant or None)

    def make(path, verifier):
        tb = Timed(OnnxBackend(path / "onnx", variant=variant))
        return Kniv(path, backend=tb, verifier=verifier), tb
    v8, tb8 = make(a.release, True)
    trained = v8.verifier.trained
    sets = {"short": short_items(a.n), **{f"{n} words": v for n, v in long_items(trained).items()}}
    res = {"machine": platform.processor() or platform.machine(), "variant": a.variant or "fp32", "n_short": a.n}
    for label, items in sets.items():
        row = {}
        for name, (path, ver) in {"v7.1": (a.base, False), "v8, no verifier": (a.release, False),
                                  "v8": (a.release, True)}.items():
            k, tb = make(path, ver)
            r = run_set(k, tb, items)
            row[name] = r
        b = row["v7.1"]["total_s"]
        print(f"{label} ({len(items)} {'texts' if label == 'short' else 'windows'}): " + "; ".join(
            f"{n} {r['total_s']:.2f} s ({r['total_s'] / b:.2f}x, verifier {r['verifier_s']:.2f} s, {r['facts']} facts)"
            for n, r in row.items()), flush=True)
        res[label] = row
    out = a.release / "onnx" / f"bench-v8-{a.variant or 'fp32'}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

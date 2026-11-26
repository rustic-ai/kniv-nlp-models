"""GLiDRE voter for the gold-filter pilot (cea-list-ia/glidre_multi_v2).

A zero-shot document relation extractor: given the passage, the head and tail
entities with their mentions, and the candidate's relation name, it scores
the relation for the (head, tail) pair. It can only confirm a fact (a missing
relation is weak evidence, since extractors miss many true facts), and it says
nothing about polarity or modality. Outputs only decide keep, drop or mask.

    .venv-gold/bin/python -m v6.goldfilter.vote_glidre \
        --out data/gold-pilot/votes-glidre-multiv2.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from glidre import GLiDRE

from v6.goldfilter.common import with_swap


def passage(r: dict, c: dict, context: int = 1):
    """Text of the sentences around the closest head/tail mentions, with the
    character offsets of every head and tail mention inside it."""
    ents, ss = r["entities"], r["sentence_spans"]
    best = None
    for a in ents[c["h"]]:
        for b in ents[c["t"]]:
            d = abs(a[0] - b[0])
            if best is None or d < best[0]:
                best = (d, min(a[0], b[0]), max(a[1], b[1]))
    _, lo, hi = best
    idx = [i for i, s in enumerate(ss) if s[1] > lo and s[0] < hi]
    s0 = ss[max(0, idx[0] - context)][0]
    s1 = ss[min(len(ss) - 1, idx[-1] + context)][1]
    starts, pos = {}, 0
    for k in range(s0, s1):
        starts[k] = pos
        pos += len(r["tokens"][k]) + 1
    text = " ".join(r["tokens"][s0:s1])

    def ments(e):
        out = []
        for a, b in ents[e]:
            if a >= s0 and b <= s1:
                st = starts[a]
                en = starts[b - 1] + len(r["tokens"][b - 1])
                out.append({"value": text[st:en], "start": st, "end": en})
        return out

    return text, ments(c["h"]), ments(c["t"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cea-list-ia/glidre_multi_v2")
    ap.add_argument("--sample", default="data/gold-pilot/sample.jsonl")
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()

    recs = json.loads(Path(a.src).read_text())["records"]
    items = [json.loads(l) for l in open(a.sample)]
    if a.limit:
        items = items[: a.limit]
    out = Path(a.out)
    done = {(j["ri"], j["ci"]) for j in map(json.loads, open(out))} if out.exists() else set()
    todo = [x for x in items if (x["ri"], x["ci"]) not in done]

    model = GLiDRE.from_pretrained(a.model)
    model = model.to(a.device).eval()
    t0 = time.time()
    with out.open("a") as f:
        for n, x in enumerate(todo, 1):
            c = recs[x["ri"]]["cands"][x["ci"]]
            text, mh, mt = passage(with_swap(recs[x["ri"]], c), c)
            label = x["rel"].replace("(s)", "").upper()
            score = None
            if mh and mt:
                mentions = [{"id": 0, "type": "ENT", "mentions": mh},
                            {"id": 1, "type": "ENT", "mentions": mt}]
                with torch.no_grad():
                    rels = model.predict_entities(text=text, labels=[label], mentions=mentions,
                                                  threshold=0.0, multi_label=True)
                score = 0.0
                for rel in rels:
                    i1 = {m["id"] for m in rel["entity_1"]}
                    i2 = {m["id"] for m in rel["entity_2"]}
                    if 0 in i1 and 1 in i2:  # head -> tail, the candidate's direction
                        score = max(score, float(rel["score"]))
            f.write(json.dumps({"ri": x["ri"], "rid": x["rid"], "ci": x["ci"],
                                "score": None if score is None else round(score, 4)}) + "\n")
            if n % 500 == 0 or n == len(todo):
                f.flush()
                print(f"{n}/{len(todo)} {n / (time.time() - t0):.1f} facts/s", flush=True)
    print("done", len(todo), f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

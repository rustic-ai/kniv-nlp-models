"""GLiClass voter for the gold-filter pilot (knowledgator/gliclass-v4-edge).

Single-label choice between eight plain-language readings of the passage's
stance on the candidate fact (the verifier's eight verdicts). GLiClass may be
a near relative of our own models' data, so it votes but can never be a fact's
only support from outside kniv. Outputs only decide keep, drop or mask.

    .venv-gliclass/bin/python -m v6.goldfilter.vote_gliclass \
        --out data/gold-pilot/votes-gliclass-v4edge.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from gliclass import GLiClassModel, ZeroShotClassificationPipeline
from transformers import AutoTokenizer

from v6.goldfilter.common import premise, with_swap

READINGS = {
    "states the fact as true": "supported",
    "does not state the fact": "not_supported",
    "says the fact is not true": "negated",
    "states the fact only as a possibility or condition": "hypothetical",
    "states the fact as planned or scheduled": "planned",
    "says someone wants the fact": "desired",
    "only asks whether the fact holds": "questioned",
    "attributes the fact to someone else's claim": "reported",
}
PROMPT = "What does the passage say about the candidate fact?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="knowledgator/gliclass-v4-edge")
    ap.add_argument("--sample", default="data/gold-pilot/sample.jsonl")
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()

    recs = json.loads(Path(a.src).read_text())["records"]
    items = [json.loads(l) for l in open(a.sample)]
    if a.limit:
        items = items[: a.limit]
    out = Path(a.out)
    done = {(j["ri"], j["ci"]) for j in map(json.loads, open(out))} if out.exists() else set()
    todo = [x for x in items if (x["ri"], x["ci"]) not in done]

    model = GLiClassModel.from_pretrained(a.model)
    # the repo's tokenizer config lists extra_special_tokens in the newer list
    # form, which transformers 4.x cannot read; they are the ordinary specials
    tok = AutoTokenizer.from_pretrained(a.model, extra_special_tokens={})
    pipe = ZeroShotClassificationPipeline(model, tok, classification_type="single-label",
                                          max_length=1024, device=torch.device(a.device))
    labels = list(READINGS)
    t0 = time.time()
    with out.open("a") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i : i + a.batch]
            texts = []
            for x in chunk:
                c = recs[x["ri"]]["cands"][x["ci"]]
                r = with_swap(recs[x["ri"]], c)
                p = premise(r, c, speakers=True, context=1)
                texts.append(f"Candidate fact: {x['head']} --{x['rel']}--> {x['tail']}\nPassage:\n{p}")
            res = pipe(texts, labels, prompt=PROMPT, threshold=0.0, batch_size=a.batch)
            for x, rr in zip(chunk, res):
                scores = {READINGS[d["label"]]: round(float(d["score"]), 4) for d in rr}
                best = max(scores, key=scores.get) if scores else None
                f.write(json.dumps({"ri": x["ri"], "rid": x["rid"], "ci": x["ci"],
                                    "verdict": best, "scores": scores}) + "\n")
            n = i + len(chunk)
            if (i // a.batch) % 20 == 0 or n == len(todo):
                f.flush()
                print(f"{n}/{len(todo)} {n / (time.time() - t0):.1f} facts/s", flush=True)
    print("done", len(todo), f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

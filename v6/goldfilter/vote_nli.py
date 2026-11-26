"""Entailment voter for the gold-filter pilot (NLI / fact-consistency models).

For each sampled fact, the premise is the sentences that hold the head and
tail mentions closest to each other, and two hypotheses are scored: the fact
("<head> <relation> <tail>.") and its negation ("It is not true that ...").
Outputs per fact: P(entail), P(contradict) for the fact, and the same for the
negation, so a voter can say supported, negated, or abstain.

The verbalisation is a plain template; the pilot measures how far that gets
before anything finer is built. Vote outputs only decide keep, drop or mask:
they are never used as training labels.

    .venv-gold/bin/python -m v6.goldfilter.vote_nli \
        --model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli \
        --out data/gold-pilot/votes-nli-mlaurer.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

VERBISH = ("has", "is", "was", "uses", "used", "located", "part of", "affects",
           "causes", "caused", "produces", "produced", "creates", "created",
           "supports", "enables", "influences", "contributes", "participates",
           "applies", "occurred", "held", "provided", "based", "subtype",
           "subclass", "instance", "owned", "owns", "works", "member")


def verbalise(h: str, rel: str, t: str) -> str:
    r = rel.replace("(s)", "")
    if r.startswith(VERBISH) or r.split()[-1] in {"of", "in", "by", "for", "to", "at", "with", "on", "from"}:
        if r.startswith(("subtype", "subclass", "instance", "part of", "member")):
            r = "is " + ("a " if not r.startswith("part") else "") + r
        return f"{h} {r} {t}."
    return f"The {r} of {h} is {t}."


def premise(r: dict, c: dict) -> str:
    ents = r["entities"]
    best = None
    for a in ents[c["h"]]:
        for b in ents[c["t"]]:
            dist = abs(a[0] - b[0])
            if best is None or dist < best[0]:
                best = (dist, min(a[0], b[0]), max(a[1], b[1]))
    _, lo, hi = best
    spans = [s for s in r["sentence_spans"] if s[1] > lo and s[0] < hi]
    s0, s1 = spans[0][0], spans[-1][1]
    return " ".join(r["tokens"][s0:s1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sample", default="data/gold-pilot/sample.jsonl")
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()

    recs = {r["id"]: r for r in json.loads(Path(a.src).read_text())["records"]}
    items = [json.loads(l) for l in open(a.sample)]
    if a.limit:
        items = items[: a.limit]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(j["rid"], j["ci"]) for j in map(json.loads, open(out))}
    todo = [x for x in items if (x["rid"], x["ci"]) not in done]

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model).to(a.device).eval()
    lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    ent = next((i for n, i in lab.items() if n.startswith("entail") or n in {"supported", "label_1", "1"}), None)
    con = next((i for n, i in lab.items() if n.startswith("contra")), None)
    print("labels", model.config.id2label, "entail", ent, "contra", con, flush=True)

    t0 = time.time()
    with out.open("a") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i : i + a.batch]
            pre, hyp = [], []
            for x in chunk:
                r = recs[x["rid"]]
                c = r["cands"][x["ci"]]
                p = premise(r, c)
                hy = verbalise(x["head"], x["rel"], x["tail"])
                pre += [p, p]
                hyp += [hy, "It is not true that " + hy[0].lower() + hy[1:]]
            enc = tok(pre, hyp, truncation="only_first", max_length=512, padding=True, return_tensors="pt").to(a.device)
            with torch.no_grad():
                pr = model(**enc).logits.float().softmax(-1).cpu()
            for k, x in enumerate(chunk):
                pf, pn = pr[2 * k], pr[2 * k + 1]
                f.write(json.dumps({
                    "rid": x["rid"], "ci": x["ci"],
                    "fact_entail": round(float(pf[ent]), 4),
                    "fact_contra": round(float(pf[con]), 4) if con is not None else None,
                    "neg_entail": round(float(pn[ent]), 4),
                    "neg_contra": round(float(pn[con]), 4) if con is not None else None,
                }) + "\n")
            if (i // a.batch) % 50 == 0:
                n = i + len(chunk)
                print(f"{n}/{len(todo)} {n / (time.time() - t0):.1f} facts/s", flush=True)
    print("done", len(todo), f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

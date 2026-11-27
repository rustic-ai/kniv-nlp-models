"""Local LLM voter for the gold-filter pilot (MLX: Qwen3-4B, Gemma 4 E4B).

Asks the model for the passage's stance on one candidate fact, using the same
eight verdicts as the verifier data, plus who holds it and when. Greedy
decoding, JSON answer. Vote outputs only decide keep, drop or mask: they are
never used as training labels.

    .venv-llm/bin/python -m v6.goldfilter.vote_llm \
        --model Qwen/Qwen3-4B-Instruct-2507 --out data/gold-pilot/votes-qwen3-4b.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

from v6.goldfilter.common import premise, with_swap

PREFILL = '{"verdict": "'

VERDICTS = ["supported", "not_supported", "negated", "hypothetical", "planned",
            "desired", "questioned", "reported"]

INSTRUCTIONS = """You check one candidate fact against a passage. Read the passage only; do not use outside knowledge.

Answer with one verdict:
- supported: the passage states the fact as true.
- not_supported: the passage does not say it, says something else, or the relation or direction is wrong.
- negated: the passage says the fact is not true.
- hypothetical: the passage states it only under a condition or as a possibility.
- planned: the passage states it as intended or scheduled, not yet done.
- desired: someone wants or asks for it.
- questioned: it is only asked about.
- reported: the passage attributes it to someone else's claim, belief or report.

Also give "holder": who states or holds the fact ("author" for the narrator, a speaker's name, or the reported source), and "time": the time expression it holds at, copied from the passage, or null.

Reply with JSON only: {"verdict": "...", "holder": "...", "time": ...}"""


def prompt_for(tok, passage: str, h: str, rel: str, t: str) -> str:
    user = (f"{INSTRUCTIONS}\n\nPassage:\n{passage}\n\n"
            f"Candidate fact: head = \"{h}\"; relation = \"{rel}\"; tail = \"{t}\"\n"
            "(read as: head --relation--> tail)")
    msgs = [{"role": "user", "content": user}]
    s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if "<|turn>model" in s:
        # Gemma 4 E4B reasons in its answer even with thinking off: start the
        # JSON reply for it (an empty thought block alone was not enough)
        s += "<|channel>thought\n<channel|>" + PREFILL
    return s


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    v = str(j.get("verdict", "")).strip().lower()
    return {"verdict": v if v in VERDICTS else None,
            "holder": j.get("holder"), "time": j.get("time")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sample", default="data/gold-pilot/sample.jsonl")
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shuffle", type=int, default=0, help="seed; 0 keeps sample order")
    ap.add_argument("--context", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    recs = json.loads(Path(a.src).read_text())["records"]
    items = [json.loads(l) for l in open(a.sample)]
    if a.shuffle:
        import random
        random.Random(a.shuffle).shuffle(items)
    if a.limit:
        items = items[: a.limit]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(j["ri"], j["ci"]) for j in map(json.loads, open(out))}
    todo = [x for x in items if (x["ri"], x["ci"]) not in done]

    model, tok = load(a.model)
    sampler = make_sampler(temp=0.0)
    t0 = time.time()
    bad = 0
    with out.open("a") as f:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i : i + a.batch]
            prompts, prompts_text = [], []
            for x in chunk:
                r = recs[x["ri"]]
                c = r["cands"][x["ci"]]
                r = with_swap(r, c)
                p = premise(r, c, speakers=True, context=a.context)
                # head and tail are already in the candidate's own direction
                s_ = prompt_for(tok, p, x["head"], x["rel"], x["tail"])
                prompts_text.append(s_)
                prompts.append(tok.encode(s_, add_special_tokens=False))
            res = batch_generate(model, tok, prompts, max_tokens=60, sampler=sampler)
            for x, text in zip(chunk, res.texts):
                if prompts_text[0].endswith(PREFILL):   # the instructions also contain PREFILL
                    text = PREFILL + text
                j = parse(text)
                bad += j["verdict"] is None
                f.write(json.dumps({"ri": x["ri"], "rid": x["rid"], "ci": x["ci"], **j,
                                    "raw": text if j["verdict"] is None else None}) + "\n")
            f.flush()
            n = i + len(chunk)
            if (i // a.batch) % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {n / (time.time() - t0):.2f} facts/s, unparsed {bad}", flush=True)
    print("done", len(todo), f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

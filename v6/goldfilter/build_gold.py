"""Build the facts-layer gold set from the V3 verifier corpus (train split).

Accept rule (rubric r1, docs/gold-filter-pilot.md): a real (non-synthetic)
candidate fact is gold when its stored judge verdict is a stated verdict
(supported, negated, hypothetical, planned, desired, questioned, reported)
and the argument check raises no flag, with tags and parses from spaCy
en_core_web_trf (``spacy_tags.py``). Facts read by hand take the hand verdict
instead (``verdict`` then holds it; ``judge_verdict`` keeps the stored one).

Writes ``data/gold/facts-gold-v1.jsonl``, one line per judged stated fact with
``gold`` true/false and the argument flags, plus ``summary.json``. ``--cert``
then draws a uniform random certification sample of gold facts, one per
record, excluding every fact and record read in earlier hand checks:

    uv run --extra goldfilter python -m v6.goldfilter.build_gold
    uv run --extra goldfilter python -m v6.goldfilter.build_gold --cert 300
    uv run python -m v6.goldfilter.build_gold --score data/gold-pilot/cert-4-answers.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from v6.goldfilter import arg_check
from v6.goldfilter.cert_sample import STATED, clopper_pearson
from v6.goldfilter.common import with_swap

SRC = Path("data/v6-corpus/verifier_v3full.json")
OUT = Path("data/gold")
GOLD = OUT / "facts-gold-v1.jsonl"
D = Path("data/gold-pilot")
SEEN = ["hand-checks-1", "cert-1", "cert-2", "cert-3"]
HAND = ["hand-checks-1-answers-r1", "cert-1-answers", "cert-2-answers", "cert-3-answers", "cert-4-answers"]


def hand_verdicts() -> dict[tuple[int, int], dict]:
    """Hand readings under rubric r1; a later file wins. They override the rule."""
    out = {}
    for name in HAND:
        p = D / f"{name}.jsonl"
        if p.exists():
            for j in map(json.loads, open(p)):
                if j.get("verdict") is not None:
                    out[(j["ri"], j["ci"])] = j
    return out


def build() -> None:
    d = json.loads(SRC.read_text())
    recs, V = d["records"], d["verdicts"]
    arg_check.use_spacy(recs)
    hand = hand_verdicts()
    n_hand = collections.Counter()
    OUT.mkdir(parents=True, exist_ok=True)
    tot, gold, fl = collections.Counter(), collections.Counter(), collections.Counter()
    with open(GOLD.with_suffix(".tmp"), "w") as f:
        for ri, r in enumerate(recs):
            if r["split"] != "train":
                continue
            conv = r["speakers"] is not None
            for ci, c in enumerate(r["cands"]):
                if c["src"].startswith("neg:") or c["y"] < 0 or V[c["y"]] not in STATED:
                    continue
                flags = arg_check.flags(r, c)
                rs = with_swap(r, c)
                key = (c["src"], conv)
                h = hand.get((ri, ci))
                is_gold = not flags
                verdict = V[c["y"]]
                if h is not None:
                    is_gold = h["verdict"] in STATED and bool(h["arg_ok"])
                    n_hand[(not flags, is_gold)] += 1
                    if is_gold:
                        verdict = h["verdict"]
                tot[key] += 1
                gold[key] += is_gold
                fl.update(flags)
                f.write(json.dumps({"rid": r["id"], "ri": ri, "ci": ci, "src": c["src"], "conversation": conv,
                                    "h": c["h"], "t": c["t"], "head": rs["names"][c["h"]], "rel": c["rel"],
                                    "tail": rs["names"][c["t"]], "verdict": verdict,
                                    "judge_verdict": V[c["y"]], "gold": is_gold, "flags": flags,
                                    "hand": h is not None}) + "\n")
    GOLD.with_suffix(".tmp").rename(GOLD)
    summary = {"rule": "stated judge verdict and no argument flag (spaCy en_core_web_trf tags)",
               "judged_stated": sum(tot.values()), "gold": sum(gold.values()),
               "hand_overrides": {f"rule {'accepts' if a else 'rejects'}, hand {'accepts' if b else 'rejects'}": n
                                  for (a, b), n in sorted(n_hand.items())},
               "flags": dict(fl.most_common()),
               "by_source": {f"{s}{' (conversation)' if cv else ''}": [gold[(s, cv)], tot[(s, cv)]]
                             for (s, cv) in sorted(tot, key=lambda k: -tot[k])}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def draw(n: int, seed: int, name: str) -> None:
    used, seen_rids = set(), set()
    for e in SEEN:
        for j in map(json.loads, open(D / f"{e}.jsonl")):
            used.add((j["ri"], j["ci"]))
            seen_rids.add(j.get("rid") or "")
    recs = json.loads(SRC.read_text())["records"]
    seen_rids |= {recs[ri]["id"] for ri, _ in used}
    pool = [j for j in map(json.loads, open(GOLD)) if j["gold"] and j["rid"] not in seen_rids]
    rnd = random.Random(seed)
    rnd.shuffle(pool)
    out, rids = [], set()
    for j in pool:
        if j["rid"] in rids:
            continue
        rids.add(j["rid"]); out.append(j)
        if len(out) == n:
            break
    with open(D / f"{name}.jsonl", "w") as f:
        for i, j in enumerate(out):
            f.write(json.dumps({"n": i, "ri": j["ri"], "ci": j["ci"], "rid": j["rid"], "why": "certification",
                                "stratum": [j["src"], j["verdict"], j["conversation"]],
                                "stored_verdict": j["verdict"]}) + "\n")
    print("gold pool", len(pool), "drawn", len(out), dict(collections.Counter(j["src"] for j in out)))


def score(answers: str, name: str) -> None:
    C = {(j["ri"], j["ci"]): j for j in map(json.loads, open(D / f"{name}.jsonl"))}
    A = [j for j in map(json.loads, open(answers)) if j.get("verdict") is not None]
    for label, ok in (("stated, arguments OK", lambda j: j["verdict"] in STATED and j["arg_ok"]),
                      ("exact verdict, arguments OK",
                       lambda j: j["verdict"] == C[(j["ri"], j["ci"])]["stored_verdict"] and j["arg_ok"])):
        k = sum(bool(ok(j)) for j in A)
        lo, hi = clopper_pearson(k, len(A))
        print(f"{label:28s} {k}/{len(A)} = {k / len(A):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    by = collections.defaultdict(list)
    for j in A:
        st = C[(j["ri"], j["ci"])]["stratum"]
        by[st[0] + (" conv" if st[2] else "")].append(j["verdict"] in STATED and j["arg_ok"])
    for s, r in sorted(by.items(), key=lambda x: -len(x[1])):
        print(f"  {s:16s} {sum(r)}/{len(r)}")
    print("failures (judge, hand, arg_ok):", dict(collections.Counter(
        (C[(j["ri"], j["ci"])]["stored_verdict"], j["verdict"], j["arg_ok"])
        for j in A if not (j["verdict"] in STATED and j["arg_ok"]))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert", type=int)
    ap.add_argument("--name", default="cert-4")
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--score")
    a = ap.parse_args()
    if a.score:
        score(a.score, a.name)
    elif a.cert:
        draw(a.cert, a.seed, a.name)
    else:
        build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

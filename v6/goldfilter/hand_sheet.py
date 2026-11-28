"""Write a blind hand-check sheet for the gold-filter pilot.

Each item shows the passage (the sentences around the closest head and tail
mentions, one sentence either side, speakers kept), the head and tail marked
in it, and the candidate fact. The stored verdict, the voters' scores and the
reason the item was drawn are left out, so the checker is not anchored.

The checker fills ``answers`` in the companion JSONL: ``verdict`` (one of the
eight verifier verdicts), ``arg_ok`` (both arguments are whole, correct
mentions) and an optional note.

    uv run python -m v6.goldfilter.hand_sheet --checks data/gold-pilot/hand-checks-1.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from v6.goldfilter.common import with_swap

VERDICTS = "supported, not_supported, negated, hypothetical, planned, desired, questioned, reported"


def passage(r: dict, c: dict, context: int = 1) -> str:
    ents, ss, tok = r["entities"], r["sentence_spans"], r["tokens"]
    best = None
    for a in ents[c["h"]]:
        for b in ents[c["t"]]:
            d = abs(a[0] - b[0])
            if best is None or d < best[0]:
                best = (d, a, b)
    _, ha, ta = best
    lo, hi = min(ha[0], ta[0]), max(ha[1], ta[1])
    idx = [i for i, s in enumerate(ss) if s[1] > lo and s[0] < hi]
    i0, i1 = max(0, idx[0] - context), min(len(ss) - 1, idx[-1] + context)
    mark = {}
    for a, b in ents[c["h"]]:
        mark[a] = mark.get(a, "") + "[H "; mark[b - 1 + 0.5] = " H]"
    for a, b in ents[c["t"]]:
        mark[a] = mark.get(a, "") + "[T "; mark[b - 1 + 0.5] = mark.get(b - 1 + 0.5, "") + " T]"
    out = []
    for i in range(i0, i1 + 1):
        s0, s1 = ss[i]
        words = []
        for k in range(s0, s1):
            w = tok[k]
            if k in mark:
                w = mark[k] + w
            if k + 0.5 in mark:
                w = w + mark[k + 0.5]
            words.append(w)
        who = r["speakers"][i] if r.get("speakers") else None
        out.append((f"**{who}:** " if who else "") + " ".join(words))
    return "\n\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    recs = json.loads(Path(a.src).read_text())["records"]
    S = {(j["ri"], j["ci"]): j for j in map(json.loads, open("data/gold-pilot/sample.jsonl"))}
    items = [json.loads(l) for l in open(a.checks)]
    random.Random(a.seed).shuffle(items)          # mix the reasons for drawing
    base = Path(a.checks).with_suffix("")
    md = [f"# Gold-filter hand checks ({len(items)} facts)\n",
          "For each fact: what does the passage say about it? Verdict: " + VERDICTS + ".",
          "Also: are both arguments whole, correct mentions (`arg_ok`)? "
          "`[H ...H]` marks the head, `[T ...T]` the tail. Answer in "
          f"`{base.name}-answers.jsonl`.\n"]
    ans = []
    for q, it in enumerate(items, 1):
        r = recs[it["ri"]]
        c = r["cands"][it["ci"]]
        r = with_swap(r, c)
        s = S.get((it["ri"], it["ci"])) or {"head": r["names"][c["h"]], "rel": c["rel"], "tail": r["names"][c["t"]]}
        md.append(f"## {q}. {s['head']} --{s['rel']}--> {s['tail']}\n")
        md.append(passage(r, c) + "\n")
        ans.append({"q": q, "ri": it["ri"], "ci": it["ci"], "head": s["head"], "rel": s["rel"],
                    "tail": s["tail"], "verdict": None, "arg_ok": None, "note": ""})
    Path(f"{base}.md").write_text("\n".join(md))
    Path(f"{base}-answers.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ans))
    print(f"{base}.md", len(items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Rule-based argument check for the gold-filter pilot (no models, no calls).

A fact is only gold if both arguments are whole, distinct entity mentions.
The hand checks found about a quarter of sampled facts failing that, in ways
a stated-or-not check cannot see. Each rule names one failure:

- ``overlap``: a head and a tail mention share tokens (one nested in the other);
- ``contained``: one name's content words are a subset of the other's
  (circular facts such as "List of kings --about--> the kings"), equal names
  included ("Windows --has part--> Windows");
- ``long``: an argument longer than ``MAX_LEN`` tokens (a clause or sentence);
- ``dangling``: an argument starting or ending on a function word
  ("potential resistance to");
- ``cut``: a one-word capitalised mention whose neighbour inside the sentence
  is capitalised too ("United [States]"), or a name ending in an initial
  ("[Arne L] .");
- ``verb``: a one-token lowercase argument that reads as a verb form
  ("analyzing", "loaned", "carry");
- ``mismatch``: the name shares no word with any of its mentions.

    uv run python -m v6.goldfilter.arg_check            # score on the hand checks, rates on the sample
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from v6.goldfilter.common import with_swap

MAX_LEN = 12
DET = {"the", "a", "an", "this", "that", "these", "those", "its", "their", "his", "her", "our", "my",
       "your", "each", "every", "some", "any", "all", "of", "'s", "list", "number", "series", "group"}
FUNC = {"to", "of", "for", "with", "by", "in", "on", "at", "from", "and", "or", "but", "the", "a", "an",
        "that", "which", "who", "is", "are", "was", "were", "be", "can", "will", "would", "should",
        "not", "do", "does", "if", "as", ",", "(", "-"}
VERBS = {"carry", "set", "get", "make", "take", "use", "keep", "run", "go", "do", "find", "give",
         "handle", "help", "try", "put", "check", "add", "see", "buy", "sell", "pay", "send"}
ROLES = {"user", "assistant", "speaker", "narrator"}


def words(s: str) -> set[str]:
    out = set()
    for w in s.lower().split():
        w = w.strip(".,;:\"'()")
        if not w or w in DET:
            continue
        out.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return out


def closest(r: dict, c: dict):
    best = None
    for a in r["entities"][c["h"]]:
        for b in r["entities"][c["t"]]:
            d = abs(a[0] - b[0])
            if best is None or d < best[0]:
                best = (d, a, b)
    return best[1], best[2]


def flags(r: dict, c: dict) -> list[str]:
    r = with_swap(r, c)
    tok, out = r["tokens"], []
    starts = {s[0] for s in r["sentence_spans"]}
    hn, tn = r["names"][c["h"]], r["names"][c["t"]]
    if any(a[0] < b[1] and b[0] < a[1] for a in r["entities"][c["h"]] for b in r["entities"][c["t"]]):
        out.append("overlap")
    hw, tw = words(hn), words(tn)
    if hw and tw and (hw <= tw or tw <= hw):
        out.append("contained")
    for k in (c["h"], c["t"]):
        name, ms = r["names"][k], r["entities"][k]
        nt = name.split()
        if name.lower() in ROLES:
            continue
        if len(nt) > MAX_LEN:
            out.append("long")
        if nt and (nt[0].lower() in FUNC - {"the", "a", "an"} or nt[-1] in FUNC):
            out.append("dangling")
        if len(nt) == 1 and nt[0].islower() and (nt[0].endswith(("ing", "ed")) or nt[0] in VERBS) \
                or len(nt) == 1 and nt[0].lower() in VERBS and all(m[0] in starts for m in ms):
            out.append("verb")
        for a, b in ms:
            # a one-word capitalised name with a capitalised neighbour inside the
            # sentence ("United [States]"), or a name ending in an initial ("[Arne L] .")
            prev = tok[a - 1] if a > 0 and a - 1 not in starts else ""
            nxt = tok[b] if b < len(tok) and b not in starts else ""
            last = tok[b - 1]
            one = b - a == 1 and tok[a][:1].isupper()
            if (one and ((prev[:1].isupper() and prev.isalpha()) or (nxt[:1].isupper() and nxt.isalpha()))) or \
                    (nxt == "." and len(last) == 1 and last.isupper()):
                out.append("cut")
                break
        mw = set().union(*(words(" ".join(tok[a:b])) for a, b in ms)) if ms else set()
        if words(name) and not (words(name) & mw):
            out.append("mismatch")
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--answers", default="data/gold-pilot/hand-checks-1-answers.jsonl")
    a = ap.parse_args()
    recs = json.loads(Path(a.src).read_text())["records"]
    A = [json.loads(l) for l in open(a.answers)]
    tp = fp = fn = tn = 0
    by = collections.Counter()
    for j in A:
        f = flags(recs[j["ri"]], recs[j["ri"]]["cands"][j["ci"]])
        bad = not j["arg_ok"]
        tp += bool(f) and bad; fp += bool(f) and not bad; fn += (not f) and bad; tn += (not f) and not bad
        for x in f:
            by[(x, "broken" if bad else "ok")] += 1
    print(f"hand checks: {len(A)}  broken {tp + fn}  flagged {tp + fp}  precision {tp / max(1, tp + fp):.2f}  "
          f"recall {tp / max(1, tp + fn):.2f}")
    for x in sorted({k for k, _ in by}):
        print(f"  {x:10s} broken {by[(x, 'broken')]:3d}  ok {by[(x, 'ok')]:3d}")
    S = [json.loads(l) for l in open("data/gold-pilot/sample.jsonl")]
    rate = collections.Counter()
    tot = collections.Counter()
    for s in S:
        src = s["stratum"][0]
        tot[src] += 1
        if flags(recs[s["ri"]], recs[s["ri"]]["cands"][s["ci"]]):
            rate[src] += 1
    print("\nflag rate on the pilot sample by source:")
    for src in sorted(tot, key=lambda x: -tot[x]):
        print(f"  {src:22s} {tot[src]:6d}  {rate[src] / tot[src]:.3f}")
    print(f"  {'all':22s} {sum(tot.values()):6d}  {sum(rate.values()) / sum(tot.values()):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

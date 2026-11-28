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
- ``mismatch``: the name shares no word with any of its mentions;
- ``vp``: a mention that is a verb phrase or clause by its PTB tags (a local
  tagger trained on UD EWT, ``pos_tagger.py``): a lowercase first word tagged
  as a base, present or modal verb ("invade Caria", "turn off the box"), a
  past form followed by a function word ("crashed again", "aborted with an
  error", "shared 63 runs"), a finite verb after the first word ("the object
  has no header"), or leading adverbs skipped ("easily navigate ...").
  Gerunds (VBG) are left alone: a gerund phrase can be a noun;
- ``role``: a speaker role (user, assistant) whose closest mention is neither a
  pronoun nor the role word ("[Who] was the father of programming?");
- ``clause`` (spaCy parses only): a mention holding a verb with its own
  subject ("New Zealand beat Bangladesh by 9 wickets");
- ``count``: a bare number that is not a year ("89,000", article "28").

    uv run python -m v6.goldfilter.arg_check            # score on the hand checks, rates on the sample
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from v6.goldfilter.common import with_swap
from v6.goldfilter.pos_tagger import load as load_tagger

MAX_LEN = 12
DET = {"the", "a", "an", "this", "that", "these", "those", "its", "their", "his", "her", "our", "my",
       "your", "each", "every", "some", "any", "all", "of", "'s", "list", "number", "series", "group"}
FUNC = {"to", "of", "for", "with", "by", "in", "on", "at", "from", "and", "or", "but", "the", "a", "an",
        "that", "which", "who", "is", "are", "was", "were", "be", "can", "will", "would", "should",
        "not", "do", "does", "if", "as", ",", "(", "-"}
VERBS = {"carry", "set", "get", "make", "take", "use", "keep", "run", "go", "do", "find", "give",
         "handle", "help", "try", "put", "check", "add", "see", "buy", "sell", "pay", "send"}
ROLES = {"user", "assistant", "speaker", "narrator"}
FINITE = {"VB", "VBP", "VBZ", "MD"}
AFTER_PAST = {"DT", "IN", "RB", "RP", "PRP", "PRP$", "TO", "CC"}
_tags: dict[tuple[str, int], list[str]] = {}
_spacy: dict[tuple[str, int], dict] | None = None
GUARD = True  # the EWT verb-share guard against tagger errors


def use_spacy(recs: list[dict], guard: bool = False) -> None:
    """Read tags and parses from the en_core_web_trf cache (``spacy_tags.py``)
    instead of the small EWT tagger, and turn on the ``clause`` rule."""
    global _spacy, GUARD
    from v6.goldfilter.spacy_tags import load_cache
    _spacy = {(recs[ri]["id"], st): j for (ri, st), j in load_cache().items()}
    GUARD = guard


def sent_parse(r: dict, a: int) -> tuple[int, dict | None]:
    s = next(x for x in r["sentence_spans"] if x[0] <= a < x[1])
    return s[0], _spacy.get((r["id"], s[0])) if _spacy is not None else None


def sent_tags(r: dict, a: int) -> tuple[int, list[str]]:
    off, p = sent_parse(r, a)
    if p is not None:
        return off, p["tag"]
    s = next(x for x in r["sentence_spans"] if x[0] <= a < x[1])
    key = (r["id"], s[0])
    if key not in _tags:
        _tags[key] = load_tagger().tag(r["tokens"][s[0]:s[1]])
    return s[0], _tags[key]


def is_clause(r: dict, a: int, b: int) -> bool:
    """The mention holds a verb together with its own subject ("New Zealand beat
    Bangladesh", "Long-term debt increased"), and the verb is not a relative or
    adjectival clause inside a noun phrase ("the key that never left him")."""
    off, p = sent_parse(r, a)
    if p is None or b - a < 2:
        return False
    lo, hi = a - off, min(b - off, len(p["tag"]))
    for i in range(lo, hi):
        if not p["tag"][i].startswith(("VB", "MD")) or p["tag"][i] == "VBG":
            continue
        if p["dep"][i] in ("relcl", "acl", "amod", "compound") and lo <= p["head"][i] < hi:
            continue
        if r["tokens"][off + i][:1].isupper():
            continue  # title case: a headline or a work's title ("Look What God Gave Her")
        if any(p["head"][k] == i and p["dep"][k] == "mark" and r["tokens"][off + k].lower() == "with"
               for k in range(lo, hi)):
            continue  # absolute construction ("with the JIT enabled")
        if any(p["head"][k] == i and p["dep"][k] in ("nsubj", "nsubjpass", "expl")
               for k in range(lo, hi) if k != i):
            return True
    return False


def is_vp(r: dict, a: int, b: int) -> bool:
    tok = r["tokens"]
    off, tags = sent_tags(r, a)
    t = tags[a - off:b - off]
    w = tok[a:b]
    share = load_tagger().verb_share if GUARD else (lambda _w: 1.0)
    i = 0
    while i < len(t) - 1 and t[i] == "RB":
        i += 1  # skip leading adverbs ("easily navigate ...")
    t, w = t[i:], w[i:]
    nxt = t[1] if len(t) > 1 else ""
    sentence_start = a + i in {x[0] for x in r["sentence_spans"]}
    if not (w[0][:1].islower() or sentence_start and len(t) > 1 and t[0] == "VB" and share(w[0]) >= 0.5):
        return False
    if t[0] in FINITE and (share(w[0]) >= 0.5 or nxt in AFTER_PAST and share(w[0]) >= 0.2
                           or t[0] == "VB" and nxt in ("DT", "PRP$", "PRP") and share(w[0]) >= 0.05):
        return True
    if t[0] in ("VBD", "VBN") and (nxt in AFTER_PAST or t[0] == "VBD" and nxt == "CD") and share(w[0]) >= 0.5:
        return True
    if t[0] not in ("DT", "NN", "NNS", "PRP"):
        return False
    for k in range(1, len(t)):
        if t[k - 1] in ("WDT", "WP", "IN", "TO"):
            return False  # a relative or prepositional clause inside a noun phrase
        if t[k] in ("VBZ", "VBD", "VBP", "MD") and w[k][:1].islower() and share(w[k]) >= 0.5:
            return True
    return False


ROLE_WORDS = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "you", "your", "yours",
              "user", "assistant", "speaker", "narrator", "system"}


def bad_role_mention(r: dict, k: int, m: tuple[int, int]) -> bool:
    """A speaker role marked on a word that is neither a pronoun nor the role ("Who", "Okay", "Papa")."""
    return r["names"][k].lower() in ROLES and not any(x.lower() in ROLE_WORDS for x in r["tokens"][m[0]:m[1]])


VALUE_RELS = ("count", "value", "quantity", "population", "number", "amount", "property", "size", "rate",
              "price", "cost", "age", "duration")


def is_count(name: str) -> bool:
    nt = name.replace(",", "").replace(".", "").split()
    if not nt or not all(x.isdigit() for x in nt):
        return False
    return not (len(nt) == 1 and len(nt[0]) == 4 and 1000 <= int(nt[0]) <= 2100)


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
    for k, m in zip((c["h"], c["t"]), closest(r, c)):
        name, ms = r["names"][k], r["entities"][k]
        nt = name.split()
        if name.lower() in ROLES:
            if bad_role_mention(r, k, m):
                out.append("role")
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
        if ms and all(is_vp(r, a, b) for a, b in ms):
            out.append("vp")
        if _spacy is not None and ms and all(is_clause(r, a, b) for a, b in ms):
            out.append("clause")
        if is_count(name) and not any(v in c["rel"].lower() for v in VALUE_RELS):
            out.append("count")
        mw = set().union(*(words(" ".join(tok[a:b])) for a, b in ms)) if ms else set()
        if words(name) and not (words(name) & mw):
            out.append("mismatch")
    return sorted(set(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--answers", default="data/gold-pilot/hand-checks-1-answers.jsonl")
    ap.add_argument("--tagger", choices=["ewt", "spacy"], default="ewt")
    ap.add_argument("--guard", action="store_true", help="keep the EWT verb-share guard with spaCy tags")
    a = ap.parse_args()
    recs = json.loads(Path(a.src).read_text())["records"]
    if a.tagger == "spacy":
        use_spacy(recs, a.guard)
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

"""W5t: workplace conversations built from templates, no API, labels exact by construction.

    uv run python -m v6.bizconv_tpl build [--n 6000]        # -> data/v6-corpus/bizconv_tpl.json (verifier records)
    uv run python -m v6.bizconv_tpl show --n 20             # conversations to read
    uv run python -m v6.bizconv_tpl merge                   # verifier_v3full.json + these -> verifier_v3biz.json

For the gaps M5 found (v6/eval/m5_bizconv.py, reports/m5-training-data-audit.md): a speaker's own workplace facts,
cessation and past ("no longer", "stopped", "left", "used to"), "might" / "could" (hypothetical), plans, wishes,
reports of others' facts, questions about others, elliptical answers, and business sentences; with the four
relations the verifier never trained (manager, lives in, uses product, customer of).

Held out from M5: every name pool (people, organizations, products, cities, roles) is disjoint from M5's, no
template here equals or contains an M5 template once names are slots (checked at build), and every record is
in the train split. M5 and the natural pilot conversations (v6/bizconv_gen.py) stay the tests.

Records are ``verifier.py``'s: participants (user, assistant) first as entities, then the mentions; candidates
``h, t, rel, y`` with y in VERDICTS_K, the gold facts first, then hard negatives (the reversed pair of an
asymmetric relation, a role or a team phrase as the head of an employer fact, the company as the head of a
speaker's location), then ``_record_k``'s free negatives. Relation names vary over two or three names per
relation (bizconv_gen.MENU), with the schema's distractors.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

from .bizconv_gen import FIRST, LAST, MENU, PLACES, ROLES, STEMS
from .config import DATA_DIR
from .eval import m5_bizconv as m5
from .kg_short import ORG_SUFFIX, PRODUCT_NOUN
from .windows import tokenize

OUT = DATA_DIR / "v6-corpus" / "bizconv_tpl.json"
SEED = 29
K = {"supported": 0, "not_supported": 1, "negated": 2, "hypothetical": 3, "planned": 4, "desired": 5,
     "questioned": 6, "reported": 7}

# (key, verdict, template); slots: {org} {org2} {per} {per2} {city} {prod} {role} {chief}; the fact's head is the
# user unless the template's head slot says otherwise (third element of HEAD); "@" marks the user's turn text,
# "?" an assistant question before it (elliptical answers)
T = [
    # employer
    ("employer", "supported", "I've been at {org} for about three years now."),
    ("employer", "supported", "I'm with {org}, on the operations side."),
    ("employer", "supported", "These days I work at {org}."),
    ("employer", "supported", "I do the scheduling at {org}."),
    ("employer", "supported", "? Where are you working at the moment? @ At {org}."),
    ("employer", "supported", "? Which organisation should I put on the badge? @ {org}, please."),
    ("employer", "supported", "? And your employer? @ {org}."),
    ("employer", "negated", "I'm not at {org} anymore."),
    ("employer", "negated", "I used to work at {org}, but that was a while ago."),
    ("employer", "negated", "I quit {org} back in March."),
    ("employer", "negated", "I left {org} last year."),
    ("employer", "negated", "Just so you know, I don't work at {org}."),
    ("employer", "negated", "? Are you still at {org}? @ No, I left them in the summer."),
    ("employer", "planned", "I start at {org} on the first of the month."),
    ("employer", "planned", "I've accepted an offer from {org}; I begin in two weeks."),
    ("employer", "hypothetical", "I could end up at {org} if the interviews go well."),
    ("employer", "hypothetical", "I may take the job at {org}, I haven't decided."),
    ("employer", "desired", "I'd really like to work at {org} someday."),
    ("employer", "desired", "Honestly, I'm hoping to get hired by {org}."),
    # role
    ("role", "supported", "I'm the {role} here."),
    ("role", "supported", "I work as a {role}."),
    ("role", "supported", "? What's your role on the team? @ {role}."),
    ("role", "negated", "I'm not a {role} anymore, I moved teams."),
    ("role", "planned", "I'm being promoted to {role} in January."),
    ("role", "desired", "I'd love to move into a {role} position."),
    # employer + role in one turn (both facts)
    ("employer+role", "supported", "I'm a {role} with {org}."),
    ("employer+role", "supported", "I work at {org} as their {role}."),
    # manager
    ("manager", "supported", "I report to {per}."),
    ("manager", "supported", "{per} is my boss."),
    ("manager", "supported", "My line manager is {per}."),
    ("manager", "supported", "I answer to {per} on the finance team."),
    ("manager", "supported", "? Who signs off on your leave? @ {per}, my manager."),
    ("manager", "supported", "? Who's your supervisor? @ {per}."),
    ("manager", "negated", "I don't report to {per} anymore."),
    ("manager", "negated", "{per} isn't my manager, that changed last quarter."),
    ("manager", "planned", "From next week I'll be reporting to {per}."),
    ("manager", "hypothetical", "I might end up reporting to {per} after the reorg."),
    ("manager", "desired", "I'd prefer to report to {per}."),
    # work location
    ("work location", "supported", "I'm based in our {city} office."),
    ("work location", "supported", "I work from {city}."),
    ("work location", "supported", "? Which office are you in? @ {city}."),
    ("work location", "negated", "I don't work out of {city} anymore."),
    ("work location", "planned", "I'm transferring to {city} in the spring."),
    ("work location", "hypothetical", "I could be moved to the {city} site next year."),
    # lives in
    ("lives in", "supported", "I'm living in {city} these days."),
    ("lives in", "supported", "My home is in {city}."),
    ("lives in", "supported", "? Where are you located? @ {city}."),
    ("lives in", "negated", "I don't live in {city} anymore."),
    ("lives in", "negated", "I moved away from {city} last year."),
    ("lives in", "planned", "We're relocating to {city} in August."),
    ("lives in", "hypothetical", "I may relocate to {city} if the job works out."),
    ("lives in", "hypothetical", "We could move to {city} at some point."),
    ("lives in", "desired", "I'd love to live in {city} one day."),
    # uses product
    ("uses product", "supported", "Our team runs everything through {prod}."),
    ("uses product", "supported", "I do my reporting in {prod}."),
    ("uses product", "supported", "? What do you use for tickets? @ {prod}."),
    ("uses product", "negated", "We dropped {prod} last quarter."),
    ("uses product", "negated", "I quit using {prod}, it was too slow."),
    ("uses product", "negated", "We don't use {prod} anymore."),
    ("uses product", "negated", "We moved off {prod} in the autumn."),
    ("uses product", "planned", "We're switching to {prod} next month."),
    ("uses product", "hypothetical", "We might try {prod} for the expense reports."),
    ("uses product", "desired", "I wish we used {prod} instead."),
    # colleague facts (third person heads)
    ("p:employer", "supported", "My colleague {per} is at {org} now."),
    ("p:employer", "reported", "{per2} mentioned that {per} works at {org}."),
    ("p:employer", "reported", "Apparently {per} has joined {org}."),
    ("p:employer", "negated", "{per} left {org} a few months ago."),
    ("p:employer", "questioned", "Does {per} still work at {org}?"),
    ("p:role", "reported", "I heard {per} is the new {role}."),
    ("p:role", "questioned", "Is {per} still the {role}?"),
    ("p:lives in", "reported", "{per2} says {per} lives in {city} now."),
    ("p:work location", "questioned", "Is {per} working out of {city} these days?"),
    ("p:manager", "reported", "According to {per2}, {per} reports to {per2}."),
    # business sentences
    ("o:headquarters", "supported", "{org}'s main office is in {city}."),
    ("o:headquarters", "supported", "{org} runs its business from {city}."),
    ("o:headquarters", "negated", "{org} isn't based in {city} anymore, they moved."),
    ("o:headquarters", "reported", "I read that {org} is based in {city}."),
    ("o:headquarters", "planned", "{org} is moving its headquarters to {city} next year."),
    ("o:chief", "supported", "{per} runs {org} as its {chief}."),
    ("o:chief", "supported", "{org}'s {chief} is {per}."),
    ("o:customer of", "supported", "{org} gets its payroll services from {org2}."),
    ("o:customer of", "supported", "{org} is one of {org2}'s clients."),
    ("o:customer of", "negated", "{org} stopped buying from {org2} this year."),
    ("o:customer of", "planned", "{org} will start buying from {org2} in the new year."),
    ("o:acquired by", "supported", "{org2} bought {org} last spring."),
    ("o:acquired by", "supported", "{org} is owned by {org2} since the merger."),
    ("o:acquired by", "hypothetical", "{org2} might buy {org}."),
    ("o:acquired by", "reported", "Rumour has it {org2} acquired {org}."),
    ("o:acquired by", "negated", "{org} was never bought by {org2}; that deal fell through."),
    ("o:founded by", "supported", "{per} started {org} in a garage."),
    ("o:founded by", "supported", "{org} was set up by {per}."),
    ("o:founded by", "questioned", "Did {per} found {org}?"),
]
CHIEFS = ["managing director", "chief people officer", "general manager", "president", "co-founder"]
ASSIST_REPLY = ["Thanks, got it. What would you like to do next?", "Okay. How can I help with that?",
                "Understood. Shall I start the draft?", "Sure. Anything else before I begin?",
                "Noted. Do you want me to send it now?", "Thanks. Which format do you need?"]
TASKS = ["Can you help me write an out-of-office message?", "Could you tidy up my meeting notes?",
         "I need a quick summary for my team.", "Can you draft a reply to this email?",
         "Help me fill in this travel form, please.", "Can you set up a reminder for Friday?", ""]

# M5's templates with names as slots, to keep every template here different from them
_SLOT = re.compile(r"\{[a-z0-9]+\}")


def bank_extra(bank: dict) -> dict:
    """Bank-style entries for this set's relation names the label bank lacks (manager, lives in, uses product, ...):
    the verifier reads a relation's description from the bank in training and from its export's meta at run time,
    so both take these. Names already in the bank keep the bank's text."""
    out = {}
    for names, _, _ in MENU.values():
        for n, d in names:
            if n not in bank:
                out[n] = {"name": n, "description": d}
    return out


def m5_templates() -> set[str]:
    out = set()
    for _, _, _, body, _ in m5.PATTERNS:
        for u in ([body] if isinstance(body, str) else [u for _, u in body]):
            out.add(_SLOT.sub("{}", u).lower())
    return out


def check_disjoint() -> list[str]:
    m = m5_templates()
    bad = []
    for _, _, tpl in T:
        for part in tpl.replace("?", "@").split("@"):
            p = _SLOT.sub("{}", part.strip()).lower()
            if re.fullmatch(r"\{\}[.!]?", p):     # a bare answer ("{org}."): the question before it differs
                continue
            if p and any(p == x or (len(x) > 12 and x in p) or (len(p) > 12 and p in x) for x in m):
                bad.append(part.strip())
    return bad


def _names(rng: random.Random) -> dict:
    org = lambda: (f"{rng.choice(STEMS)}{rng.choice(STEMS).lower()} {rng.choice(ORG_SUFFIX)}" if rng.random() < 0.5
                   else f"{rng.choice(STEMS)} {rng.choice(ORG_SUFFIX)}")
    o1, o2 = org(), org()
    while o2 == o1:
        o2 = org()
    p1, p2 = f"{rng.choice(FIRST)} {rng.choice(LAST)}", f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    while p2.split()[0] == p1.split()[0]:
        p2 = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    return {"org": o1, "org2": o2, "per": p1, "per2": p2, "city": rng.choice(PLACES),
            "prod": f"{rng.choice(STEMS)} {rng.choice(PRODUCT_NOUN)}", "role": rng.choice(ROLES),
            "chief": rng.choice(CHIEFS)}


# a template's facts: (head slot, menu key, tail slot); "user" is the speaker
FACTS = {
    "employer": [("user", "employer", "org")], "role": [("user", "role", "role")],
    "employer+role": [("user", "employer", "org"), ("user", "role", "role")],
    "manager": [("user", "manager", "per")], "work location": [("user", "work location", "city")],
    "lives in": [("user", "lives in", "city")], "uses product": [("user", "uses product", "prod")],
    "p:employer": [("per", "employer", "org")], "p:role": [("per", "role", "role")],
    "p:lives in": [("per", "lives in", "city")], "p:work location": [("per", "work location", "city")],
    "p:manager": [("per", "manager", "per2")],
    "o:headquarters": [("org", "headquarters", "city")],
    "o:chief": [("per", "employer", "org"), ("per", "role", "chief")],
    "o:customer of": [("org", "customer of", "org2")], "o:acquired by": [("org", "acquired by", "org2")],
    "o:founded by": [("org", "founded by", "per")],
}


def _find(tokens: list[str], phrase: str, start: int = 0) -> tuple[int, int] | None:
    p = tokenize(phrase)
    for i in range(start, len(tokens) - len(p) + 1):
        if tokens[i:i + len(p)] == p:
            return i, i + len(p)
    return None


def build_one(i: int, rng: random.Random) -> dict | None:
    picks = [rng.choice(T)]
    if rng.random() < 0.45:                  # a second fact in the same conversation, another relation
        second = rng.choice(T)
        if second[0] != picks[0][0] and "?" not in second[2] and "?" not in picks[0][2]:
            picks.append(second)
    nm = _names(rng)
    turns = []
    user_parts = []
    for key, verdict, tpl in picks:
        text = tpl.format(**nm)
        if "?" in text and "@" in text:
            q, a = text.split("@")
            turns.append(("assistant", q.replace("?", "", 1).strip()))
            turns.append(("user", a.strip()))
        else:
            user_parts.append(text)
    if user_parts:
        task = rng.choice(TASKS)
        u = " ".join(user_parts + ([task] if task else []))
        if rng.random() < 0.25:
            turns.insert(0, ("assistant", rng.choice(["Hi! What can I do for you today?", "Hello, how can I help?"])))
        turns.append(("user", u))
    turns.append(("assistant", rng.choice(ASSIST_REPLY)))
    # tokens, one span per turn
    tokens, spans, speakers = [], [], []
    for who, u in turns:
        tk = tokenize(u)
        spans.append([len(tokens), len(tokens) + len(tk)]); tokens += tk; speakers.append(who)
    # schema: each fact's relation under one of its names, plus distractors
    keys = [k for key, _, _ in picks for _, k, _ in FACTS[key]]
    rel = {k: rng.choice(MENU[k][0]) for k in dict.fromkeys(keys)}
    for k in rng.sample([k for k in MENU if k not in rel], rng.choice([1, 2])):
        rel[k] = rng.choice(MENU[k][0])
    schema = [{"name": n, "description": d} for n, d in rel.values()]
    rng.shuffle(schema)
    # entities: participants (one mention per turn start), then each slot's first mention in a user turn
    parts = ["user", "assistant"]
    ents = [[[s, s + 1] for (s, e), who in zip(spans, speakers) if who == p] for p in parts]
    names = list(parts)
    slot_ent = {"user": 0}
    user_spans = [(s, e) for (s, e), who in zip(spans, speakers) if who == "user"]

    def ent_of(slot: str) -> int | None:
        if slot in slot_ent:
            return slot_ent[slot]
        for s, e in user_spans:
            m = _find(tokens[:e], nm[slot], s)
            if m:
                slot_ent[slot] = len(ents); ents.append([list(m)]); names.append(nm[slot])
                return slot_ent[slot]
        return None
    cands, gold = [], set()
    for key, verdict, _ in picks:
        for h, k, t in FACTS[key]:
            hi, ti = ent_of(h), ent_of(t)
            if hi is None or ti is None:
                return None
            # a colleague's manager reported "according to per2": the speaker reports, the per2 tail stays
            cands.append({"h": hi, "t": ti, "rel": rel[k][0], "y": K[verdict], "src": "w5t"})
            gold.add((hi, rel[k][0], ti))
    # hard negatives: reversed asymmetric pairs; a role as an employer head; the company as a speaker's location head
    hard = []
    for c in list(cands):
        if (c["t"], c["rel"], c["h"]) not in gold and c["t"] != 0:
            hard.append({"h": c["t"], "t": c["h"], "rel": c["rel"], "y": K["not_supported"], "src": "w5t:reversed"})
    if "role" in slot_ent and "org" in slot_ent and "employer" in rel:
        hard.append({"h": slot_ent["role"], "t": slot_ent["org"], "rel": rel["employer"][0], "y": K["not_supported"],
                     "src": "w5t:role-head"})
    for k in ("work location", "lives in"):
        if k in rel and "org" in slot_ent and "city" in slot_ent:
            hard.append({"h": slot_ent["org"], "t": slot_ent["city"], "rel": rel[k][0], "y": K["not_supported"],
                         "src": "w5t:org-head"})
    from .train.verifier import _record_k
    row = {"id": f"w5t:{i:06d}", "tokens": tokens, "sentence_spans": spans, "speakers": speakers,
           "relations": [r["name"] for r in schema],
           "payload": {"participants": parts, "entities": [{"spans": ms} for ms in ents[len(parts):]]}}
    r = _record_k(row, cands + hard, "train", "w5t", rng, neg=True)
    if r is None:
        return None
    seen, keep = set(), []
    for x in r["cands"]:                      # one label per candidate (the free negatives repeat a reversed pair)
        k = (x["h"], x["rel"], x["t"], json.dumps(x.get("swap")))
        if k not in seen:
            seen.add(k); keep.append(x)
    r["cands"] = keep
    r.update({"schema": schema, "schema_names": [x["name"] for x in schema], "turns": turns,
              "templates": [p[2] for p in picks]})
    return r


def build(n: int) -> int:
    bad = check_disjoint()
    if bad:
        raise SystemExit(f"templates overlapping M5: {bad}")
    rng = random.Random(SEED)
    recs, c = [], Counter()
    i = 0
    while len(recs) < n:
        r = build_one(i, rng)
        i += 1
        if r is None:
            c["dropped (a mention not found)"] += 1; continue
        recs.append(r)
        for x in r["cands"]:
            c[f"{x['src'].split(':')[0] if x['src'].startswith('neg') else x['src']} {list(K)[x['y']]}"] += 1
    OUT.write_text(json.dumps({"records": recs}))
    print(f"{len(recs)} records -> {OUT}")
    for k in sorted(c):
        print(f"  {k}: {c[k]:,}")
    return 0


def show(n: int) -> int:
    recs = json.loads(OUT.read_text())["records"]
    for r in recs[:n]:
        print(f"--- {r['id']}  schema: {[s['name'] for s in r['schema']]}")
        for who, u in r["turns"]:
            print(f"  [{who}] {u}")
        for x in r["cands"]:
            print(f"    {r['names'][x['h']]} | {x['rel']} | {r['names'][x['t']] if 'swap' not in x else '(cut)'}"
                  f" -> {list(K)[x['y']]}  ({x['src']})")
    return 0


def merge() -> int:
    """verifier_v3full.json's records, then these (appended: the teachers' soft targets are keyed by record index)."""
    src = DATA_DIR / "v6-corpus" / "verifier_v3full.json"
    d = json.loads(src.read_text())
    n0 = len(d["records"])
    new = json.loads(OUT.read_text())["records"]
    for r in new:
        r.pop("schema", None); r.pop("turns", None); r.pop("templates", None)
    d["records"] = d["records"] + new
    dst = DATA_DIR / "v6-corpus" / "verifier_v3biz.json"
    dst.write_text(json.dumps(d))
    print(f"{n0:,} + {len(new):,} records -> {dst}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["build", "show", "merge"])
    ap.add_argument("--n", type=int, default=6000)
    a = ap.parse_args()
    return {"build": lambda: build(a.n), "show": lambda: show(a.n), "merge": merge}[a.cmd]()


if __name__ == "__main__":
    raise SystemExit(main())

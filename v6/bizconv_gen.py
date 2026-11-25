"""W5: workplace conversations written to order, for the gaps M5 found (v6/eval/m5_bizconv.py).

    uv run python -m v6.bizconv_gen dry --n 200                    # no API: requests, name pools, overlap check
    uv run python -m v6.bizconv_gen run --n 200                    # pilot: generate, both judges, keep rule
    uv run python -m v6.bizconv_gen show --n 15                    # kept and dropped conversations to read

What M5 and its audit (reports/m5-training-data-audit.md) found missing: a speaker's own workplace facts (employer,
role, manager, work and home location, products used), cessation and past ("no longer", "stopped using", "left"),
"might" (hypothetical), plans, reports of someone else's facts, elliptical answers ("Which company?" "X."), and
business sentences (headquarters, chief roles, customer, acquisition, founder), and four relations the verifier was
never trained on (manager, lives in, uses product, customer of).

- **Requests**: ten conversations per call. Each has a plan: two or three relations from a business menu (each
  relation under one of several names with its definition, so no one name is learned), the kind of each target
  fact (asserted, negated, planned, hypothetical, desired, questioned, reported), a form (statement, answer to the
  assistant's question, correction, a colleague's fact, a business sentence inside the user's turn), names to use,
  and one or two relations of the schema that must stay empty.
- **Names** come from kg_short's pools less every name, product and city M5 uses, and roles from a list disjoint
  from M5's, so M5 stays a held-out test; any conversation sharing an 8-word sequence with an M5 item is dropped.
- **Checks**: every listed fact's mentions must be in the text (a speaker head is "user" or "assistant"); then
  GPT-6 and DeepSeek judge every fact with the c3k prompt (verdict and hedge kind). A fact is kept when both
  verdicts match what the generator intended (positive asserted = supported, negative = negated, positive with
  another modality = hedged of that kind); a conversation is kept when all its facts are.
- **Output**: ``v6/runs/bizconv-gen/<tag>.json``, kept conversations as kg_short records (tokens, sentence spans,
  speakers, participants, schema, facts with polarity and modality) and the dropped ones with the reason.

Calls: n/10 generation calls (the teacher, sol61 by default) and n calls per judge.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter
from pathlib import Path

from .annotate.base import CacheStore
from .annotate.kg import KGAnnotator, KGItem
from .config import RUNS_DIR, load_annotators
from .kg_short import FIRST as KS_FIRST, LAST as KS_LAST, PLACES as KS_PLACES, PRODUCT_NOUN, STEM, ORG_SUFFIX
from .kg_teacher import CACHE
from .prompts import SYSTEM

OUT = RUNS_DIR / "bizconv-gen"
VERSION = "w5b"   # w5a: the pilot (relation wording and hedge commentary in the text)
PER_CALL = 10

# relation menu: key -> (names with definitions, head kind, tail kind)
MENU = {
    "employer": ([("employer", "the organization the head works for"),
                  ("works for", "the company or organization that employs the head"),
                  ("employed by", "the organization the head is employed by")], "speaker", "org"),
    "role": ([("position held", "the job title or role the head holds"),
              ("job title", "the head's job title"),
              ("role", "the role or position the head has at work")], "speaker", "role"),
    "manager": ([("manager", "the person the head reports to at work"),
                 ("reports to", "the person the head reports to"),
                 ("supervisor", "the head's direct supervisor or line manager")], "speaker", "person"),
    "work location": ([("work location", "the city where the head works"),
                       ("office location", "the city of the office the head works from")], "speaker", "city"),
    "lives in": ([("lives in", "the place where the head resides"),
                  ("home city", "the city the head lives in"),
                  ("residence", "the place where the head lives")], "speaker", "city"),
    "uses product": ([("uses product", "a software product or service the head uses"),
                      ("uses tool", "a tool or software the head or the head's team uses"),
                      ("subscribes to", "a service the head pays for or subscribes to")], "speaker", "product"),
    "colleague": ([("colleague of", "a person the head works with at the same organization"),
                   ("works with", "a person the head works alongside")], "speaker", "person"),
    "customer of": ([("customer of", "the head organization buys products or services from the tail organization"),
                     ("client of", "the organization the head buys from or is a client of"),
                     ("buys from", "the supplier the head organization buys from")], "org", "org"),
    "headquarters": ([("headquarters location", "the city where the head organization has its main office"),
                      ("headquartered in", "the city where the head organization is headquartered"),
                      ("based in", "the city where the head organization is based")], "org", "city"),
    "acquired by": ([("acquired by", "the organization that bought the head organization"),
                     ("parent company", "the organization that owns the head organization")], "org", "org"),
    "founded by": ([("founded by", "the person who started the head organization"),
                    ("founder", "the person who founded the head organization")], "org", "person"),
}
SPEAKER_KEYS = [k for k, v in MENU.items() if v[1] == "speaker"]
ORG_KEYS = [k for k, v in MENU.items() if v[1] == "org"]
KINDS = [("asserted", 0.30), ("negated", 0.20), ("reported", 0.14), ("planned", 0.10), ("hypothetical", 0.12),
         ("desired", 0.06), ("questioned", 0.08)]
KIND_TEXT = {
    "asserted": "stated plainly as true now",
    "negated": "stated as NOT true (e.g. no longer, stopped, left, never, not) - polarity negative",
    "reported": "relayed from someone else without the speaker vouching for it (X told me, apparently, according to)",
    "planned": "intended or scheduled for the future (joining next month, will move, starts using in May)",
    "hypothetical": "only possible or conditional (might, could, if, may)",
    "desired": "wished or wanted, not true (I'd love to, I want to, hoping to)",
    "questioned": "asked about, not stated (the user asks whether it is so)",
}
# kinds that read naturally for each relation (w5a's free choice wrote "I'd like X to be founded by Y")
ALLOWED = {"employer": None, "role": None, "manager": None, "work location": None, "lives in": None,
           "uses product": None,
           "colleague": {"asserted", "negated", "reported", "planned", "questioned"},
           "customer of": {"asserted", "negated", "reported", "planned", "hypothetical", "questioned"},
           "headquarters": {"asserted", "negated", "reported", "planned", "hypothetical", "questioned"},
           "acquired by": {"asserted", "negated", "reported", "planned", "hypothetical", "questioned"},
           "founded by": {"asserted", "negated", "reported", "questioned"}}
FORMS = ["a plain statement in the user's turn",
         "a remark in passing while the user asks for help with an everyday work task (an email, a form, a meeting)",
         "the user's short answer to the assistant's question (the answer may be just the name)",
         "a correction of something the assistant got wrong",
         "a fact about a named colleague of the user (the colleague, not the user, is the head)",
         "a business sentence inside the user's turn about their company or a partner",
         "two facts in one user turn"]
# M5's pools (v6/eval/m5_bizconv.py) are left out of every name pool here
from .eval import m5_bizconv as m5  # noqa: E402

_M5_WORDS = {w for x in m5.FIRST + m5.LAST + m5.ORG_A + m5.PRODUCTS + m5.CITIES for w in x.split()}
FIRST = [x for x in KS_FIRST if x not in _M5_WORDS]
LAST = [x for x in KS_LAST if x not in _M5_WORDS]
STEMS = [x for x in STEM if x not in _M5_WORDS]
PLACES = [x for x in KS_PLACES if x not in _M5_WORDS]
ROLES = ["marketing manager", "UX designer", "financial controller", "customer success manager", "warehouse supervisor",
         "legal counsel", "IT support specialist", "brand strategist", "payroll administrator", "quality engineer",
         "solutions architect", "office manager", "research scientist", "supply chain planner", "HR business partner",
         "content editor", "backend developer", "field technician", "category buyer", "compliance officer",
         "vice president of sales", "chief marketing officer", "team lead", "intern", "consultant"]
assert not set(ROLES) & set(m5.ROLES + m5.CHIEFS)

SYSTEM["kgconv"] = (
    "You write short, realistic workplace conversations between a user and an AI assistant, for training an "
    "information-extraction model. For each requested conversation you get relations (each with a definition), the "
    "kind of each fact to state, a form, names to use, and relations that must NOT be stated. Write 2-5 turns, "
    "natural and varied (chat style, contractions, typos are fine occasionally), then list the facts.\n"
    "- State each requested fact in the requested kind only. A negated fact says it is not so; a hedged fact "
    "(hypothetical, planned, desired, questioned, reported) never asserts it.\n"
    "- Do not state anything for the forbidden relations.\n"
    "- The assistant only asks or acknowledges; facts come from the user's turns.\n"
    "- In the facts, the head is 'user' when the fact is about the user, or about the user's own team or company "
    "spoken of as 'we' or 'our' without naming it; otherwise the head and tail are mentions exactly as written. "
    "Head to tail as the definition reads.\n"
    "- List every fact the conversation states, hedged or negated ones included, for the listed (allowed) "
    "relations, with its polarity and modality, and nothing else.\n"
    "- Write the way people really type at work. Never use the relation's name or its definition's wording in the "
    "text (not 'works alongside', 'is employed by', 'headquartered in', 'job title is'); say it in everyday words "
    "('I'm on Dana's team', 'I do payroll at X', 'their main office is in Y').\n"
    "- Never explain the kind: no 'that's just a wish', 'I haven't verified that', 'only a possibility', 'that part "
    "is definite'. The wording alone carries it ('might', 'hoping to', 'we stopped using', 'Dana says', 'from "
    "next month').\n"
    "- The assistant's turns never restate or classify the user's facts; they ask a question or move the task on."
)


class ConvGen(KGAnnotator):
    layer = "kgconv"
    def build_messages(self, layer: str, item) -> list[dict]:
        return [{"role": "system", "content": SYSTEM["kgconv"]},
                {"role": "user", "content": item.layers["prompt"] + self._json_hint(layer)}]


def _kind(rng: random.Random) -> str:
    x, acc = rng.random(), 0.0
    for k, p in KINDS:
        acc += p
        if x < acc:
            return k
    return "asserted"


def _names(rng: random.Random) -> dict:
    org = lambda: f"{rng.choice(STEMS)}{rng.choice(STEMS).lower()} {rng.choice(ORG_SUFFIX)}" if rng.random() < 0.5 \
        else f"{rng.choice(STEMS)} {rng.choice(ORG_SUFFIX)}"
    return {"people": [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(2)], "orgs": [org(), org()],
            "product": f"{rng.choice(STEMS)} {rng.choice(PRODUCT_NOUN)}", "cities": rng.sample(PLACES, 2),
            "role": rng.choice(ROLES)}


def plans(n: int, start: int = 0) -> list[dict]:
    out = []
    for i in range(start, start + n):
        rng = random.Random(f"w5:{i}")
        form = rng.choice(FORMS)
        keys = rng.sample(ORG_KEYS if "business sentence" in form else SPEAKER_KEYS, 1)
        if "two facts" in form or rng.random() < 0.4:
            keys += rng.sample([k for k in SPEAKER_KEYS + ORG_KEYS if k not in keys], 1)
        rels = []
        for k in keys:
            nm, d = rng.choice(MENU[k][0])
            kind = _kind(rng)
            # a speaker asking about their own fact is unnatural: questioned goes to third-person facts
            while (ALLOWED[k] and kind not in ALLOWED[k]) or (kind == "questioned" and MENU[k][1] == "speaker"
                                                               and "colleague" not in form):
                kind = _kind(rng)
            rels.append({"key": k, "name": nm, "description": d, "kind": kind})
        empty = []
        for k in rng.sample([k for k in MENU if k not in keys], rng.choice([1, 2])):
            nm, d = rng.choice(MENU[k][0])
            empty.append({"key": k, "name": nm, "description": d})
        out.append({"i": i, "form": form, "relations": rels, "empty": empty, "names": _names(rng)})
    return out


def prompt_of(batch: list[dict]) -> str:
    lines = [f"Write {len(batch)} conversations, in this order."]
    for j, p in enumerate(batch):
        lines += ["", f"Conversation {j + 1}: form: {p['form']}.", "Relations to state (head -> tail):"]
        for r in p["relations"]:
            lines.append(f"- {r['name']}: {r['description']} -- kind: {r['kind']} ({KIND_TEXT[r['kind']]})")
        lines.append("Relations that must NOT be stated: " + "; ".join(f"{r['name']} ({r['description']})"
                                                                       for r in p["empty"]))
        nm = p["names"]
        lines.append(f"Names to use where needed: people {', '.join(nm['people'])}; organizations "
                     f"{', '.join(nm['orgs'])}; product {nm['product']}; cities {', '.join(nm['cities'])}; "
                     f"role {nm['role']}.")
    return "\n".join(lines)


def requests(n: int, start: int = 0) -> tuple[list[KGItem], list[dict]]:
    ps = plans(n, start)
    reqs = []
    for b in range(0, n, PER_CALL):
        batch = ps[b:b + PER_CALL]
        reqs.append(KGItem(id=f"w5:{VERSION}:{batch[0]['i']:06d}-{batch[-1]['i']:06d}", tokens=[], sentence_spans=[],
                           speakers=None, participants=[], types=[], relations=[], domain="bizconv",
                           layers={"prompt": prompt_of(batch), "plans": batch}))
    return reqs, ps


def _grams(words: list[str], n: int = 8) -> set:
    return {" ".join(words[i:i + n]).lower() for i in range(len(words) - n + 1)}


def m5_grams() -> set:
    g = set()
    for it in json.loads(m5.DATA.read_text())["items"]:
        texts = [it["text"]] if "text" in it else [u for _, u in it["turns"]]
        for t in texts:
            g |= _grams(t.split())
    return g


def _contains(text: str, mention: str) -> bool:
    return mention.lower() in text.lower()


import re as _re
META = _re.compile(r"that's (just |only )?(a wish|a possibility|definite|settled|certain)|i haven'?t (verified|checked|"
                   r"confirmed)|just passing (that|it) along|not a current|only a possibility|unverified|unconfirmed|"
                   r"(keep|mark|note) (it|that|this|those|the \w+) (as )?(separate|conditional|attributed|open|tentative|"
                   r"a preference|a wish|unconfirmed)", _re.I)


def _echo(rec: dict) -> bool:
    """A multi-word relation name, or a one-word one other than common verbs, written into the text."""
    text = " ".join(t["text"] for t in rec["turns"]).lower()
    return any(len(r["name"].split()) > 1 and r["name"] in text for r in rec["relations"])


def record(p: dict, conv: dict) -> tuple[dict | None, str]:
    """A generated conversation as a kg_short-style record: one sentence span per turn (a turn may hold several
    sentences; the judge and the trainer read speakers by span), the plan's schema, the listed facts."""
    from .windows import tokenize
    turns = conv["turns"]
    if not (2 <= len(turns) <= 6) or not any(t["speaker"] == "user" for t in turns):
        return None, "turns"
    tokens, spans, speakers = [], [], []
    for t in turns:
        tk = tokenize(t["text"])
        if not tk:
            return None, "empty turn"
        spans.append([len(tokens), len(tokens) + len(tk)]); tokens += tk; speakers.append(t["speaker"])
    user_text = " ".join(t["text"] for t in turns if t["speaker"] == "user")
    allowed = {r["name"]: r for r in p["relations"]}
    facts = []
    for f in conv["facts"]:
        if f["relation"] not in allowed:
            return None, "fact outside the allowed relations"
        for side in ("head", "tail"):
            m = f[side]
            if m not in ("user", "assistant") and not _contains(user_text, m):
                return None, f"{side} not in the user's turns"
        facts.append(f)
    if not facts:
        return None, "no facts"
    if META.search(" ".join(t["text"] for t in turns)):
        return None, "hedge commentary"
    schema = [{"name": r["name"], "description": r["description"]} for r in p["relations"] + p["empty"]]
    random.Random(f"o:{p['i']}").shuffle(schema)
    return {"id": f"w5:{p['i']:06d}", "tokens": tokens, "sentence_spans": spans, "speakers": speakers,
            "participants": ["user", "assistant"], "relations": schema, "form": p["form"],
            "plan": [{"name": r["name"], "key": r["key"], "kind": r["kind"]} for r in p["relations"]],
            "facts": facts, "turns": turns}, ""


def judge_prompt(rec: dict) -> str:
    defs = {r["name"]: r["description"] for r in rec["relations"]}
    lines = ["Passage:"]
    for j, (s, e) in enumerate(rec["sentence_spans"]):
        lines.append(f"{j + 1}\t[{rec['speakers'][j]}] {' '.join(rec['tokens'][s:e])}")
    lines += ["", "Facts:"]
    for n, f in enumerate(rec["facts"]):
        lines.append(f"{n}\t[{f['head']}] {f['relation']} [{f['tail']}]  ({f['relation']}: {defs.get(f['relation'], '')})")
    return "\n".join(lines)


def expected_verdict(f: dict) -> str:
    if f["polarity"] == "negative":
        return "negated"
    return "supported" if f["modality"] == "asserted" else f"hedged:{f['modality']}"


async def _run(ann, items, tag):
    from .kg_judge import _run as run
    return await run(ann, items, tag)


def dry(n: int) -> int:
    reqs, ps = requests(n)
    print(f"{len(ps)} conversations in {len(reqs)} generation calls; judge calls {len(ps)} x 2")
    print("pools:", len(FIRST), "first,", len(LAST), "last,", len(STEMS), "org stems,", len(PLACES), "cities,",
          len(ROLES), "roles")
    print(Counter(r["kind"] for p in ps for r in p["relations"]))
    print(Counter(r["key"] for p in ps for r in p["relations"]))
    print(Counter(p["form"] for p in ps))
    print("\n" + reqs[0].layers["prompt"][:2500])
    return 0


def run(n: int, annotator: str, judges: list[str], start: int = 0, tag: str = "pilot") -> int:
    from .kg_judge import CandJudge
    reqs, ps = requests(n, start)
    spec = load_annotators([annotator])[annotator]
    gen = asyncio.run(_run(ConvGen(spec, CacheStore(CACHE, VERSION)), reqs, f"w5-gen-{tag}"))
    gram = m5_grams()
    recs, drop = [], Counter()
    for q in reqs:
        r = gen.get(q.id)
        batch = q.layers["plans"]
        if r is None or not r.ok:
            drop["generation failed"] += len(batch); continue
        convs = r.payload
        for j, p in enumerate(batch):
            if j >= len(convs):
                drop["missing conversation"] += 1; continue
            rec, why = record(p, convs[j])
            if rec is None:
                drop[why] += 1; continue
            if _echo(rec):
                drop["relation name in the text"] += 1; continue
            if _grams(" ".join(t["text"] for t in rec["turns"]).split()) & gram:
                drop["8-gram overlap with M5"] += 1; continue
            recs.append(rec)
    print(f"generated {len(ps)}; records {len(recs)}; dropped {dict(drop)}", flush=True)
    verdicts = {}
    for jn in judges:
        ann = CandJudge(load_annotators([jn])[jn], CacheStore(CACHE, "c3k"))
        ann.prompt, ann.layer = "kgcand3k", "kgcandk"
        items = []
        for rec in recs:
            q = KGItem(id=f"{rec['id']}:w5j:{VERSION}", tokens=rec["tokens"], sentence_spans=rec["sentence_spans"],
                       speakers=rec["speakers"], participants=rec["participants"], types=[], relations=rec["relations"],
                       domain="bizconv")
            q.layers = {"judge_prompt": judge_prompt(rec)}
            items.append(q)
        res = asyncio.run(_run(ann, items, f"w5-{jn}-{tag}"))
        verdicts[jn] = {rec["id"]: (res.get(f"{rec['id']}:w5j:{VERSION}").payload
                                    if res.get(f"{rec['id']}:w5j:{VERSION}") is not None
                                    and res.get(f"{rec['id']}:w5j:{VERSION}").ok else None) for rec in recs}
    kept, dropped = [], []
    per = Counter()
    for rec in recs:
        ok_all = True
        for n_, f in enumerate(rec["facts"]):
            want = expected_verdict(f)
            got = {jn: (verdicts[jn][rec["id"]] or {}).get(n_) for jn in judges}
            f["verdicts"] = got
            agree = all(v == want for v in got.values())
            kind = f["modality"] if f["polarity"] == "positive" else "negated"
            per[(kind, "facts")] += 1; per[(kind, "kept")] += agree
            for jn, v in got.items():
                per[(kind, f"{jn} agrees")] += v == want
            ok_all &= agree
        (kept if ok_all else dropped).append(rec)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps({"kept": kept, "dropped": dropped, "generation_drops": dict(drop)}, indent=1))
    print(f"kept {len(kept)} of {len(recs)} conversations ({sum(len(r['facts']) for r in kept)} facts)")
    print("| kind | facts | " + " | ".join(f"{j} agrees" for j in judges) + " | both (kept) |")
    print("|---|---|" + "---|" * (len(judges) + 1))
    for kind in [k for k, _ in KINDS]:
        nf = per[(kind, "facts")]
        if nf:
            print(f"| {kind} | {nf} | " + " | ".join(f"{per[(kind, f'{j} agrees')] / nf:.2f}" for j in judges)
                  + f" | {per[(kind, 'kept')] / nf:.2f} |")
    return 0


def show(n: int, tag: str = "pilot") -> int:
    d = json.loads((OUT / f"{tag}.json").read_text())
    for which in ("kept", "dropped"):
        print(f"===== {which}")
        for rec in d[which][:n]:
            print(f"--- {rec['id']} ({rec['form']})")
            for t in rec["turns"]:
                print(f"  [{t['speaker']}] {t['text']}")
            for f in rec["facts"]:
                print(f"    {f['head']} | {f['relation']} | {f['tail']} | {f['polarity']} {f['modality']}  {f.get('verdicts')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["dry", "run", "show"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--annotator", default="sol61")
    ap.add_argument("--judges", default="astra,deepseek")
    ap.add_argument("--tag", default="pilot")
    a = ap.parse_args()
    if a.cmd == "dry":
        return dry(a.n)
    if a.cmd == "run":
        return run(a.n, a.annotator, a.judges.split(","), a.start, a.tag)
    return show(a.n, a.tag)


if __name__ == "__main__":
    raise SystemExit(main())

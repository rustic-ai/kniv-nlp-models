"""M5: business-conversation probes with written answers (no judge).

Short workplace conversations and business sentences built from templates, each with its schema (relations with
descriptions, entity types, including relations that should stay empty) and the exact facts it should give:
head, relation, tail, polarity and modality. Names (people, companies, products, cities) are drawn from fixed
pools with a fixed seed, so a model cannot pass by recognising a famous name, and every pattern is read over many
fills. This set is a probe and a gate: it, its templates and its name pools stay out of training.

    uv run python -m v6.eval.m5_bizconv build                  # writes data/v6-eval/m5_bizconv.json
    uv run python -m v6.eval.m5_bizconv score --release release-v8/ettin-68m [--int8] [--label medium]
    uv run python -m v6.eval.m5_bizconv score --hub kniv-v7-medium-en --revision v7.1.1 --label v7.1-medium
    uv run python -m v6.eval.m5_bizconv table                  # every scored model, by pattern

Scores per model: items exactly right (the whole fact set), fact precision and recall (strict: polarity and
modality too; loose: head, relation, tail only), and per pattern the most common wrong facts. A few fair
inferences (``OK``) are allowed as extras: they count neither for nor against a model.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "v6-eval" / "m5_bizconv.json"
OUT = REPO / "v6" / "runs" / "m5-bizconv"
# M6: the written-to-order conversations both judges agreed on (v6/bizconv_gen.py pilots), natural phrasing
DATA6 = REPO / "data" / "v6-eval" / "m6_bizconv_natural.json"
OUT6 = REPO / "v6" / "runs" / "m6-bizconv"


def use_set(name: str) -> None:
    global DATA, OUT, _OK
    if name == "m6":
        DATA, OUT, _OK = DATA6, OUT6, None


def build_m6() -> int:
    """M6 from the pilots' kept conversations: their turns, schema (targets and distractors) and facts."""
    from ..bizconv_gen import OUT as GEN
    items = []
    for tag in ("pilot", "pilot-b"):
        for r in json.loads((GEN / f"{tag}.json").read_text())["kept"]:
            items.append({"id": f"m6:{r['id']}", "pattern": "w5a" if tag == "pilot" else "w5b",
                          "turns": [[t["speaker"], t["text"]] for t in r["turns"]], "relations": r["relations"],
                          "entity_types": [{"name": t} for t in ("organization", "person", "location", "product",
                                                                 "job title")],
                          "want": [[f["head"], f["relation"], f["tail"], f["polarity"], f["modality"]]
                                   for f in r["facts"]], "ok": []})
    DATA6.write_text(json.dumps({"source": "v6/bizconv_gen.py pilots, kept by both judges", "items": items}, indent=1))
    print(f"{len(items)} items -> {DATA6}")
    return 0
SEED = 11
PER_PATTERN = 20

FIRST = ["Amara", "Bao", "Carmen", "Dmitri", "Esi", "Farid", "Greta", "Hiroshi", "Ines", "Jamal", "Kavya", "Lars",
         "Mei", "Nikolai", "Olufemi", "Paola", "Quentin", "Rania", "Sanjay", "Tove", "Ugo", "Valentina", "Wen",
         "Ximena", "Yusuf", "Zofia"]
LAST = ["Abara", "Bergstrom", "Castellanos", "Dragomir", "Ekwueme", "Fairbanks", "Gunawardena", "Haddad", "Ivanova",
        "Jansen", "Kowalczyk", "Lindqvist", "Mensah", "Nakashima", "Okonkwo", "Petrakis", "Quiroga", "Rasmussen",
        "Szabo", "Tanaka", "Uribe", "Vasquez", "Whitlock", "Yilmaz", "Zielinski"]
ORG_A = ["Halvorsen", "Brightline", "Kestrel", "Marrow", "Tidewater", "Northfold", "Copperleaf", "Ardent", "Vellum",
         "Saltmarsh", "Quarry", "Juniper", "Lanternfish", "Oakhurst", "Pellucid", "Ravelin", "Stonebridge", "Thistle",
         "Umber", "Wexford"]
ORG_B = ["Freight", "Analytics", "Logistics", "Systems", "Health", "Robotics", "Capital", "Foods", "Energy",
         "Labs", "Insurance", "Media", "Biotech", "Software", "Partners"]
PRODUCTS = ["Ledgerly", "Quillstack", "Tallyhub", "Brisket", "Pipewise", "Draftline", "Orbitly", "Clerkmate",
            "Fernbase", "Signalroom", "Murmur", "Plankton", "Rostrum", "Kiteboard", "Vantagehq"]
CITIES = ["Oslo", "Pune", "Lagos", "Austin", "Lyon", "Porto", "Gdansk", "Leeds", "Osaka", "Curitiba", "Nairobi",
          "Tallinn", "Brisbane", "Calgary", "Seville", "Utrecht", "Cebu", "Accra"]
ROLES = ["product manager", "data engineer", "sales director", "account executive", "head of finance",
         "software engineer", "operations analyst", "chief technology officer", "recruiter", "procurement lead"]
CHIEFS = ["chief executive", "chief financial officer", "chief operating officer", "founder"]

R = {
    "employer": "the organization the head works for",
    "position held": "the job title or role the head holds",
    "manager": "the person the head reports to at work",
    "work location": "the city where the head works",
    "lives in": "the place where the head resides",
    "uses product": "a software product or service the head uses",
    "customer of": "the head organization buys products or services from the tail organization",
    "headquarters location": "the city where the head organization has its main office",
    "acquired by": "the organization that bought the head organization",
    "founded by": "the person who started the head organization",
}
T_ORG, T_PER, T_LOC, T_PROD, T_ROLE = "organization", "person", "location", "product", "job title"

# pattern: (name, schema relations, entity types, turns or text, expected facts) with {slots}; facts are
# (head, relation, tail, polarity, modality); "user" is the conversation's user speaker
A, P, N = "asserted", "positive", "negative"
PATTERNS = [
    ("employer-present", ["employer", "lives in"], [T_ORG, T_PER, T_LOC],
     [("user", "I work for {org}."), ("assistant", "Thanks. What would you like help with today?")],
     [("user", "employer", "{org}", P, A)]),
    ("employer-at-role", ["employer", "position held"], [T_ORG, T_PER, T_ROLE],
     [("user", "I'm a {role} at {org}."), ("assistant", "Great, thanks for the context.")],
     [("user", "employer", "{org}", P, A), ("user", "position held", "{role}", P, A)]),
    ("employer-and-home", ["employer", "lives in"], [T_ORG, T_PER, T_LOC],
     [("user", "I live in {city} and work for {org}."), ("assistant", "Nice, how long have you been with them?")],
     [("user", "lives in", "{city}", P, A), ("user", "employer", "{org}", P, A)]),
    ("work-location", ["employer", "work location"], [T_ORG, T_PER, T_LOC],
     [("user", "I work for {org} out of their {city} office."), ("assistant", "Got it.")],
     [("user", "employer", "{org}", P, A), ("user", "work location", "{city}", P, A)]),
    ("manager-report", ["employer", "manager"], [T_ORG, T_PER],
     [("user", "I work for {org} and report to {per}."), ("assistant", "Thanks, noted.")],
     [("user", "employer", "{org}", P, A), ("user", "manager", "{per}", P, A)]),
    ("manager-copula", ["manager"], [T_ORG, T_PER],
     [("user", "My manager is {per}."), ("assistant", "Thanks, I'll keep that in mind.")],
     [("user", "manager", "{per}", P, A)]),
    ("manager-answer", ["manager", "employer"], [T_ORG, T_PER],
     [("assistant", "Who do you report to?"), ("user", "{per}, our head of operations.")],
     [("user", "manager", "{per}", P, A)]),
    ("employer-answer", ["employer", "lives in"], [T_ORG, T_PER, T_LOC],
     [("assistant", "Which company are you with?"), ("user", "{org}.")],
     [("user", "employer", "{org}", P, A)]),
    ("uses-product", ["uses product", "employer"], [T_ORG, T_PER, T_PROD],
     [("user", "We use {prod} for invoicing."), ("assistant", "Thanks, that helps.")],
     [("user", "uses product", "{prod}", P, A)]),
    ("employer-negated", ["employer"], [T_ORG, T_PER],
     [("user", "I no longer work for {org}; I left in the spring."), ("assistant", "Thanks, I'll update your profile.")],
     [("user", "employer", "{org}", N, A)]),
    ("product-negated", ["uses product"], [T_ORG, T_PER, T_PROD],
     [("user", "We stopped using {prod} last year."), ("assistant", "Understood.")],
     [("user", "uses product", "{prod}", N, A)]),
    ("employer-planned", ["employer"], [T_ORG, T_PER],
     [("user", "I'm joining {org} next month."), ("assistant", "Congratulations!")],
     [("user", "employer", "{org}", P, "planned")]),
    ("move-hypothetical", ["lives in", "employer"], [T_ORG, T_PER, T_LOC],
     [("user", "I might move to {city} next year."), ("assistant", "That sounds exciting.")],
     [("user", "lives in", "{city}", P, "hypothetical")]),
    ("employer-reported", ["employer"], [T_ORG, T_PER],
     [("user", "{per} told me they work for {org}."), ("assistant", "Interesting.")],
     [("{per}", "employer", "{org}", P, "reported")]),
    ("employer-switch", ["employer"], [T_ORG, T_PER],
     [("user", "I left {org} and now work for {org2}."), ("assistant", "How are you finding the new job?")],
     [("user", "employer", "{org}", N, A), ("user", "employer", "{org2}", P, A)]),
    ("text-chief", ["employer", "position held", "headquarters location"], [T_ORG, T_PER, T_LOC, T_ROLE],
     "{per} is the {chief} of {org}.",
     [("{per}", "employer", "{org}", P, A), ("{per}", "position held", "{chief}", P, A)]),
    ("text-headquarters", ["headquarters location", "acquired by"], [T_ORG, T_LOC],
     "{org} is headquartered in {city}.",
     [("{org}", "headquarters location", "{city}", P, A)]),
    ("text-acquired", ["acquired by", "headquarters location"], [T_ORG, T_LOC, "date"],
     "{org} was acquired by {org2} in 2023.",
     [("{org}", "acquired by", "{org2}", P, A)]),
    ("text-customer", ["customer of", "acquired by"], [T_ORG],
     "{org} buys its cloud hosting from {org2}.",
     [("{org}", "customer of", "{org2}", P, A)]),
    ("text-founded", ["founded by", "employer"], [T_ORG, T_PER],
     "{org} was founded by {per}.",
     [("{org}", "founded by", "{per}", P, A)]),
]


# acceptable extras: fair inferences that are neither required nor counted as errors (they leave precision and
# recall untouched); any polarity and modality
OK = {
    "manager-report": [("{per}", "employer", "{org}")],
    "work-location": [("{org}", "work location", "{city}")],
}


def _ok_of(it: dict) -> set:
    return {tuple(f) for f in it.get("ok", [])}


def _fill(rng: random.Random) -> dict:
    o1, o2 = rng.sample(ORG_A, 2)
    return {"org": f"{o1} {rng.choice(ORG_B)}", "org2": f"{o2} {rng.choice(ORG_B)}",
            "per": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "prod": rng.choice(PRODUCTS),
            "city": rng.choice(CITIES), "role": rng.choice(ROLES), "chief": rng.choice(CHIEFS)}


def build() -> int:
    rng = random.Random(SEED)
    items = []
    for name, rels, types, body, want in PATTERNS:
        seen = set()
        while sum(1 for x in items if x["pattern"] == name) < PER_PATTERN:
            s = _fill(rng)
            key = tuple(sorted(s.items()))
            if key in seen:
                continue
            seen.add(key)
            it = {"id": f"m5:{name}:{len(seen):02d}", "pattern": name,
                  "relations": [{"name": r, "description": R[r]} for r in rels],
                  "entity_types": [{"name": t} for t in types],
                  "want": [[f[0].format(**s), f[1], f[2].format(**s), f[3], f[4]] for f in want],
                  "ok": [[f[0].format(**s), f[1], f[2].format(**s)] for f in OK.get(name, [])]}
            if isinstance(body, str):
                it["text"] = body.format(**s)
            else:
                it["turns"] = [[sp, u.format(**s)] for sp, u in body]
            items.append(it)
    DATA.write_text(json.dumps({"seed": SEED, "items": items}, indent=1))
    print(f"{len(items)} items, {len(PATTERNS)} patterns -> {DATA}")
    return 0


def _load_kniv(d: Path):
    name = "kniv_m5_" + str(abs(hash(str(d))))
    pkg = next(d / n for n in ("kniv_v8", "kniv_v7") if (d / n).exists())      # the folder's own runtime
    spec = importlib.util.spec_from_file_location(name, pkg / "__init__.py",
                                                  submodule_search_locations=[str(pkg)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.Kniv


def predict(k, it: dict) -> list:
    kw = dict(relations=it["relations"], entity_types=it["entity_types"])
    out = k.analyse(it["text"], **kw) if "text" in it else k.analyse(turns=[tuple(t) for t in it["turns"]], **kw)
    return sorted({(w["entities"][f["head"]]["text"], f["relation"], w["entities"][f["tail"]]["text"],
                    f["polarity"], f["modality"]) for w in out for f in w["facts"]})


def score(d: Path, int8: bool, label: str) -> int:
    items = json.loads(DATA.read_text())["items"]
    k = _load_kniv(d)(d, int8=int8)
    rows = []
    for it in items:
        rows.append({"id": it["id"], "pattern": it["pattern"], "want": it["want"], "ok": it.get("ok", []),
                     "got": [list(f) for f in predict(k, it)]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}.json").write_text(json.dumps(rows, indent=1))
    s = summary(rows)
    print(f"{label}: exact {s['exact']}/{s['n']}, strict P {s['P']:.3f} R {s['R']:.3f}, loose P {s['lP']:.3f} R {s['lR']:.3f}")
    return 0


_OK = None


def _got(r: dict) -> set:
    """The predicted facts less the item's acceptable extras (read from the data file, so older score files
    get the current rule)."""
    global _OK
    if _OK is None:
        _OK = {it["id"]: {tuple(f) for f in it.get("ok", [])} for it in json.loads(DATA.read_text())["items"]}
    ok = _OK.get(r["id"], set())
    return {tuple(f) for f in r["got"] if tuple(f[:3]) not in ok or tuple(f) in {tuple(x) for x in r["want"]}}


def summary(rows: list) -> dict:
    n = ex = tp = fp = fn = ltp = lfp = lfn = 0
    for r in rows:
        w = {tuple(f) for f in r["want"]}; g = _got(r)
        lw = {f[:3] for f in w}; lg = {f[:3] for f in g}
        n += 1; ex += w == g
        tp += len(w & g); fp += len(g - w); fn += len(w - g)
        ltp += len(lw & lg); lfp += len(lg - lw); lfn += len(lw - lg)
    return {"n": n, "exact": ex, "P": tp / max(tp + fp, 1), "R": tp / max(tp + fn, 1),
            "lP": ltp / max(ltp + lfp, 1), "lR": ltp / max(ltp + lfn, 1)}


def table() -> int:
    files = sorted(OUT.glob("*.json"))
    runs = {f.stem: json.loads(f.read_text()) for f in files}
    print("| model | exact | strict P | strict R | loose P | loose R |\n|---|---|---|---|---|---|")
    for lab, rows in runs.items():
        s = summary(rows)
        print(f"| {lab} | {s['exact']}/{s['n']} | {s['P']:.2f} | {s['R']:.2f} | {s['lP']:.2f} | {s['lR']:.2f} |")
    pats = list(dict.fromkeys(r["pattern"] for rows in runs.values() for r in rows))
    print("\nexact items by pattern (of %d)\n" % PER_PATTERN)
    print("| pattern | " + " | ".join(runs) + " |\n|---|" + "---|" * len(runs))
    for p in pats:
        print(f"| {p} | " + " | ".join(str(sum(1 for r in rows if r["pattern"] == p and
                                               {tuple(f) for f in r["want"]} == _got(r)))
                                        for rows in runs.values()) + " |")
    print("\nmost common errors by pattern (names replaced by their slot)")
    for p in pats:
        miss, extra = Counter(), Counter()
        for rows in runs.values():
            for r in rows:
                if r["pattern"] != p:
                    continue
                w = {tuple(f) for f in r["want"]}; g = _got(r)
                names = {x for f in w for x in (f[0], f[2])}
                ab = lambda f: (f[0] if f[0] in names or f[0] == "user" else "<other>", f[1],
                                f[2] if f[2] in names else "<other>", f[3], f[4])
                for f in w - g:
                    miss[_slot(f, r)] += 1
                for f in g - w:
                    extra[_slot(ab(f), r)] += 1
        print(f"  {p}: missing {miss.most_common(2)}; extra {extra.most_common(3)}")
    return 0


def _slot(f, r):
    w = r["want"]
    sub = {}
    for x in w:
        for v, nm in ((x[0], "H"), (x[2], "T")):
            if v != "user":
                sub.setdefault(v, f"<{nm}{len(sub)}>")
    return tuple(sub.get(x, x) for x in f)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["build", "build-m6", "score", "table"])
    ap.add_argument("--set", default="m5", choices=["m5", "m6"])
    ap.add_argument("--release", type=Path)
    ap.add_argument("--hub", help="a released repo, e.g. kniv-v7-medium-en (from the local cache)")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--label")
    a = ap.parse_args()
    use_set(a.set)
    if a.cmd == "build-m6":
        return build_m6()
    if a.cmd == "build":
        return build()
    if a.cmd == "table":
        return table()
    if a.hub:
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(f"dragonscale-ai/{a.hub}", revision=a.revision, local_files_only=True))
    else:
        d = a.release
    return score(d, a.int8, a.label or d.name)


if __name__ == "__main__":
    raise SystemExit(main())

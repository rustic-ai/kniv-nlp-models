"""A shared extraction suite for comparing kniv with other span / relation
extractors on the same rows and the same scorer (internal comparisons).

    uv run python -m v6.eval.ie_suite predict --model kniv:RUN[+ver=VER][+route=RUN] --sets conll04,crossre,docred,fewrel,ood7
    uv run python -m v6.eval.ie_suite score --models A,B [--sets ...]

Relations, end to end (entities predicted from the set's type names, then
relations from its relation names; label names only, no descriptions):
CoNLL04 test; CrossRE test (6 domains); DocRED dev (documents, multi-mention
entities; ``--docred-limit``). FewRel validation as a pair task: the two
entities are given, the relation is chosen among the 16 validation relations
(``--fewrel-per-rel`` sentences each).

A predicted triple is correct when its relation matches a gold triple's and
its head and tail texts each equal (case-insensitive, whitespace-normalised)
a mention of that gold triple's head and tail; each gold triple matches once.
Micro precision, recall and F1 per set, CrossRE micro over its 6 domains,
and 95% intervals by bootstrap over documents.

NER (OOD-7): CrossNER AI, literature, music, politics, science (test) and
MIT movie and restaurant (test), entity micro-F1 on exact span and type,
type names as the only input; the mean of 7 as vela3-fast reports it.

Predictions are stored per model and set under ``OUT`` so a model is run
once and scored against any other.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import DATA_DIR, RUNS_DIR

OUT = RUNS_DIR / "ie-suite"
SETS = ("conll04", "crossre", "docred", "fewrel", "ood7")
norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
label_name = lambda s: s.replace("_", " ").replace("-", " ").strip().lower()


# ── loaders: one item per document ──────────────────────────────────────
def _item(iid, tokens, sent_spans, ents, facts, rels, types, group=""):
    return {"id": iid, "group": group, "tokens": tokens, "sentence_spans": sent_spans,
            "entities": ents, "facts": facts, "relations": [{"name": r, "description": ""} for r in rels],
            "types": types}


def load_conll04(limit=None):
    from . import heldout_zs as hz
    out = []
    for it in hz.load_conll04(limit):
        rels = [r["name"] for r in it["relations"]]
        out.append(_item("conll04-" + it["id"], it["tokens"], it["sentence_spans"], it["entities"], it["facts"],
                         rels, [t["name"] if isinstance(t, dict) else t for t in it["types"]], "conll04"))
    return out


def load_crossre():
    out = []
    for dom in ("ai", "literature", "music", "news", "politics", "science"):
        rows = [json.loads(l) for l in (DATA_DIR / "crossre" / f"{dom}-test.json").open()]
        types = sorted({label_name(t) for r in rows for *_, t in r["ner"]})
        rels = sorted({label_name(x[4]) for r in rows for x in r["relations"]})
        for r in rows:
            spans = [(s, e + 1, label_name(t)) for s, e, t in r["ner"]]
            idx = {(s, e): k for k, (s, e, _) in enumerate(spans)}
            ents = [{"type": t, "spans": [[s, e]]} for s, e, t in spans]
            facts = []
            for x in r["relations"]:
                h, t = idx.get((x[0], x[1] + 1)), idx.get((x[2], x[3] + 1))
                if h is not None and t is not None:
                    facts.append({"head": h, "tail": t, "relation": label_name(x[4])})
            out.append(_item(r["doc_key"], r["sentence"], [[0, len(r["sentence"])]], ents, facts, rels, types, "crossre-" + dom))
    return out


def load_docred(limit=None):
    rel_info = json.loads((DATA_DIR / "re-docred" / "rel_info.json").read_text())
    docs = json.load(gzip.open(DATA_DIR / "docred-orig" / "data" / "dev.json.gz"))
    TYPES = {"PER": "person", "ORG": "organization", "LOC": "location", "TIME": "time", "NUM": "number",
             "MISC": "miscellaneous"}
    rels = sorted({label_name(v) for v in rel_info.values()})
    out = []
    for d in docs[:limit]:
        tokens, sp, off = [], [], []
        for s in d["sents"]:
            off.append(len(tokens)); sp.append([len(tokens), len(tokens) + len(s)]); tokens += s
        ents = []
        for v in d["vertexSet"]:
            ty = max({m["type"] for m in v}, key=[m["type"] for m in v].count)
            ents.append({"type": TYPES.get(ty, "miscellaneous"),
                         "spans": [[off[m["sent_id"]] + m["pos"][0], off[m["sent_id"]] + m["pos"][1]] for m in v]})
        facts = [{"head": l["h"], "tail": l["t"], "relation": label_name(rel_info[l["r"]])} for l in d["labels"]]
        out.append(_item("docred-" + d["title"], tokens, sp, ents, facts, rels, sorted(set(TYPES.values())), "docred"))
    return out


def load_fewrel(per_rel=100, seed=13):
    data = json.loads((DATA_DIR / "fewrel" / "val_wiki.json").read_text())
    names = json.loads((DATA_DIR / "fewrel" / "pid2name.json").read_text())
    rels = sorted(label_name(names[p][0]) for p in data)
    rng = random.Random(seed)
    out = []
    for p, rows in sorted(data.items()):
        for k, r in enumerate(rng.sample(rows, min(per_rel, len(rows)))):
            pos = lambda e: [[q[0], q[-1] + 1] for q in e[2]]
            ents = [{"type": "entity", "spans": pos(r["h"])}, {"type": "entity", "spans": pos(r["t"])}]
            out.append(_item(f"fewrel-{p}-{k}", r["tokens"], [[0, len(r["tokens"])]], ents,
                             [{"head": 0, "tail": 1, "relation": label_name(names[p][0])}], rels, ["entity"], "fewrel"))
    return out


def load_ood7():
    from ..train import span_eval as S
    out = []
    for d in S.DOMAINS:
        for k, it in enumerate(S.load_crossner(d)):
            types = sorted({t for x in S.load_crossner(d) for t, _, _ in x["spans"]}) if k == 0 else out[-1]["types"]
            out.append({"id": f"crossner-{d}-{k}", "group": f"crossner-{d}", "tokens": it["tokens"],
                        "gold_spans": [(s, e, t) for t, s, e in it["spans"]], "types": types})
    for name, sub in (("mit-movie", "movie"), ("mit-restaurant", "restaurant")):
        lab = {v: k for k, v in json.loads((DATA_DIR / "mit" / sub / "dataset" / "label.json").read_text()).items()}
        rows = [json.loads(l) for l in (DATA_DIR / "mit" / sub / "dataset" / "test.json").open()]
        types = sorted({label_name(lab[t][2:]) for r in rows for t in r["tags"] if lab[t] != "O"})
        for k, r in enumerate(rows):
            spans, cur = [], None
            for i, t in enumerate(r["tags"]):
                tag = lab[t]
                if tag.startswith("B-") or tag == "O" or (cur and label_name(tag[2:]) != cur[2]):
                    if cur:
                        spans.append(tuple(cur)); cur = None
                if tag.startswith("B-") or (tag.startswith("I-") and cur is None):
                    cur = [i, i + 1, label_name(tag[2:])]
                elif tag.startswith("I-") and cur:
                    cur[1] = i + 1
            if cur:
                spans.append(tuple(cur))
            out.append({"id": f"{name}-{k}", "group": name, "tokens": r["tokens"], "gold_spans": spans, "types": types})
    return out


def load(name, a):
    if name == "conll04":
        return load_conll04()
    if name == "crossre":
        return load_crossre()
    if name == "docred":
        return load_docred(a.docred_limit)
    if name == "fewrel":
        return load_fewrel(a.fewrel_per_rel)
    return load_ood7()


# ── kniv ────────────────────────────────────────────────────────────────
class Kniv:
    def __init__(self, spec: str):
        import os
        parts = spec.split("+")
        self.run = parts[0]
        opts = dict(p.split("=", 1) for p in parts[1:])
        if opts.get("route"):
            os.environ["KNIV_UNSEEN_FROM"] = opts["route"]
        from ..infer import Extractor
        self.ex = Extractor(self.run)
        if opts.get("ver"):
            self.ex.use_verifier(opts["ver"], threshold=0.6)
            self.ex.ver_on = True

    def relations(self, it, gold_entities: bool):
        w = {"tokens": it["tokens"], "sentence_spans": [list(x) for x in it["sentence_spans"]]}
        types = [{"name": t} for t in it["types"]]
        if gold_entities:
            ents = [{"type": e["type"], "mentions": [tuple(m) for m in e["spans"]]} for e in it["entities"]]
        else:
            ents = self.ex._entities(w, types)
        nodes, facts = self.ex._relations(w, ents, list(it["relations"]), self.ex.top)
        return [(nodes[f["head"]].get("text", ""), f["relation"], nodes[f["tail"]].get("text", "")) for f in facts]

    def spans(self, it):
        w = {"tokens": it["tokens"], "sentence_spans": [[0, len(it["tokens"])]]}
        ents = self.ex._entities(w, [{"name": t} for t in it["types"]])
        return sorted({(a, b, e["type"]) for e in ents for a, b in e["mentions"]})


def model_of(spec):
    kind, name = spec.split(":", 1)
    if kind == "kniv":
        return Kniv(name)
    if kind == "vela":
        from .ie_vela import Vela
        return Vela(name)
    raise SystemExit(f"unknown model kind {kind}")


def tag(spec):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", spec)


def predict(a) -> int:
    import time
    m = model_of(a.model)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in a.sets.split(","):
        items = load(s, a)
        t0, preds = time.time(), {}
        for k, it in enumerate(items):
            preds[it["id"]] = m.spans(it) if s == "ood7" else m.relations(it, gold_entities=(s == "fewrel"))
            if (k + 1) % 100 == 0:
                print(f"{a.model} {s}: {k + 1}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
        (OUT / f"{tag(a.model)}-{s}.pkl").write_bytes(pickle.dumps(preds))
        print(f"{a.model} {s}: {len(items)} items in {time.time() - t0:.0f}s", flush=True)
    return 0


# ── scoring ─────────────────────────────────────────────────────────────
def rel_counts(it, pred):
    gold = []
    for f in it["facts"]:
        ms = lambda e: {norm(" ".join(it["tokens"][a:b])) for a, b in it["entities"][e]["spans"]}
        gold.append((ms(f["head"]), f["relation"], ms(f["tail"])))
    used, tp, seen = set(), 0, set()
    for h, r, t in pred:
        k = (norm(h), r, norm(t))
        if k in seen:
            continue
        seen.add(k)
        for j, (gh, gr, gt) in enumerate(gold):
            if j not in used and gr == r and k[0] in gh and k[2] in gt:
                used.add(j); tp += 1
                break
    return tp, len(seen), len(gold)


def span_counts(it, pred):
    g = {(a, b, t) for a, b, t in it["gold_spans"]}
    p = set(pred)
    return len(p & g), len(p), len(g)


def f1(c):
    tp, p, g = c
    pr, rc = tp / max(p, 1), tp / max(g, 1)
    return 2 * pr * rc / max(pr + rc, 1e-12), pr, rc


def score(a) -> int:
    specs = a.models.split(",")
    for s in a.sets.split(","):
        items = load(s, a)
        P = {m: pickle.loads((OUT / f"{tag(m)}-{s}.pkl").read_bytes()) for m in specs
             if (OUT / f"{tag(m)}-{s}.pkl").exists()}
        groups = sorted({it["group"] for it in items})
        print(f"## {s} ({len(items)} items)")
        for m, pr in P.items():
            fn = span_counts if s == "ood7" else rel_counts
            C = {it["id"]: np.array(fn(it, pr.get(it["id"], [])), float) for it in items}
            by = {g: sum(C[it["id"]] for it in items if it["group"] == g) for g in groups}
            tot = sum(C.values())
            rng = np.random.default_rng(0)
            ids = list(C)
            boot = [f1(sum(C[ids[i]] for i in rng.integers(0, len(ids), len(ids))))[0] for _ in range(300)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            line = f"  {m}: micro F1 {100 * f1(tot)[0]:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] (P {100 * f1(tot)[1]:.1f} R {100 * f1(tot)[2]:.1f})"
            if len(groups) > 1:
                per = {g: 100 * f1(by[g])[0] for g in groups}
                line += " | " + " ".join(f"{g} {v:.1f}" for g, v in per.items())
                if s == "ood7":
                    line += f" | mean of 7 {np.mean(list(per.values())):.1f}"
            print(line)
    return 0


def export(a) -> int:
    """Each set's items as JSON lines (tokens, types, relation names, given entities for FewRel) for a model
    run outside this environment (vela3-fast needs its own transformers); ``load-preds`` reads its answers back."""
    d = Path(a.dir); d.mkdir(parents=True, exist_ok=True)
    for s in a.sets.split(","):
        with (d / f"{s}.jsonl").open("w") as fh:
            for it in load(s, a):
                x = {"id": it["id"], "tokens": it["tokens"], "types": it["types"]}
                if s != "ood7":
                    x["relations"] = [r["name"] for r in it["relations"]]
                if s == "fewrel":
                    x["given"] = [" ".join(it["tokens"][a_:b_]) for a_, b_ in (e["spans"][0] for e in it["entities"])]
                fh.write(json.dumps(x) + "\n")
        print(f"exported {s} -> {d / (s + '.jsonl')}")
    return 0


def load_preds(a) -> int:
    """``<dir>/<set>.preds.jsonl`` ({id, triples: [[head, relation, tail]]} or {id, spans: [[start, end, type]]})
    stored as model ``a.model``'s predictions."""
    OUT.mkdir(parents=True, exist_ok=True)
    for s in a.sets.split(","):
        p = Path(a.dir) / f"{s}.preds.jsonl"
        if not p.exists():
            continue
        preds = {}
        for l in p.open():
            x = json.loads(l)
            preds[x["id"]] = [tuple(t) for t in x.get("triples", x.get("spans", []))]
        (OUT / f"{tag(a.model)}-{s}.pkl").write_bytes(pickle.dumps(preds))
        print(f"{a.model} {s}: {len(preds)} items loaded")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("predict", "score", "export", "load-preds"):
        p = sub.add_parser(n)
        p.add_argument("--sets", default=",".join(SETS))
        p.add_argument("--docred-limit", type=int, default=300)
        p.add_argument("--fewrel-per-rel", type=int, default=100)
    sub.choices["predict"].add_argument("--model", required=True)
    sub.choices["score"].add_argument("--models", required=True)
    sub.choices["export"].add_argument("--dir", required=True)
    sub.choices["load-preds"].add_argument("--dir", required=True)
    sub.choices["load-preds"].add_argument("--model", required=True)
    a = ap.parse_args()
    return {"predict": predict, "score": score, "export": export, "load-preds": load_preds}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())

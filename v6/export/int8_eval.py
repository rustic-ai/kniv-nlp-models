"""What INT8 costs: the runtime with the fp32 and with the INT8 encoder
graphs, on the same dev items, scored against gold.

    uv run --extra export python -m v6.export.int8_eval --release release/ultrabert-380m

- UD English EWT dev (300 sentences): POS accuracy, LAS.
- Re-DocRED dev (100 documents, gold entities): relation micro-F1 over the
  96 relations, the release's calibrated offsets.
- CrossNER politics test (300 sentences; the scorecard calibrates on it):
  exact-match span F1 from the span head.
- OntoNotes 5 test (2,000 sentences): NER span F1.
- PropBank EWT test, every predicate: end-to-end argument F1 (the model's
  own predicates; predicate, role and span must match).
- LitBank (400-word windows): coreference CoNLL F1, window-averaged.
  INT8 changes about 15% of the arguments SRL outputs (borderline ones), so
  agreement with fp32 is no proxy: these three are scored against gold.

Gate (docs/v7-release-plan.md): INT8 within 1 point of fp32 on each.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def ud(k, items):
    pos = las = n = 0
    for it in items:
        w = k.window({"tokens": it.tokens, "sentence_spans": [[0, len(it.tokens)]]}, [], None, True, 4)
        g = it.layers
        for x, p, h, r in zip(w["words"], g["pos"], g["dep"]["heads"], g["dep"]["rels"]):
            pos += x["pos"] == p
            las += x["head"] == h and x["deprel"] == r
            n += 1
    return {"pos": pos / n, "las": las / n}


def redocred(k, items, rels):
    tp = npred = ngold = 0
    for it in items:
        sp = [tuple(x) for x in it.layers["sentence_spans"]]
        ents = [{"type": e["type"], "mentions": [(a, b + 1) for a, b in e["mentions"]]}
                for e in it.entities]
        nodes, facts = k.relations({"sentence_speakers": []}, it.tokens, sp, ents, rels, k.top)
        # Nodes are the entities that reached the window, in order: map back.
        ment = {tuple(m): i for i, e in enumerate(ents) for m in e["mentions"]}
        gid = [ment[tuple(n["spans"][0])] for n in nodes]
        pred = {(gid[f["head"]], gid[f["tail"]], f["relation"]) for f in facts}
        gold = {tuple(x) for x in it.layers["rel"]}
        tp += len(pred & gold); npred += len(pred); ngold += len(gold)
    return {"rel_f1": 2 * tp / max(npred + ngold, 1)}


def crossner(k, items, types):
    from kniv_v7.runtime import align, decode_spans, span_candidates, type_text
    tp = npred = ngold = 0
    temb = k.label_emb([type_text({"name": t, "description": ""}) for t in types],
                       graph=getattr(k, "type_graph", "label"))     # the entity-type label path, as the runtime types
    for it in items:
        toks = it["tokens"]
        ids, first, W = align(toks, k.tok, k.meta["max_subwords"])
        first = np.asarray(first)
        sent = np.zeros(W, dtype=np.int64)
        x = {"input_ids": np.asarray([ids]), "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
             "first_subword": np.maximum(first, 0)[None], "word_end": __import__(
                 "kniv_v7.runtime", fromlist=["word_ends"]).word_ends(first, len(ids))[None],
             "word_mask": (first >= 0)[None], "sent_of_word": sent[None], "sent_ids": np.arange(1)}
        o = dict(zip(k.meta["graphs"]["plain"]["outputs"], k.run("plain", **x)))
        cands = span_candidates(sent, first >= 0)
        pred = set()
        if cands:
            lg = k.run("span", span_words=o["span_words"], start=np.asarray([s for s, _ in cands]),
                       end=np.asarray([e for _, e in cands]), type_emb=temb)[0]
            pred = {(s, e, types[t]) for s, e, t in decode_spans(lg, cands, k.span_offset)}
        gold = {(a, b, t) for t, a, b in it["spans"]}
        tp += len(pred & gold); npred += len(pred); ngold += len(gold)
    return {"span_f1": 2 * tp / max(npred + ngold, 1)}


def ner(k, items):
    from ..entities import bio_spans
    tp = npred = ngold = 0
    for it in items:
        w = k.window({"tokens": it.tokens, "sentence_spans": [[0, len(it.tokens)]]}, [], None, True, 4)
        ps, gs = {tuple(x) for x in w["ner"]}, set(bio_spans(it.layers["ner"]))
        tp += len(ps & gs); npred += len(ps); ngold += len(gs)
    return {"ner_f1": 2 * tp / max(npred + ngold, 1)}


def srl(k, rows):
    from ..entities import bio_spans
    tp = npred = ngold = 0
    for r in rows:
        w = k.window({"tokens": r["words"], "sentence_spans": [[0, len(r["words"])]]}, [], None, True, 4)
        ps = {(f["predicate"], *a) for f in w["srl"] for a in map(tuple, f["args"])}
        gs = {(f["predicate_idx"],) + x for f in r["frames"] for x in bio_spans(f["srl_tags"]) if x[0] != "V"}
        tp += len(ps & gs); npred += len(ps); ngold += len(gs)
    return {"srl_e2e_f1": 2 * tp / max(npred + ngold, 1)}


def litbank(k, items):
    from ..score.coref import conll_f1
    from ..train.gold_eval import _sentences
    sc = []
    for it in items:
        w = k.window({"tokens": it.tokens, "sentence_spans": [list(x) for x in _sentences(it.tokens)]},
                     [], None, True, 4)
        gold = it.layers["coref"]
        sc.append(conll_f1(gold, [[tuple(m) for m in c] for c in w["coref"]])["conll_f1"] if gold else 1.0)
    return {"coref_conll": sum(sc) / len(sc)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--docs", type=int, default=100)
    ap.add_argument("--variants", default="int8", help="graph suffixes to compare with fp32")
    args = ap.parse_args()
    sys.path.insert(0, str(args.release))
    from kniv_v7 import Kniv
    from ..gold.redocred import load_rel_items
    from ..gold.ud_ewt import load_ud_items
    from ..label_bank import load as load_bank
    from ..train.span_eval import load_crossner
    ud_items = load_ud_items("dev", limit=args.n)
    rd_items = load_rel_items("dev", limit=args.docs)
    rels = [r for r in load_bank()["relations"] if r["source"] == "redocred"]
    cn = load_crossner("politics")[:args.n]
    from ..gold.litbank import load_coref_items
    from ..gold.ner import load_ner_items
    from ..train.gold_eval import DATA_DIR
    ner_items = load_ner_items("ontonotes5", limit=args.n * 20 // 3)
    srl_rows = json.loads((DATA_DIR / "prepared" / "propbank-full" / "test.json").read_text())
    lit_items = load_coref_items()
    types = sorted({t for it in cn for t, _, _ in it["spans"]})
    res = {}
    sep = ";" if ";" in args.variants else ","     # ";": each variant a fallback chain ("q8e,int8,fp16")
    for v in ["fp32"] + args.variants.split(sep):
        k = Kniv(args.release, variant=None if v == "fp32" else v)
        r = {**ud(k, ud_items), **redocred(k, rd_items, rels), **crossner(k, cn, types),
             **ner(k, ner_items), **srl(k, srl_rows), **litbank(k, lit_items)}
        res[v] = {m: round(x, 4) for m, x in r.items()}
        print(v, res[v], flush=True)
    for v in args.variants.split(sep):
        res[f"drop_{v}"] = {m: round(res["fp32"][m] - res[v][m], 4) for m in res["fp32"]}
        res[f"pass_{v}"] = all(d <= 0.01 for d in res[f"drop_{v}"].values())
    print(json.dumps(res, indent=1))
    if args.n >= 300:
        (args.release / "onnx" / "int8_eval.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

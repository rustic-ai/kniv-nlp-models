"""Schema-free facts: how often an open fact's nearest known relation (by a
label encoder) is the relation of a judged true schema fact on the same
argument pair, on the 500 M1 texts. No judge calls: the open facts are the
ones judged true (``o_decode.labels``), the schema facts M1's judged pool.

    uv run python -m v6.eval.o_nearest --encoders pt:ettin-17m-s-v8f3t,onnx:DIR,... [--layers DIR --tag T]

An open fact (subject names S, object names O) matches a schema fact (head
mentions H, tail mentions T) when S meets H and O meets T, or S meets T and
O meets H (the relation's direction is not asked of the lookup); its gold
relations are every such fact's. Read among the text's own schema and among
the whole label bank: accuracy at 1 and 3, and how well the similarity
separates right from wrong (AUC).
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np

from kniv_v7.open_facts import decode
from kniv_v7.runtime import _predicate_text, label_text

from . import o_decode as O
from .m1_precision import POSITIVE, labels_path


DETS = {"a", "an", "the", "this", "that", "these", "those", "its", "their", "his", "her", "our", "my", "your"}
PRED_MODE = "phrase"


def pred_text(f: dict) -> str:
    """The text looked up for an open fact. ``phrase`` (the library's): the
    predicate, or a copula's / apposition's "is the chief executive of".
    ``noun``: a copula's or apposition's phrase without the copula and leading
    determiners ("chief executive of"). ``noun+class``: as ``noun``, and a bare
    noun (no preposition after it: "X is a string") read as "instance of"."""
    t = _predicate_text(f)
    if PRED_MODE == "phrase" or f["source"] not in ("cop", "appos") or not f["predicate"].get("phrase"):
        return t
    w = t.split()[1:]
    while w and w[0] in DETS:
        w = w[1:]
    if not w:
        return t
    if PRED_MODE == "noun+class" and w[-1] not in PREPS:
        return "instance of"
    return " ".join(w)


PREPS = {"of", "in", "at", "for", "to", "from", "on", "by", "with", "about", "into", "over", "under", "between", "among"}


def _names(x) -> set:
    return {m.lower() for m in (x["names"] or [x["text"]])}


def gold_set(win, judge: str, pool: str) -> list[dict]:
    """True open facts with the relations of the true schema facts on their pair."""
    OL = O.labels(judge)
    M = {t["id"]: t for t in json.loads(labels_path(pool, judge, "c3").read_text())["texts"] if t["judged"]}
    items = {it["id"]: it for it in pickle.loads(O.ITEMS.read_bytes())["items"]}
    out, seen = [], set()
    for w in win:
        if w["id"] not in M or w["id"] not in OL:
            continue
        schema = [(set(m.lower() for m in f["key"][0]), f["key"][1], set(m.lower() for m in f["key"][2]))
                  for f in M[w["id"]]["facts"] if f["verdict"] in POSITIVE]
        for f in decode(w):
            k = O.key(f["subject"]["text"], f["predicate"]["text"], f["object"]["text"])
            if not OL[w["id"]].get(k):
                continue
            S, Ob = _names(f["subject"]), _names(f["object"])
            gold = {r for h, r, t in schema if (S & h and Ob & t) or (S & t and Ob & h)}
            if gold and (w["id"], _predicate_text(f), tuple(sorted(gold))) not in seen:
                seen.add((w["id"], _predicate_text(f), tuple(sorted(gold))))
                out.append({"id": w["id"], "fact": f, "gold": gold, "schema": items[w["id"]]["relations"]})
    return out


class PT:
    """A training checkpoint's label encoder (the v8 student's own relation label path)."""
    def __init__(self, run: str, device: str):
        import torch
        from ..infer import Extractor
        self.torch, self.ex = torch, Extractor(run, device=device)

    def emb(self, texts):
        torch, ex = self.torch, self.ex
        out = []
        for i in range(0, len(texts), 64):
            enc = ex.tok(texts[i:i + 64], padding=True, truncation=True, max_length=48, return_tensors="pt")
            with torch.no_grad():
                out.append(ex.model.label_embeddings(enc["input_ids"].to(ex.device),
                                                     enc["attention_mask"].to(ex.device)).float().cpu().numpy())
        return np.concatenate(out)


class ONNX:
    """A released model directory's label graph (what ``Kniv.nearest_relations`` reads)."""
    def __init__(self, path: str):
        from kniv_v7.runtime import Kniv
        self.kn = Kniv(path)

    def emb(self, texts):
        return np.concatenate([self.kn.label_emb(texts[i:i + 64]) for i in range(0, len(texts), 64)])


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-6)


def score(enc, G, bank) -> dict:
    preds = unit(enc.emb([f"relation: {pred_text(g['fact'])}" for g in G]))
    res = {}
    for space in ("schema", "bank"):
        hit1 = hit3 = 0
        sims, right = [], []
        for g, p in zip(G, preds):
            rels = g["schema"] if space == "schema" else bank
            R = unit(enc.emb([label_text(r) for r in rels])) if space == "schema" else BANK_M[id(enc)]
            s = R @ p
            order = np.argsort(-s)
            top = [rels[j]["name"] for j in order[:3]]
            hit1 += top[0] in g["gold"]; hit3 += any(t in g["gold"] for t in top)
            sims.append(float(s[order[0]])); right.append(top[0] in g["gold"])
        n = len(G)
        y = np.array(right); o = np.array(sims).argsort().argsort() + 1
        n1, n0 = y.sum(), (~y).sum()
        auc = (o[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
        res[space] = {"n": n, "acc1": hit1 / n, "acc3": hit3 / n, "sim_auc": float(auc)}
    return res


BANK_M: dict = {}


def alias_test(enc, bank_full, trained: set) -> dict:
    """Each alias as an open fact's predicate ("relation: <alias>"): is its nearest bank
    relation its own? Split by relations the students' relation data trains (aliases were
    20% of their label texts in training) and the rest."""
    bank = [{"name": r["name"], "description": r.get("description")} for r in bank_full]
    M = BANK_M[id(enc)]
    rows = [(r["name"], al) for r in bank_full for al in (r.get("aliases") or [])
            if al.lower() != r["name"].lower()]
    P = unit(enc.emb([f"relation: {al.lower()}" for _, al in rows]))
    S = P @ M.T
    order = np.argsort(-S, axis=1)[:, :5]
    names = [r["name"] for r in bank]
    out = {}
    for part, keep in (("trained", lambda n: n in trained), ("never trained", lambda n: n not in trained)):
        ix = [i for i, (n, _) in enumerate(rows) if keep(n)]
        h1 = np.mean([names[order[i, 0]] == rows[i][0] for i in ix])
        h5 = np.mean([rows[i][0] in [names[j] for j in order[i]] for i in ix])
        out[part] = (len(ix), float(h1), float(h5))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--encoders", required=True, help="comma-separated pt:RUN or onnx:DIR (name=SPEC to label)")
    ap.add_argument("--layers", help="decode this released model's linguistic layer (default: xlarge-u's saved layers)")
    ap.add_argument("--tag", default="", help="o_decode's label tag for that layer's judged facts")
    ap.add_argument("--judge", default="both")
    ap.add_argument("--pool", default="m1st8x-n500")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--pred-mode", default="phrase", choices=["phrase", "noun", "noun+class"])
    ap.add_argument("--cop-only", action="store_true", help="read only copula and apposition facts")
    ap.add_argument("--aliases", action="store_true", help="also the alias test over the label bank")
    a = ap.parse_args()
    if a.tag and (O.K / f"k4-labels-m1p3a-n500-{a.tag}-deepseek.json").exists():
        O.EXTRA = (f"m1p3a-n500-{a.tag}",)
    win = O.analysed_kniv(a.layers) if a.layers else O.analysed()
    global PRED_MODE
    PRED_MODE = a.pred_mode
    G = gold_set(win, a.judge, a.pool)
    if a.cop_only:
        G = [g for g in G if g["fact"]["source"] in ("cop", "appos")]
    from ..label_bank import load as load_bank
    global BANK_FULL
    BANK_FULL = [r for r in load_bank()["relations"] if "DEPRECATED" not in r["name"]]
    bank = [{"name": r["name"], "description": r.get("description")} for r in BANK_FULL]
    print(f"{len(G)} true open facts on a pair with a true schema fact ({a.judge}; layers "
          f"{'xlarge-u saved' if not a.layers else a.tag or a.layers}); bank {len(bank)} relations")
    print("| encoder | schema acc@1 | acc@3 | similarity AUC | bank acc@1 | acc@3 | similarity AUC |\n|---|---|---|---|---|---|---|")
    for spec in a.encoders.split(","):
        name, _, spec = spec.rpartition("=") if "=" in spec else (spec, "", spec)
        kind, _, arg = spec.partition(":")
        enc = PT(arg, a.device) if kind == "pt" else ONNX(arg)
        BANK_M[id(enc)] = unit(enc.emb([label_text(r) for r in bank]))
        r = score(enc, G, bank)
        s, b = r["schema"], r["bank"]
        print(f"| {name} | {s['acc1']:.3f} | {s['acc3']:.3f} | {s['sim_auc']:.3f} | {b['acc1']:.3f} | {b['acc3']:.3f} | {b['sim_auc']:.3f} |", flush=True)
        if a.aliases:
            from ..train.verifier import trained_relations
            al = alias_test(enc, BANK_FULL, trained_relations("verifier_v3full.json"))
            print(f"|   aliases ({name}) | " + " | ".join(f"{k}: n {v[0]}, acc@1 {v[1]:.3f}, acc@5 {v[2]:.3f}" for k, v in al.items()) + " |", flush=True)
        if a.show:
            preds = unit(enc.emb([f"relation: {pred_text(g['fact'])}" for g in G[:a.show]]))
            for g, p in zip(G[:a.show], preds):
                print("   ", _predicate_text(g["fact"]), "->", bank[int(np.argmax(BANK_M[id(enc)] @ p))]["name"], "| gold", sorted(g["gold"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

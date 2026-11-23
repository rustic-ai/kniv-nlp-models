"""A small human anchor for M1's LLM judges: yes / no review cards for the facts
GPT-6 (astra) and DeepSeek disagree on, plus agreed controls, and a
Dawid-Skene consensus over the judges and the human answers.

    uv run python -m v6.eval.m1_anchor cards [--n 300] [--controls 50] [--out PATH]
    uv run python -m v6.eval.m1_anchor fit --answers PATH            # (next step)

``cards``: every judged fact in the M1 pools of the builds under decision
(``POOLS``: the DeBERTa graft line, the UltraBERT V3g line, the tiny), keyed
by (text, head, relation, tail). A fact is contested when one judge calls it
expressed (supported, negated or hedged, as M1 counts) and the other does
not. Contested facts are drawn spread over relations (at most ``--per-rel``
each, release candidates' facts first); controls are agreed facts, half
expressed, half not. Each card carries the text (speaker turns marked), the
fact's head, relation (with its description) and tail; the judges' verdicts
go in a separate key map so the page can show them only after an answer.
The draw is seeded; half the cards are marked ``fit`` and half ``check``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from .m1_precision import OUT, POSITIVE, labels_path

POOLS = ["m1debvtspan-n500", "m1debvttypes-n500", "m1v3gsb15-n500", "m1st8z-n500"]
CANDIDATES = {"dvtspan", "v3gsb15", "v7.1"}          # the releases under decision and the baseline
JUDGES = ("astra", "deepseek")


def text_of(it: dict) -> list[dict]:
    """Sentences as display turns: [{speaker, text}]."""
    toks, sp = it["tokens"], it["sentence_spans"]
    spk = it.get("speakers") or [None] * len(sp)
    out = []
    for (a, b), s in zip(sp, spk):
        t = " ".join(toks[a:b])
        if out and out[-1]["speaker"] == s:
            out[-1]["text"] += " " + t
        else:
            out.append({"speaker": s, "text": t})
    return out


def cards(a) -> int:
    from .heldout_zs import load_short_dev
    from ..label_bank import load as load_bank
    items = {it["id"]: it for it in load_short_dev(500)}
    desc = {r["name"]: r.get("description", "") for r in load_bank()["relations"]}
    facts = {}                                  # (text id, key) -> {judge: verdict, src: set}
    for pool in POOLS:
        for j in JUDGES:
            p = labels_path(pool, j, "c3")
            if not p.exists():
                continue
            for t in json.loads(p.read_text())["texts"]:
                if not t["judged"] or t["id"] not in items:
                    continue
                for f in t["facts"]:
                    k = (t["id"], json.dumps(f["key"]))
                    r = facts.setdefault(k, {"src": set()})
                    if f.get("verdict"):
                        r[j] = f["verdict"]
                    r["src"] |= set(f.get("src") or [])
    both = {k: v for k, v in facts.items() if all(j in v for j in JUDGES)}
    pos = lambda v: v in POSITIVE
    contested = [k for k, v in both.items() if pos(v["astra"]) != pos(v["deepseek"])]
    agreed_yes = [k for k, v in both.items() if pos(v["astra"]) and pos(v["deepseek"])]
    agreed_no = [k for k, v in both.items() if not pos(v["astra"]) and not pos(v["deepseek"])]
    rng = random.Random(a.seed)
    rel_of = lambda k: json.loads(k[1])[1]
    by_rel = defaultdict(list)
    for k in contested:
        by_rel[rel_of(k)].append(k)
    for r in by_rel:
        rng.shuffle(by_rel[r])
        by_rel[r].sort(key=lambda k: not (both[k]["src"] & CANDIDATES))     # candidates' facts first
    pick, rnd = [], 0
    while len(pick) < a.n and rnd < a.per_rel:
        for r in sorted(by_rel, key=lambda r: -len(by_rel[r])):
            if rnd < len(by_rel[r]) and len(pick) < a.n:
                pick.append(by_rel[r][rnd])
        rnd += 1
    ctrl = rng.sample(agreed_yes, a.controls // 2) + rng.sample(agreed_no, a.controls - a.controls // 2)
    out, judges = [], {}
    for k in pick + ctrl:
        tid, key = k[0], json.loads(k[1])
        cid = hashlib.sha1(f"{tid}|{k[1]}".encode()).hexdigest()[:12]
        it = items[tid]
        out.append({"id": cid, "text_id": tid, "turns": text_of(it), "head": key[0][0], "head_all": key[0],
                    "relation": key[1], "description": desc.get(key[1], ""), "tail": key[2][0], "tail_all": key[2],
                    "kind": "contested" if k in set(pick) else "control"})
        judges[cid] = {j: both[k][j] for j in JUDGES}
    rng.shuffle(out)
    for i, c in enumerate(out):
        c["half"] = "fit" if i % 2 == 0 else "check"
    out.sort(key=lambda c: (c["relation"], c["head"].lower(), c["tail"].lower()))
    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"cards": out, "judges": judges}, ensure_ascii=False))
    print(f"{len(facts):,} judged facts in {len(POOLS)} pools, {len(both):,} read by both judges: "
          f"{len(contested):,} contested, {len(agreed_yes):,} agreed expressed, {len(agreed_no):,} agreed not; "
          f"{len(pick)} contested cards over {len({rel_of(k) for k in pick})} relations "
          f"({sum(bool(both[k]['src'] & CANDIDATES) for k in pick)} from the candidates), {len(ctrl)} controls -> {dest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cards")
    c.add_argument("--n", type=int, default=300)
    c.add_argument("--controls", type=int, default=50)
    c.add_argument("--per-rel", type=int, default=6)
    c.add_argument("--seed", type=int, default=13)
    c.add_argument("--out", default=str(OUT / "anchor" / "cards.json"))
    a = ap.parse_args()
    return cards(a)


if __name__ == "__main__":
    raise SystemExit(main())

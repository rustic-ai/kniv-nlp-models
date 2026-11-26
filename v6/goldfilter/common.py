"""Shared helpers for the gold-filter voters (no third-party imports)."""
from __future__ import annotations

VERBISH = ("has", "is", "was", "uses", "used", "located", "part of", "affects",
           "causes", "caused", "produces", "produced", "creates", "created",
           "supports", "enables", "influences", "contributes", "participates",
           "applies", "occurred", "held", "provided", "based", "subtype",
           "subclass", "instance", "owned", "owns", "works", "member")


def verbalise(h: str, rel: str, t: str) -> str:
    r = rel.replace("(s)", "")
    if r.startswith(VERBISH) or r.split()[-1] in {"of", "in", "by", "for", "to", "at", "with", "on", "from"}:
        if r.startswith(("subtype", "subclass", "instance", "part of", "member")):
            r = "is " + ("a " if not r.startswith("part") else "") + r
        return f"{h} {r} {t}."
    return f"The {r} of {h} is {t}."


def premise(r: dict, c: dict, speakers: bool = False, context: int = 0) -> str:
    """Sentences holding the closest head/tail mentions, plus `context`
    sentences either side; with `speakers`, each turn is prefixed by its speaker."""
    ents = r["entities"]
    best = None
    for a in ents[c["h"]]:
        for b in ents[c["t"]]:
            dist = abs(a[0] - b[0])
            if best is None or dist < best[0]:
                best = (dist, min(a[0], b[0]), max(a[1], b[1]))
    _, lo, hi = best
    ss = r["sentence_spans"]
    idx = [i for i, s in enumerate(ss) if s[1] > lo and s[0] < hi]
    spans = ss[max(0, idx[0] - context): idx[-1] + 1 + context]
    if not speakers:
        return " ".join(r["tokens"][spans[0][0]:spans[-1][1]])
    out = []
    for s in spans:
        i = r["sentence_spans"].index(s)
        who = r["speakers"][i] if r.get("speakers") else None
        text = " ".join(r["tokens"][s[0]:s[1]])
        out.append(f"{who}: {text}" if who else text)
    return "\n".join(out)


def with_swap(r: dict, c: dict) -> dict:
    """The record as the candidate sees it. A ``neg:argument`` candidate keeps
    the original head/tail ids and carries ``swap = [k, [a, b]]``: span a:b
    (the argument cut or widened by a token) stands in for entity k's
    mentions and name, as in training (v6/train/verifier.py, _markers)."""
    sw = c.get("swap")
    if not sw:
        return r
    k, (a, b) = sw[0], sw[1]
    ents = list(r["entities"])
    ents[k] = [[a, b]]
    names = list(r["names"])
    names[k] = " ".join(r["tokens"][a:b])
    return dict(r, entities=ents, names=names)

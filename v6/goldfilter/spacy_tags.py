"""Tag the train-split sentences of the V3 verifier corpus with spaCy en_core_web_trf.

The words are the corpus tokens (pre-tokenised, so offsets line up). For each
sentence the cache keeps the PTB tags and the dependency heads and labels;
the argument check reads them through ``load_cache``. spaCy only qualifies
data here: nothing of it enters a model.

Runs in slices, one fresh process per slice (long single runs on MPS grow in
memory):

    uv run --extra goldfilter python -m v6.goldfilter.spacy_tags --part 0 --parts 6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OUT = Path("data/gold-pilot/spacy")


def sentences(recs: list[dict]):
    for ri, r in enumerate(recs):
        if r["split"] != "train":
            continue
        for a, b in r["sentence_spans"]:
            yield ri, a, r["tokens"][a:b]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/v6-corpus/verifier_v3full.json")
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=6)
    a = ap.parse_args()
    import spacy
    from spacy.tokens import Doc
    try:
        spacy.require_gpu()
    except Exception:  # noqa: BLE001  (CPU fallback)
        pass
    nlp = spacy.load("en_core_web_trf", exclude=["ner", "lemmatizer"])
    recs = json.loads(Path(a.src).read_text())["records"]
    todo = [s for i, s in enumerate(sentences(recs)) if i % a.parts == a.part]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"part-{a.part}.jsonl"
    tmp = out.with_suffix(".tmp")
    docs = nlp.pipe((Doc(nlp.vocab, words=w) for _, _, w in todo), batch_size=64)
    with open(tmp, "w") as f:
        for (ri, start, _), d in zip(todo, docs):
            f.write(json.dumps({"ri": ri, "s": start, "tag": [t.tag_ for t in d],
                                "head": [t.head.i for t in d], "dep": [t.dep_ for t in d]}) + "\n")
    tmp.rename(out)
    print("done", out, len(todo))
    return 0


def load_cache() -> dict[tuple[int, int], dict]:
    cache = {}
    for p in sorted(OUT.glob("part-*.jsonl")):
        for line in open(p):
            j = json.loads(line)
            cache[(j["ri"], j["s"])] = j
    return cache


if __name__ == "__main__":
    raise SystemExit(main())

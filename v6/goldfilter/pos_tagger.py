"""Small averaged-perceptron PTB tagger for the gold-filter argument check.

Trained on the local UD English EWT train split (XPOS column), no download,
no model from outside. It only qualifies data: nothing of it enters a kniv
model. Accuracy on EWT dev is printed by ``--eval``.

    uv run python -m v6.goldfilter.pos_tagger --train   # writes data/gold-pilot/ewt-tagger.pkl
    uv run python -m v6.goldfilter.pos_tagger --eval
"""
from __future__ import annotations

import argparse
import collections
import pickle
import random
from pathlib import Path

EWT = Path("data/ud-english-ewt")
MODEL = Path("data/gold-pilot/ewt-tagger.pkl")


def read_conllu(path: Path) -> list[tuple[list[str], list[str]]]:
    out, w, t = [], [], []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            if w:
                out.append((w, t))
            w, t = [], []
            continue
        if line.startswith("#"):
            continue
        c = line.split("\t")
        if "-" in c[0] or "." in c[0]:
            continue
        w.append(c[1]); t.append(c[4])
    if w:
        out.append((w, t))
    return out


def norm(w: str) -> str:
    if any(ch.isdigit() for ch in w):
        return "!DIGIT"
    return w.lower()


class Tagger:
    def __init__(self):
        self.w: dict[str, dict[str, float]] = {}
        self.classes: set[str] = set()
        self.tagdict: dict[str, str] = {}
        self.counts: dict[str, dict[str, int]] = {}

    def verb_share(self, w: str) -> float:
        """Share of verb tags (VB, VBD, VBN, VBP, VBZ, MD) for a lowercased form; 1.0 if unseen."""
        c = self.counts.get(w.lower())
        if not c:
            return 1.0
        return sum(v for t, v in c.items() if t in ("VB", "VBD", "VBN", "VBP", "VBZ", "MD")) / sum(c.values())

    def feats(self, i: int, words: list[str], p1: str, p2: str) -> list[str]:
        w = words[i]
        n = norm(w)
        prev = norm(words[i - 1]) if i > 0 else "-START-"
        nxt = norm(words[i + 1]) if i + 1 < len(words) else "-END-"
        nxt2 = norm(words[i + 2]) if i + 2 < len(words) else "-END-"
        shape = "".join("X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c for c in w)[:6]
        return ["b", "w=" + n, "s3=" + n[-3:], "s2=" + n[-2:], "p1=" + n[:1], "cap=" + str(w[:1].isupper()),
                "sh=" + shape, "t1=" + p1, "t2=" + p2, "t12=" + p1 + "|" + p2, "t1w=" + p1 + "|" + n,
                "pw=" + prev, "ps3=" + prev[-3:], "nw=" + nxt, "ns3=" + nxt[-3:], "nnw=" + nxt2,
                "first=" + str(i == 0)]

    def predict(self, fs: list[str]) -> str:
        sc = collections.defaultdict(float)
        for f in fs:
            for c, v in self.w.get(f, {}).items():
                sc[c] += v
        return max(self.classes, key=lambda c: (sc[c], c))

    def tag(self, words: list[str]) -> list[str]:
        p1 = p2 = "-START-"
        out = []
        for i, w in enumerate(words):
            t = self.tagdict.get(w) or self.predict(self.feats(i, words, p1, p2))
            out.append(t)
            p2, p1 = p1, t
        return out

    def train(self, sents, iters: int = 6) -> None:
        counts = collections.defaultdict(collections.Counter)
        for ws, ts in sents:
            for w, t in zip(ws, ts):
                counts[w][t] += 1
                self.classes.add(t)
                self.counts.setdefault(w.lower(), collections.Counter())[t] += 1
        for w, c in counts.items():
            t, n = c.most_common(1)[0]
            if sum(c.values()) >= 20 and n / sum(c.values()) >= 0.99:
                self.tagdict[w] = t
        self.counts = {w: dict(c) for w, c in self.counts.items()}
        tot = collections.defaultdict(float)
        ts_ = collections.defaultdict(int)
        step = 0
        rnd = random.Random(0)
        for it in range(iters):
            rnd.shuffle(sents)
            for ws, ts in sents:
                p1 = p2 = "-START-"
                for i, w in enumerate(ws):
                    gold = ts[i]
                    guess = self.tagdict.get(w)
                    if not guess:
                        fs = self.feats(i, ws, p1, p2)
                        guess = self.predict(fs)
                        step += 1
                        if guess != gold:
                            for f in fs:
                                for c, d in ((gold, 1.0), (guess, -1.0)):
                                    k = (f, c)
                                    cur = self.w.setdefault(f, {}).get(c, 0.0)
                                    tot[k] += (step - ts_[k]) * cur
                                    ts_[k] = step
                                    self.w[f][c] = cur + d
                    p2, p1 = p1, gold
        for f, cs in self.w.items():
            for c, v in list(cs.items()):
                k = (f, c)
                tot[k] += (step - ts_[k]) * v
                cs[c] = round(tot[k] / step, 4)


_T: Tagger | None = None


def load() -> Tagger:
    global _T
    if _T is None:
        _T = Tagger()
        _T.__dict__.update(pickle.loads(MODEL.read_bytes()))
    return _T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.train:
        t = Tagger()
        t.train(read_conllu(EWT / "en_ewt-ud-train.conllu"))
        MODEL.write_bytes(pickle.dumps(t.__dict__))
        print("saved", MODEL)
    if a.eval:
        t = load()
        ok = n = 0
        for ws, ts in read_conllu(EWT / "en_ewt-ud-dev.conllu"):
            for g, p in zip(ts, t.tag(ws)):
                ok += g == p; n += 1
        print(f"EWT dev XPOS accuracy {ok / n:.4f} ({n} tokens)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

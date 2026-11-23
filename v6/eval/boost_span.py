"""Typed entity spans at two span_boost values on the same run, paired:
Few-NERD and CrossNER (five domains), exact-match micro F1, at the run's
deployed span offset (v8 release check of the UltraBERT teacher's boost).

    uv run python -m v6.eval.boost_span --run ultrabert-380m-v8p3-d123 --boosts 1.5,2.0
"""
from __future__ import annotations
import argparse, json
import torch
from ..train.gold_eval import CKPT_DIR, HF_REPO, load_run
from ..train import span_eval as S


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--boosts", default="1.5,2.0", help="first minus second")
    ap.add_argument("--offset", type=float, help="span offset (default: the run's calibration.json)")
    ap.add_argument("--fewnerd", type=int, default=3000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    cal = json.loads((CKPT_DIR / a.run / "calibration.json").read_text())
    off = a.offset if a.offset is not None else float(cal.get("span_offset", 0.0))
    sets = {"fewnerd": S.load_fewnerd(a.fewnerd), **{f"crossner_{d}": S.load_crossner(d) for d in S.DOMAINS}}
    labels = {n: sorted({t for it in s for t, _, _ in it["spans"]}) for n, s in sets.items()}
    gold = {n: [{(x, y, t) for t, x, y in it["spans"]} for it in s] for n, s in sets.items()}
    dev = torch.device(a.device)
    model, tok, spec, vocab, _ = S.load_run(a.run, HF_REPO, dev, None)
    bs = [float(x) for x in a.boosts.split(",")]
    preds = {}
    for b in bs:
        preds[b] = {n: S.kniv_predict(model, tok, spec, vocab, dev, s, labels[n], offset=off, boost=b) for n, s in sets.items()}
        print(f"boost {b}: " + ", ".join(f"{n} {S.f1(gold[n], preds[b][n])['f1']:.4f}" for n in sets), flush=True)
    cross = [f"crossner_{d}" for d in S.DOMAINS if d != "politics"]
    pr = S.paired(gold, preds[bs[0]], preds[bs[1]], ["fewnerd", "crossner_politics"], cross)
    print(f"paired, boost {bs[0]} minus {bs[1]} (F1 points, 95% interval), span offset {off}:")
    for k, (d, lo, hi) in pr.items():
        print(f"  {k}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

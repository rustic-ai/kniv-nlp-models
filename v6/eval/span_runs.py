"""Typed entity spans across runs, paired against the first: Few-NERD and
CrossNER (five domains), exact-match micro F1, each run at its own deployed
span offset and span boost (calibration.json). For entity-path variants of
one teacher (the v8 DeBERTa grafts).

    uv run python -m v6.eval.span_runs --runs RUN_A,RUN_B[,...] [--fewnerd 3000]
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import torch
from ..train.gold_eval import CKPT_DIR, HF_REPO
from ..train import span_eval as S


def calibration(run: str) -> dict:
    if run in os.environ.get("KNIV_LOCAL_RUNS", "").split(","):
        return json.loads((CKPT_DIR / run / "calibration.json").read_text())
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(HF_REPO, f"{run}/calibration.json")).read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated; the first is the baseline")
    ap.add_argument("--fewnerd", type=int, default=3000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    sets = {"fewnerd": S.load_fewnerd(a.fewnerd), **{f"crossner_{d}": S.load_crossner(d) for d in S.DOMAINS}}
    labels = {n: sorted({t for it in s for t, _, _ in it["spans"]}) for n, s in sets.items()}
    gold = {n: [{(x, y, t) for t, x, y in it["spans"]} for it in s] for n, s in sets.items()}
    dev = torch.device(a.device)
    runs = a.runs.split(",")
    preds = {}
    for r in runs:
        cal = calibration(r)
        off, b = float(cal.get("span_offset", 0.0)), cal.get("span_boost")
        model, tok, spec, vocab, _ = S.load_run(r, HF_REPO, dev, None)
        preds[r] = {n: S.kniv_predict(model, tok, spec, vocab, dev, s, labels[n], offset=off, boost=b) for n, s in sets.items()}
        print(f"{r} (span offset {off}, boost {b}): " + ", ".join(f"{n} {S.f1(gold[n], preds[r][n])['f1']:.4f}" for n in sets), flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    cross = [f"crossner_{d}" for d in S.DOMAINS if d != "politics"]
    for r in runs[1:]:
        pr = S.paired(gold, preds[r], preds[runs[0]], ["fewnerd", "crossner_politics"], cross)
        print(f"paired, {r} minus {runs[0]} (F1 points, 95% interval):")
        for k, (d, lo, hi) in pr.items():
            print(f"  {k}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

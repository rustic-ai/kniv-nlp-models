# uv run python -m v6.train.graft_entity_path --run deberta-v3-large-v8p3-d123 --from deberta-v3-large-v7b8ev --out deberta-v3-large-v8p3-d123t
"""A v8 teacher with its v7.1 run's typed-entity path: the span head
(``span.*``, ``mix.ent_span``) and the v7.1 label encoder and adapter as the
entity-type label path (``type_labels``), the rest (relation layer, label path
for relations, entity-mention head, linguistic heads) the v8 run's. Checks
that the encoder is the same in both runs first (the v8 knowledge layer kept
it frozen). Writes best.pt, best.metric and the v8 run's calibration.json with
the v7.1 run's span offset into data/v6-eval/checkpoints/OUT/."""
import argparse, json, torch
from .gold_eval import CKPT_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--from", dest="src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--parts", default="span,types", help="span: the span head and mix.ent_span; types: the type label path")
ap.add_argument("--cal", help="the v8 calibration.json to start from (default: the run's checkpoint dir)")
a = ap.parse_args()
ld = lambda r: torch.load(CKPT_DIR / r / "best.pt", map_location="cpu", weights_only=False)
v8, v7 = ld(a.run), ld(a.src)
A, B = v7["model"], v8["model"]
enc = [k for k in B if k.startswith("encoder.")]
moved = [k for k in enc if not torch.equal(A[k], B[k])]
assert enc and not moved, f"encoder differs in {len(moved)} tensors"
assert not any(k.startswith("type_label_") for k in B)
n = 0
parts = set(a.parts.split(","))
for k in A:
    if "span" in parts and k.startswith(("span.", "mix.ent_span.")):
        assert A[k].shape == B[k].shape, k
        B[k] = A[k].clone(); n += 1
    if "types" in parts and k.startswith(("label_enc.", "label_lora.")):
        B["type_" + k] = A[k].clone(); n += 1
if "types" in parts:
    v8["model_config"] = dict(v8["model_config"], type_labels=True)
out = CKPT_DIR / a.out
out.mkdir(parents=True, exist_ok=True)
torch.save(v8, out / "best.pt")
(out / "best.metric").write_text((CKPT_DIR / a.run / "best.metric").read_text())
from pathlib import Path
calp = Path(a.cal) if a.cal else CKPT_DIR / a.run / "calibration.json"
cal = json.loads(calp.read_text()) if calp.exists() else {}
c7 = json.loads((CKPT_DIR / a.src / "calibration.json").read_text())
if "span" in parts:
    cal["span_offset"] = c7.get("span_offset", cal.get("span_offset"))
cal.setdefault("notes", []).append(f"typed-entity path grafted from {a.src} (graft_entity_path.py), parts {a.parts}; "
                                   f"span_offset {cal.get('span_offset')}")
(out / "calibration.json").write_text(json.dumps(cal, indent=1))
print(f"written {out}: {n} tensors from {a.src}, encoder equal ({len(enc)} tensors)")

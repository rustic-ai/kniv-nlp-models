"""A second entity-type label path in a release, used only to name the type of entities the release already
found: ``type_relabel.onnx``, the type label path of another run with the same encoder body and span head
(for the v8 xlarge-d: ``deberta-v3-large-v8p3-d123t``, which carries v7.1's).

    uv run --extra export python -m v6.export.type_relabel_export --run RUN --types-from GRAFT --release DIR [--fp16]

The runtime keeps the spans its own type path decides (so the entities, and the facts over them, do not change)
and reads each kept span's type from this graph's label embeddings through the same span graph. The adapter is
applied beside the base weights (``graphs.lora_encoder``), not merged, so ``share_weights --pairs
type_relabel:plain`` can point the base weights at the plain graph's file. Checked in onnxruntime against the
other run's own (merged) PyTorch graph; the graph goes into ``onnx_meta.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..train.gold_eval import HF_REPO, load_run
from .check_graphs import diff
from .graphs import TypeLabel, halve
from .onnx_v7 import OPSET, SPEC, TOL

NAME = "type_relabel"
TYPES = [["person", "location", "organization"],
         ["politician", "political party", "election", "country", "event", "miscellaneous"],
         ["algorithm", "programming language", "research field", "conference", "metric", "product", "university"],
         ["band", "musical instrument", "album", "song", "award", "music genre", "musical artist"]]


def build(run: str, graft: str, release: Path, fp16: bool) -> int:
    import onnxruntime as ort
    torch.backends.mha.set_fastpath_enabled(False)
    cpu = torch.device("cpu")
    main_m, *_ = load_run(run, HF_REPO, cpu)
    m, tok, _, _, _ = load_run(graft, HF_REPO, cpu)
    a, b = main_m.state_dict(), m.state_dict()
    same = [k for k in a if k.startswith(("encoder.", "span.", "mix.ent_span"))]
    moved = [k for k in same if k not in b or not torch.equal(a[k], b[k])]
    assert same and not moved, f"{run} and {graft} differ in {len(moved)} encoder or span-head tensors"
    assert getattr(m, "type_label_lora", None) is not None, f"{graft} has no type label path of its own"
    del main_m, a
    ref = TypeLabel(m).eval()
    feeds = []
    for names in TYPES:
        enc = tok([f"entity type: {n}" for n in names], padding=True, truncation=True, max_length=48,
                  return_tensors="pt")
        feeds.append((enc["input_ids"], enc["attention_mask"]))
    ins, outs, axes = SPEC["type_label"]
    out = release / "onnx"
    torch.onnx.export(TypeLabel(m, unmerged=True).eval(), feeds[-1], out / f"{NAME}.onnx", input_names=ins,
                      output_names=outs, dynamic_axes=axes, opset_version=OPSET, dynamo=False, external_data=True)
    print(f"exported {NAME}.onnx", flush=True)
    if fp16:
        torch.onnx.export(halve(TypeLabel(m, unmerged=True).eval()), feeds[-1], out / f"{NAME}-fp16.onnx",
                          input_names=ins, output_names=outs, dynamic_axes=axes, opset_version=OPSET, dynamo=False,
                          external_data=True)
        print(f"exported {NAME}-fp16.onnx", flush=True)
    worst: dict[str, float] = {}
    for suffix in [""] + (["-fp16"] if fp16 else []):
        s = ort.InferenceSession(str(out / f"{NAME}{suffix}.onnx"), providers=["CPUExecutionProvider"])
        for ids, mask in feeds[:-1]:
            with torch.no_grad():
                r = ref(ids, mask)
            got = s.run(None, {"label_ids": ids.numpy(), "label_mask": mask.numpy()})[0]
            k = f"{NAME}{suffix}.label_emb"
            worst[k] = max(worst.get(k, 0.0), diff(torch.from_numpy(np.asarray(got)), r))
    bad = {k: v for k, v in worst.items() if not v <= (TOL if "fp16" not in k else 5e-2)}
    for k, v in sorted(worst.items()):
        print(f"{'FAIL' if k in bad else 'ok  '} {k:32s} max |diff| {v:.2e}")
    meta_p = out / "onnx_meta.json"
    meta = json.loads(meta_p.read_text())
    meta["graphs"][NAME] = {"inputs": ins, "outputs": outs, "from": graft}
    meta.setdefault("parity_max_abs_diff", {}).update({k: v for k, v in worst.items() if "fp16" not in k})
    meta_p.write_text(json.dumps(meta, indent=1))
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--types-from", required=True)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--fp16", action="store_true")
    a = ap.parse_args()
    return build(a.run, a.types_from, a.release, a.fp16)


if __name__ == "__main__":
    raise SystemExit(main())

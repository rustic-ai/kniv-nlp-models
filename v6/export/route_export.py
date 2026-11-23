"""The route for never-trained relations in a release: another run's relation
step (label path, marker pass, relation head, attribute head) on the same
entities, for the relations the release's verifier does not decide and that
have no offset of their own -- what ``KNIV_UNSEEN_FROM=RUN`` does in the
PyTorch extractor.

    uv run --extra export python -m v6.export.route_export --run RUN --route ROUTE --release DIR [--fp16]

Writes ``route_label.onnx``, ``route_marker.onnx`` and ``route_attr.onnx`` (with
``--fp16``: ``route_label-fp16.onnx``, ``route_marker-fp16.onnx``) into
``DIR/onnx``. The two runs share the encoder body (checked); the route's
adapters are applied beside the base weights (``graphs.lora_encoder``), not
merged, so ``share_weights`` can point the route graphs' base weights at the
plain graph's file. Each graph is checked in onnxruntime against the route
run's own (merged) PyTorch graph on the parity windows, as ``onnx_v7``; the
route's calibration (its never-trained bar, label-path offset) goes into
``DIR/calibration.json`` under ``route``, its graphs into ``onnx_meta.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..train.gold_eval import HF_REPO, load_run
from .check_graphs import diff, windows
from .graphs import Attr, Label, Marker, Plain, halve
from .onnx_v7 import OPSET, SPEC, TOL, inputs_for

ROUTE = {"route_label": "label", "route_marker": "marker", "route_attr": "attr"}


def build(run: str, route: str, release: Path, fp16: bool) -> int:
    import onnxruntime as ort
    torch.backends.mha.set_fastpath_enabled(False)
    cpu = torch.device("cpu")
    main_m, *_ = load_run(run, HF_REPO, cpu)
    m, tok, spec, vocab, _ = load_run(route, HF_REPO, cpu)
    a, b = main_m.state_dict(), m.state_dict()
    enc = [k for k in a if k.startswith("encoder.")]
    moved = [k for k in enc if k not in b or not torch.equal(a[k], b[k])]
    assert enc and not moved, f"{run} and {route} differ in {len(moved)} encoder tensors"
    del main_m, a
    # the route run's own graphs (adapters merged): the reference
    ref = {"plain": Plain(m).eval(), "label": Label(m).eval(), "marker": Marker(m).eval(), "attr": Attr(m).eval()}
    from ..label_bank import load as load_bank
    rels = [r for r in load_bank()["relations"] if r["source"] == "redocred"][:12]
    ws = windows()
    example = inputs_for(ref, m, tok, spec, vocab, ws[-1], rels)
    out = release / "onnx"
    mk = {"route_label": lambda: Label(m, unmerged=True), "route_marker": lambda: Marker(m, unmerged=True),
          "route_attr": lambda: Attr(m)}
    for name, base in ROUTE.items():
        ins, outs, axes = SPEC[base]
        g = mk[name]().eval()
        torch.onnx.export(g, example[base], out / f"{name}.onnx", input_names=ins, output_names=outs,
                          dynamic_axes=axes, opset_version=OPSET, dynamo=False, external_data=base != "attr")
        print(f"exported {name}.onnx", flush=True)
        if fp16 and base != "attr":
            torch.onnx.export(halve(mk[name]().eval()), example[base], out / f"{name}-fp16.onnx", input_names=ins,
                              output_names=outs, dynamic_axes=axes, opset_version=OPSET, dynamo=False,
                              external_data=True)
            print(f"exported {name}-fp16.onnx", flush=True)
        del g
    sess = {n: ort.InferenceSession(str(out / f"{n}.onnx"), providers=["CPUExecutionProvider"]) for n in ROUTE}
    worst: dict[str, float] = {}
    for w in ws[:-1]:
        inp = inputs_for(ref, m, tok, spec, vocab, w, rels)
        for name, base in ROUTE.items():
            ins, outs, _ = SPEC[base]
            with torch.no_grad():
                r = ref[base](*inp[base])
            r = r if isinstance(r, tuple) else (r,)
            want = {i.name for i in sess[name].get_inputs()}
            got = sess[name].run(None, {k: v.numpy() for k, v in zip(ins, inp[base]) if k in want})
            for o, x, y in zip(outs, got, r):
                worst[f"{name}.{o}"] = max(worst.get(f"{name}.{o}", 0.0), diff(torch.from_numpy(np.asarray(x)), y))
    bad = {k: v for k, v in worst.items() if not v <= TOL}
    for k, v in sorted(worst.items()):
        print(f"{'FAIL' if k in bad else 'ok  '} {k:28s} max |diff| {v:.2e}")
    meta_p = out / "onnx_meta.json"
    meta = json.loads(meta_p.read_text())
    for name, base in ROUTE.items():
        meta["graphs"][name] = {"inputs": [i.name for i in sess[name].get_inputs()], "outputs": SPEC[base][1]}
    meta.setdefault("parity_max_abs_diff", {}).update(worst)
    meta_p.write_text(json.dumps(meta, indent=1))
    from huggingface_hub import hf_hub_download
    rc = json.loads(Path(hf_hub_download(HF_REPO, f"{route}/calibration.json")).read_text())
    cal_p = release / "calibration.json"
    cal = json.loads(cal_p.read_text())
    cal["route"] = {"unseen_offset": float(rc.get("unseen_offset", 0.0)), "offset": float(rc.get("offset", 0.0))}
    cal_p.write_text(json.dumps(cal, indent=1))
    print(f"calibration route: {cal['route']}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--route", required=True)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--fp16", action="store_true")
    a = ap.parse_args()
    return build(a.run, a.route, a.release, a.fp16)


if __name__ == "__main__":
    raise SystemExit(main())

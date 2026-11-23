"""Block-wise weight-only quantization (``MatMulNBits``, the ONNX analogue of
llama.cpp's Q4_0 / Q4_K) of a release's encoder graphs, and the verifier's
decision flips under each.

    uv run --extra export python -m v6.export.nbits build --release release-v8/ettin-17m
    uv run --extra export python -m v6.export.nbits flips --release release-v8/ettin-17m \
        --run ettin-17m-s-v8f3t --ver ettin-17m-s-v8f3t-ver3own

``build`` writes ``<graph>-<variant>.onnx`` for ``plain``, ``marker`` and
``verifier`` from their fp32 graphs:

- ``q4r``: 4-bit, blocks of 32, asymmetric, round to nearest (``Default``);
- ``q4h``: 4-bit, blocks of 32, HQQ (half-quadratic optimisation of each
  block's scale and zero point, no calibration data);
- ``q4k``: 4-bit k-quant (``KQuant``: per-group scales chosen by searching
  clip ratios, as llama.cpp's k-quants);
- ``q8b``: 8-bit, blocks of 32 (the WebGPU-friendly 8-bit form).

Every variant runs with ``accuracy_level`` 4 (activations quantized to 8
bits inside the kernel, as llama.cpp does) and, with ``--embeddings``, the
embedding tables as 4-bit ``GatherBlockQuantized``. Score accuracy with
``int8_eval --variants "q4h,int8,fp16;..."`` and speed with ``bench_v8``.

``flips``: the verifier graph of each variant against the trained module on
the held passes of ``verifier3_export`` (keep / drop at 0.6 and verdicts).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

GRAPHS = ("plain", "marker", "verifier", "route_marker")
VARIANTS = ("q4r", "q4h", "q4k", "q8b", "q8e", "q8e4")


def build(a) -> int:
    import onnx
    from onnxruntime.quantization import matmul_nbits_quantizer as M
    d = a.release / "onnx"
    out = {}
    for v in a.variants.split(","):
        for g in (a.graphs.split(",") if getattr(a, "graphs", "") else GRAPHS):
            src = d / f"{g}.onnx"
            if not src.exists():
                continue
            ops = ("MatMul", "Gather") if a.embeddings else ("MatMul",)
            bits = 8 if v.startswith("q8") else 4
            if v in ("q8e", "q8e4"):      # 8-bit block-wise linears; embeddings per-row INT8 (q8e) or 4-bit blocks (q8e4)
                ops = ("MatMul",)
            if v == "q4h":
                cfg = M.HQQWeightOnlyQuantConfig(block_size=32, bits=4, op_types_to_quantize=("MatMul",))
            elif v == "q4k":
                cfg = M.KQuantWeightOnlyQuantConfig(op_types_to_quantize=("MatMul",))
            else:
                cfg = M.DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=False, accuracy_level=4, bits=bits,
                                                     op_types_to_quantize=ops)
            m = onnx.load(str(src))
            if a.embeddings:              # GatherBlockQuantized: the quantizer sets opset 21 without converting the graph
                from onnx import version_converter
                m = version_converter.convert_version(m, 21)
            q = M.MatMulNBitsQuantizer(m, bits=bits, block_size=32, is_symmetric=False,
                                       accuracy_level=4, op_types_to_quantize=ops, algo_config=cfg)
            q.process()
            if v == "q8e4":
                q = M.MatMulNBitsQuantizer(q.model.model, bits=4, block_size=32, is_symmetric=False, accuracy_level=4,
                                           op_types_to_quantize=("Gather",),
                                           algo_config=M.DefaultWeightOnlyQuantConfig(
                                               block_size=32, is_symmetric=False, accuracy_level=4, bits=4,
                                               op_types_to_quantize=("Gather",)))
                q.process()
            if v == "q8e":
                from .compact_int8 import int8_tables
                int8_tables(q.model.model, 100_000)
            dst = d / f"{g}-{v}.onnx"
            q.model.save_model_to_file(str(dst), use_external_data_format=False)
            import onnxruntime as ort
            ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])        # loads
            n = sum(1 for nd in onnx.load(str(dst), load_external_data=False).graph.node
                    if nd.op_type in ("MatMulNBits", "GatherBlockQuantized"))
            out[dst.name] = {"MB": round(dst.stat().st_size / 1e6, 1), "quantized_nodes": n}
            print(f"{dst.name}: {out[dst.name]['MB']} MB, {n} block-quantized nodes", flush=True)
    return 0


def flips(a) -> int:
    import types
    import numpy as np
    import onnxruntime as ort
    import torch
    from ..train import verifier3 as V
    from ..train.gold_eval import CKPT_DIR, HF_REPO
    from .verifier3_export import INS, graph_inputs, passes
    dev = torch.device("cpu")
    args = types.SimpleNamespace(run=a.run, repo=HF_REPO, local=None, data="verifier_v3full.json")
    base, tok, bank, _ = V._setup(args, dev)
    ver = V.load_v3(CKPT_DIR / a.ver / "verifier.pt", base, dev)
    ps = passes(tok, bank, ver, a.n)
    d = a.release / "onnx"
    names = ["verifier-int8"] + [f"verifier-{v}" for v in a.variants.split(",")]
    sess = {k: ort.InferenceSession(str(d / f"{k}.onnx"), providers=["CPUExecutionProvider"])
            for k in names if (d / f"{k}.onnx").exists()}
    st = {k: [0, 0, 0, 0] for k in sess}      # keep changed, verdict changed, near-threshold keep changed, near count
    n = 0
    for p in ps:
        x = graph_inputs(p)
        with torch.no_grad():
            ref = torch.softmax(ver(V.collate([p], tok.pad_token_id, dev)).float(), -1).numpy()
        pe = 1 - V.coarse(ref)[:, 1]
        near = np.abs(pe - 0.6) < 0.1
        for k, s in sess.items():
            want = {i.name for i in s.get_inputs()}
            q = torch.softmax(torch.from_numpy(s.run(None, {nm: t.numpy() for nm, t in zip(INS, x) if nm in want})[0]),
                              -1).numpy()
            qe = 1 - V.coarse(q)[:, 1]
            ch = (qe >= 0.6) != (pe >= 0.6)
            st[k][0] += int(ch.sum()); st[k][1] += int((q.argmax(1) != ref.argmax(1)).sum())
            st[k][2] += int(ch[near].sum()); st[k][3] += int(near.sum())
        n += len(p["slots"])
    res = {}
    for k, (c, vc, cn, nn) in st.items():
        res[k] = {"keep_changed": c / n, "verdict_changed": vc / n, "keep_changed_near_0.6": cn / max(nn, 1),
                  "MB": round((d / f"{k}.onnx").stat().st_size / 1e6, 1)}
        print(f"{k}: kept/dropped changed {c}/{n} ({c / n:.2%}), within 0.1 of the threshold {cn}/{nn} "
              f"({cn / max(nn, 1):.1%}), verdict changed {vc / n:.2%}, {res[k]['MB']} MB", flush=True)
    (d / "nbits_flips.json").write_text(json.dumps(res, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["build", "flips"])
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--embeddings", action="store_true", help="build: embedding tables too (GatherBlockQuantized)")
    ap.add_argument("--graphs", default="", help="build: comma-separated graphs (default: every graph there)")
    ap.add_argument("--run")
    ap.add_argument("--ver")
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    return build(a) if a.cmd == "build" else flips(a)


if __name__ == "__main__":
    raise SystemExit(main())

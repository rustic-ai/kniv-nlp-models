"""Export a trained list verifier (plan r4 V3, full form or adapter) to ONNX
and check it against PyTorch on real passes.

    uv run --extra export python -m v6.export.verifier3_export --run ettin-17m-s-v8f3t \
        --ver ettin-17m-s-v8f3t-ver3own --out release-v8/ettin-17m/onnx [--int8] [--n 200]

Writes ``verifier.onnx`` (+ ``.onnx.data``) and ``verifier_meta.json``
(budget, cap, verdicts, the max-pass length). The parity passes are the
held split's records of ``verifier_v3full.json`` (never trained on), built
in the extractor's fixed order: per slot, the max absolute logit
difference, and how often the kept / dropped call at 0.6 and the verdict
differ (fp32 and INT8).
"""
from __future__ import annotations

import argparse
import json
import random
import types
from pathlib import Path

import numpy as np
import torch

from ..train import verifier3 as V
from ..train.gold_eval import CKPT_DIR, HF_REPO
from .graphs import Verifier3Graph

OPSET = 17
INS = ["ids", "mask", "men_pos", "men_ent", "ent_ids", "pair_h", "pair_t", "seg_a", "seg_b"]
AXES = {"ids": {1: "T"}, "mask": {1: "T"}, "men_pos": {0: "M"}, "men_ent": {0: "M"}, "ent_ids": {0: "E"},
        "pair_h": {0: "P"}, "pair_t": {0: "P"}, "seg_a": {0: "P"}, "seg_b": {0: "P"}, "logits": {0: "P"}}


def graph_inputs(p: dict) -> tuple:
    sl = p["slots"]
    return (torch.tensor([p["ids"]]), torch.ones(1, len(p["ids"]), dtype=torch.long),
            torch.tensor(p["men_pos"]), torch.tensor(p["men_ent"]), torch.arange(p["E"]),
            torch.tensor([s["h"] for s in sl]), torch.tensor([s["t"] for s in sl]),
            torch.tensor([s["a"] for s in sl]), torch.tensor([s["b"] for s in sl]))


def passes(tok, bank, model, n: int) -> list[dict]:
    recs = json.loads((V._corpus() / "verifier_v3full.json").read_text())["records"]
    pool = [r for r in recs if r["split"] == "held"]
    pick = random.Random(5).sample(pool, n)
    out = []
    for r in pick:
        out += V.record_passes(r, None, tok, bank, model.budget, model.cap, None, canon=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--ver", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200, help="held records for the parity passes")
    ap.add_argument("--int8", default="", help="comma-separated INT8 variants: dyn (per tensor, every linear), "
                    "pc (per channel), pcnd (per channel, feed-forward down-projections fp32), "
                    "pcnh (pcnd, and the head fp32)")
    a = ap.parse_args()
    import onnxruntime as ort
    torch.backends.mha.set_fastpath_enabled(False)
    dev = torch.device("cpu")
    args = types.SimpleNamespace(run=a.run, repo=HF_REPO, local=None, data="verifier_v3full.json")
    base, tok, bank, _ = V._setup(args, dev)
    ver = V.load_v3(CKPT_DIR / a.ver / "verifier.pt", base, dev)
    g = Verifier3Graph(ver).eval()
    ps = passes(tok, bank, ver, a.n)
    ps.sort(key=lambda p: len(p["ids"]))
    ex = ps[len(ps) // 2]
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "verifier.onnx"
    with torch.no_grad():
        torch.onnx.export(g, graph_inputs(ex), path, input_names=INS, output_names=["logits"],
                          dynamic_axes=AXES, opset_version=OPSET, dynamo=False, external_data=True)
    print(f"exported {path} ({len(ps)} parity passes, {sum(len(p['slots']) for p in ps)} slots)", flush=True)
    paths = {"fp32": path}
    if a.int8:
        import onnx
        from onnxruntime.quantization import QuantType, quantize_dynamic
        nodes = [nd.name for nd in onnx.load(str(path), load_external_data=False).graph.node
                 if nd.op_type in ("MatMul", "Gemm")]
        for v in a.int8.split(","):
            excl = [] if v in ("dyn", "pc") else [x for x in nodes if "/mlp/Wo/" in x or (v == "pcnh" and x.startswith("/head/"))]
            paths[v] = a.out / f"verifier-{v}.onnx"
            quantize_dynamic(str(path), str(paths[v]), weight_type=QuantType.QInt8, per_channel=v != "dyn",
                             nodes_to_exclude=excl, use_external_data_format=False)
    sess = {k: ort.InferenceSession(str(v), providers=["CPUExecutionProvider"]) for k, v in paths.items()}
    stats = {k: {"max_abs": 0.0, "keep_changed": 0, "verdict_changed": 0, "max_p": 0.0} for k in sess}
    graph_diff, n = 0.0, 0
    for p in ps:
        x = graph_inputs(p)
        with torch.no_grad():
            ref = ver(V.collate([p], tok.pad_token_id, dev)).float()     # the trained module itself
            gx = g(*x)
        graph_diff = max(graph_diff, float((gx - ref).abs().max()))
        pr = torch.softmax(ref, -1).numpy()
        keep = 1 - V.coarse(pr)[:, 1] >= 0.6
        for k, s in sess.items():
            want = {i.name for i in s.get_inputs()}
            got = s.run(None, {nm: t.numpy() for nm, t in zip(INS, x) if nm in want})[0]
            q = torch.softmax(torch.from_numpy(got), -1).numpy()
            st = stats[k]
            st["max_abs"] = max(st["max_abs"], float(np.abs(got - ref.numpy()).max()))
            st["max_p"] = max(st["max_p"], float(np.abs(q - pr).max()))
            st["keep_changed"] += int(((1 - V.coarse(q)[:, 1] >= 0.6) != keep).sum())
            st["verdict_changed"] += int((q.argmax(1) != pr.argmax(1)).sum())
        n += len(p["slots"])
    print(f"graph against the trained module (PyTorch): max |logit diff| {graph_diff:.2e}")
    for k, st in stats.items():
        print(f"{k}: max |logit diff| {st['max_abs']:.2e}, max |p diff| {st['max_p']:.2e}; "
              f"kept/dropped at 0.6 changed {st['keep_changed']}/{n} ({st['keep_changed'] / n:.2%}), "
              f"verdict changed {st['verdict_changed']}/{n} ({st['verdict_changed'] / n:.2%})")
    meta = {"run": a.run, "verifier": a.ver, "form": "v3", "full": ver.own is not None, "budget": ver.budget,
            "cap": ver.cap, "max_pass": V.MAX_PASS, "verdicts": V.VERDICTS_K, "opset": OPSET,
            "inputs": INS, "parity": {"graph_vs_module": graph_diff, **stats, "slots": n}}
    # the relations it decides (as Extractor.use_verifier: the checkpoint's training data) and their bank texts
    from ..label_bank import load as load_bank
    from ..train.verifier import trained_relations
    ck = torch.load(CKPT_DIR / a.ver / "verifier.pt", map_location="cpu", weights_only=False)
    tr = sorted(trained_relations(ck.get("data", "verifier_v1.json")))
    desc = {r["name"]: r.get("description") or "" for r in load_bank()["relations"]}
    from ..bizconv_tpl import bank_extra
    desc = {**{n: x["description"] for n, x in bank_extra(desc).items()}, **desc}
    meta["trained"], meta["descriptions"] = tr, {n: desc.get(n, "") for n in tr}
    (a.out / "verifier_meta.json").write_text(json.dumps(meta, indent=1))
    for k, v in paths.items():
        print(f"  {v.name}: {v.stat().st_size / 1e6:.1f} MB" + (f" + {(v.parent / (v.name + '.data')).stat().st_size / 1e6:.1f} MB data"
                                                               if (v.parent / (v.name + '.data')).exists() else ""))
    return 0 if graph_diff < 2e-3 and stats["fp32"]["max_abs"] < 2e-3 else 1


if __name__ == "__main__":
    raise SystemExit(main())

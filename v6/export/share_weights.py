"""Store tensors once across a release's graphs: every initializer of a graph
that is byte-identical to one of a source graph's (the route graphs' base
encoder weights, the plain graph's) is pointed at the source graph's external
data file instead of being written again.

    uv run --extra export python -m v6.export.share_weights --release DIR [--pairs route_marker:plain,...]

Default pairs: each route encoder graph against ``plain`` in fp32, fp16
(``-fp16``) and q8e (``-q8e``). A source stored inside its ``.onnx`` (the q8e
graphs) is first rewritten with its tensors in ``<source>.onnx.data`` (same
graph, same values). The graph keeps its other tensors in its own
``<graph>.onnx.data``. Checks that the rewritten graph loads in onnxruntime
and gives the same outputs as before on a fixed input, and prints the bytes
saved.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

DEFAULT = [f"route_{g}{v}:plain{v}" for v in ("", "-fp16", "-q8e") for g in ("marker", "label")]


def _key(t) -> str:
    from onnx import numpy_helper
    a = numpy_helper.to_array(t)
    return f"{t.data_type}:{tuple(t.dims)}:{hashlib.sha1(a.tobytes()).hexdigest()}"


def _externalise(src: Path) -> None:
    """``src`` with every tensor of at least 1 KB in ``<src>.data`` (one file)."""
    import onnx
    m = onnx.load(str(src))
    data = src.with_name(src.name + ".data")
    if data.exists():
        data.unlink()
    onnx.save_model(m, str(src), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data.name, size_threshold=1024)
    data.chmod(0o644)


def _index(src: Path) -> dict[str, tuple[str, int, int]]:
    """key -> (location, offset, length) of ``src``'s externally stored tensors."""
    import onnx
    from onnx.external_data_helper import ExternalDataInfo, uses_external_data
    m = onnx.load(str(src), load_external_data=False)
    if not any(uses_external_data(t) for t in m.graph.initializer):
        _externalise(src)
        m = onnx.load(str(src), load_external_data=False)
    full = onnx.load(str(src))
    out = {}
    for t0, t in zip(m.graph.initializer, full.graph.initializer):
        if uses_external_data(t0):
            info = ExternalDataInfo(t0)
            out.setdefault(_key(t), (info.location, int(info.offset or 0), int(info.length)))
    return out


def _probe(path: Path):
    import numpy as np
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {}
    rng = np.random.default_rng(0)
    for i in s.get_inputs():
        shape = [d if isinstance(d, int) else 3 for d in i.shape]
        if "int64" in i.type:
            if i.name in ("men_ent", "ent_ids", "pair_h", "pair_t"):
                feed[i.name] = np.array([0, 1, 1], dtype=np.int64)[:shape[0]] if i.name != "ent_ids" else np.arange(2, dtype=np.int64)
            elif i.name == "men_pos":
                feed[i.name] = np.array([1, 3, 5], dtype=np.int64)
            elif "mask" in i.name:
                feed[i.name] = np.ones(shape, dtype=np.int64)
            else:
                feed[i.name] = rng.integers(5, 1000, size=shape).astype(np.int64)
        else:
            feed[i.name] = rng.standard_normal(shape).astype(np.float32)
    if "pair_h" in feed:
        feed["pair_h"], feed["pair_t"] = np.array([0, 1], dtype=np.int64), np.array([1, 0], dtype=np.int64)
        feed["men_ent"], feed["ent_ids"] = np.array([0, 1, 1], dtype=np.int64), np.arange(2, dtype=np.int64)
        feed["rm_input_ids"] = rng.integers(5, 1000, size=(1, 8)).astype(np.int64)
        feed["rm_attention_mask"] = np.ones((1, 8), dtype=np.int64)
    return s.run(None, feed)


def share(graph: Path, src: Path) -> int:
    import numpy as np
    import onnx
    from onnx.external_data_helper import set_external_data
    before = _probe(graph)
    idx = _index(src)
    m = onnx.load(str(graph))
    own = graph.with_name(graph.name + ".data")
    shared = 0
    for t in m.graph.initializer:
        k = _key(t)
        if k in idx:
            loc, off, n = idx[k]
            shared += n
            if not t.HasField("raw_data"):          # typed fields (float_data, ...): to raw bytes first
                from onnx import numpy_helper
                t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t), t.name))
            del t.external_data[:]
            set_external_data(t, location=loc, offset=off, length=n)
            t.ClearField("raw_data")
            t.data_location = onnx.TensorProto.EXTERNAL
    if own.exists():
        own.unlink()
    # tensors still holding raw data go to the graph's own file; the shared ones keep the source's
    onnx.save_model(m, str(graph), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=own.name, size_threshold=1024)
    if own.exists():
        own.chmod(0o644)
    after = _probe(graph)
    worst = max(float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)))) if np.asarray(a).size else 0.0
                for a, b in zip(before, after))
    rest = own.stat().st_size if own.exists() else 0
    print(f"{graph.name}: {shared / 1e6:.0f} MB now read from {src.name}'s data, {rest / 1e6:.0f} MB its own; "
          f"outputs before and after differ by at most {worst:.1e}", flush=True)
    return 0 if worst == 0.0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--pairs", default=",".join(DEFAULT), help="graph:source, comma-separated (missing ones skipped)")
    a = ap.parse_args()
    d = a.release / "onnx"
    bad = 0
    for p in a.pairs.split(","):
        g, s = p.split(":")
        if (d / f"{g}.onnx").exists() and (d / f"{s}.onnx").exists():
            bad |= share(d / f"{g}.onnx", d / f"{s}.onnx")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())

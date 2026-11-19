# uv run python -m v6.train.graft_type_labels OUT_DIR   (v8f3 -> v8f3t)
"""ettin-17m-s-v8f3t: v8f3 with the released tiny's label encoder and adapter
as its entity-type label path (--type-labels). Checks that every tensor of
the entity-typing path other than the label path is already the released
tiny's, then writes best.pt + best.metric for the new run."""
import json, sys, torch
from pathlib import Path
from huggingface_hub import hf_hub_download
R = "dragonscale-ai/kniv-v6-runs"
out = Path(sys.argv[1])
rel = torch.load(hf_hub_download(R, "ettin-17m-s-s30-coref/best.pt"), map_location="cpu", weights_only=False)
f3p = hf_hub_download(R, "ettin-17m-s-v8f3/best.pt")
f3 = torch.load(f3p, map_location="cpu", weights_only=False)
print("checkpoint keys:", list(f3))
A, B = rel["model"], f3["model"]
same = lambda k: k in A and k in B and torch.equal(A[k], B[k])
groups = {"encoder.": 0, "span.": 0, "mix.ent_span.": 0, "label_enc.": 0, "label_lora.": 0}
diff = {g: 0 for g in groups}
for k in B:
    for g in groups:
        if k.startswith(g):
            groups[g] += 1; diff[g] += not same(k)
print({g: f"{groups[g]} tensors, {diff[g]} differ from the released tiny" for g in groups})
assert groups["span."] and diff["encoder."] == diff["span."] == diff["mix.ent_span."] == 0, "typing path moved"
assert not any(k.startswith("type_label_") for k in B)
for k in list(A):
    if k.startswith(("label_enc.", "label_lora.")):
        B["type_" + k] = A[k].clone()
f3["model_config"] = dict(f3["model_config"], type_labels=True)
f3.setdefault("notes", []) if isinstance(f3, dict) else None
out.mkdir(parents=True, exist_ok=True)
torch.save(f3, out / "best.pt")
(out / "best.metric").write_text(Path(hf_hub_download(R, "ettin-17m-s-v8f3/best.metric")).read_text())
print("written", out / "best.pt", sum(k.startswith("type_label_") for k in B), "type-path tensors")

"""Stage the kniv training-data archive (train/, judges/, third_party/, eval/) as
hard links under one root, from the manifest; hub-only items come from their
local copies or data/train-all-hf/. Prints per-branch totals.

    python3 v6/data_release/stage_train_all.py <manifest.json> <stage root>
"""
import json, os, re, shutil, sys
from collections import Counter
from pathlib import Path

man, root = Path(sys.argv[1]), Path(sys.argv[2])
M = json.loads(man.read_text())
HF = Path("data/train-all-hf")
size, files, missing = Counter(), Counter(), []


def link(src: Path, dst: Path):
    if src.is_dir():
        for p in src.rglob("*"):
            if p.is_file() and ".cache" not in p.parts and "__pycache__" not in p.parts:
                link(p, dst / p.relative_to(src))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    b = dst.parts[len(root.parts)]
    size[b] += src.stat().st_size; files[b] += 1


def hf_local(e):
    if e.get("local_copy") and Path(e["local_copy"]).exists():
        return [(Path(e["local_copy"]), "")]
    s = e["src"]
    if s.startswith("hf-dataset://dragonscale-ai/kniv-corpus-en/"):
        return [(HF / "kniv-corpus-en" / s.split("kniv-corpus-en/", 1)[1].rstrip("/"), "")]
    if s.startswith("hf-dataset://DFKI-SLT/conll04"):
        return [(Path.home() / ".cache/huggingface/datasets/DFKI-SLT___conll04", "")]
    rel = s.split("kniv-v6-runs/", 1)[1]
    base = HF / "kniv-v6-runs"
    if "<run>" in rel:                               # wildcard: every downloaded file it matches
        pat = re.escape(rel).replace(re.escape("<run>"), "[^/]+").replace(r"\*", "[^/]*").replace(r"\|", "|")
        pat = pat.replace(r"\-ver3kd|\-ver3g|\-ver3own|\-ver3owng", "-ver3(kd|g|own|owng)")
        out = [(p, str(p.relative_to(base))) for p in base.rglob("*") if p.is_file() and re.search(pat, str(p.relative_to(base)))]
        if not out and "verifier" in rel:            # teacher soft targets
            out = [(p, str(p.relative_to(base))) for p in base.rglob("verifier_v3_teacher-*.json.gz")]
        return out
    return [(base / rel.rstrip("/"), "")]


for e in M:
    dest = root / e["dest"]
    if e["kind"] == "hf_remote":
        got = hf_local(e)
        for p, sub in got:
            if p.exists():
                link(p, dest / sub if sub else (dest if p.is_dir() else dest / p.name))
            else:
                missing.append(e["src"])
        if not got:
            missing.append(e["src"])
        continue
    src = Path(e["src"])
    if src.is_dir() and (e.get("include") or e.get("except")):
        names = e.get("include") or [p.name for p in src.iterdir() if p.name not in set(e["except"])]
        for n in names:
            if (src / n).exists():
                link(src / n, dest / n)
            else:
                missing.append(str(src / n))
    elif src.is_dir():
        link(src, dest)
    elif src.exists():
        link(src, dest / src.name if not dest.suffix else dest)
    else:
        missing.append(e["src"])
shutil.copy2(man, root / "manifest.json")
for b in sorted(size):
    print(f"{b:12s} {files[b]:7d} files {size[b] / 1e9:7.2f} GB")
print(f"total {sum(files.values())} files {sum(size.values()) / 1e9:.2f} GB; missing {len(missing)}")
for m in missing[:20]:
    print("  missing", m)

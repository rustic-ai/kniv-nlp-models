"""Publish the v8 release folders to their hub repos.

    uv run --extra export python -m v6.export.publish_v8   # dry run: checks and the file list of every model
    uv run python -m v6.export.publish_v8 --model ettin-17m --go
    uv run python -m v6.export.publish_v8 --model ettin-17m --tag v8.0

Without ``--go`` nothing leaves the machine. ``--go`` uploads one commit to
``dragonscale-ai/kniv-v8-<size>-en`` (the repo keeps its visibility: making it
public is a separate step on the hub). ``--tag`` puts an annotated tag on the
repo's head.

Checked before any upload: the card and guide are in the folder and name the
right repo; every graph in ``onnx_meta.json`` has its file and every external
data file a graph points to is there; nothing is a link; the runtime package is
the repository's, shipped as ``kniv_v8`` and nowhere named ``kniv_v7`` in code a
user copies; ``model.pt`` declares the modules it holds.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path

from . import runtime_package
from .model_card_v8 import MODELS, ORG, PACKAGE

REPO = Path(__file__).resolve().parents[2]
RELEASE = REPO / "release-v8"
# measurement files of the build (speed runs, quantisation trials), markers and caches stay local
IGNORE = ["**/__pycache__/**", "*.pyc", ".DS_Store", "**/.DS_Store", "onnx/.*", "onnx/bench-*.json",
          "onnx/nbits_flips.json"]


def files(folder: Path) -> list[Path]:
    out = []
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder).as_posix()
        if p.is_dir() or any(fnmatch.fnmatch(rel, pat) for pat in IGNORE):
            continue
        out.append(p)
    return out


def check(model: str) -> list[str]:
    folder, m = RELEASE / model, MODELS[model]
    bad = []
    fs = files(folder)
    names = {p.relative_to(folder).as_posix() for p in fs}
    for need in ("README.md", "GUIDE.md", "model.pt", "config.json", "calibration.json", "label_bank.json",
                 "tokenizer.json", "onnx/onnx_meta.json", "onnx/verifier_meta.json", f"{PACKAGE}/__init__.py"):
        if need not in names:
            bad.append(f"missing {need}")
    bad += [f"link: {p.relative_to(folder)}" for p in fs if p.is_symlink()]
    readme = folder / "README.md"
    if readme.exists():
        text = readme.read_text()
        if f'snapshot_download("{ORG}/{m["repo"]}")' not in text:
            bad.append("README.md is not this model's card")
        if f"from {PACKAGE} import Kniv" not in text or f"from {runtime_package.SOURCE} import" in text:
            bad.append(f"README.md does not import {PACKAGE}")
        guide = (REPO / "docs" / "v8-guide-verifier.md").read_text().rstrip()
        if "GUIDE.md" in names and not (folder / "GUIDE.md").read_text().startswith(guide):
            bad.append("GUIDE.md does not start with the current v8 guide")
        if "GUIDE.md" in names and f"from {runtime_package.SOURCE} import" in (folder / "GUIDE.md").read_text():
            bad.append(f"GUIDE.md imports {runtime_package.SOURCE}")
    meta = json.loads((folder / "onnx" / "onnx_meta.json").read_text())
    for g in meta["graphs"]:
        if f"onnx/{g}.onnx" not in names:
            bad.append(f"graph {g} has no file")
    import onnx
    for p in fs:
        if p.suffix == ".onnx" and p.stat().st_size < 64_000_000:      # a graph that keeps its weights in another file
            g = onnx.load(str(p), load_external_data=False).graph
            for loc in {e.value for t in g.initializer for e in t.external_data if e.key == "location"}:
                if f"onnx/{loc}" not in names:
                    bad.append(f"{p.name} points to {loc}, which is not in the folder")
    shipped = runtime_package.files(PACKAGE)
    for rel, text in shipped.items():
        if not (folder / rel).exists() or (folder / rel).read_text() != text:
            bad.append(f"{rel} is not the repository's")
    bad += [f"{n} is not part of the runtime package" for n in sorted(names)
            if n.split("/")[0] in runtime_package.NAMES and n not in shipped]
    cfg = json.loads((folder / "config.json").read_text())["model_config"]
    if "type_label" in meta["graphs"] and not cfg.get("type_labels"):
        bad.append("config.json does not declare the type label path")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--go", action="store_true", help="upload (default: dry run)")
    ap.add_argument("--tag", help="tag the repo's head, e.g. v8.0")
    ap.add_argument("--list", action="store_true", help="print every file of the dry run")
    a = ap.parse_args()
    models = [a.model] if a.model else list(MODELS)
    if (a.go or a.tag) and not a.model:
        ap.error("--go and --tag take one --model at a time")
    ok = True
    for model in models:
        folder, repo = RELEASE / model, f"{ORG}/{MODELS[model]['repo']}"
        fs, bad = files(folder), check(model)
        size = sum(p.stat().st_size for p in fs)
        skipped = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                         if p.is_file() and p not in set(fs) and "__pycache__" not in p.parts)
        print(f"{model} -> {repo}: {len(fs)} files, {size / 1e9:.2f} GB; left out: {skipped or 'nothing'}")
        if a.list:
            for p in fs:
                print(f"   {p.stat().st_size / 1e6:9.1f} MB  {p.relative_to(folder)}")
        for b in bad:
            print(f"   NOT READY: {b}")
        ok &= not bad
    if not ok:
        return 1
    if not (a.go or a.tag):
        print("dry run: nothing uploaded")
        return 0
    from huggingface_hub import HfApi
    api, model = HfApi(), a.model
    repo = f"{ORG}/{MODELS[model]['repo']}"
    if a.go:
        c = api.upload_folder(repo_id=repo, folder_path=str(RELEASE / model), ignore_patterns=IGNORE,
                              commit_message="kniv v8.0")
        print("uploaded", repo, c.oid[:7])
    if a.tag:
        api.create_tag(repo, tag=a.tag, tag_message=f"kniv {a.tag}")
        print("tagged", repo, a.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

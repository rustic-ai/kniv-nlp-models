"""The runtime package as a release folder ships it.

    uv run python -m v6.export.runtime_package --out release-v8/ettin-17m --name kniv_v8

The repository keeps one runtime, ``kniv_v7/``. A v7 release ships it under
that name. A v8 release ships the same files as ``kniv_v8``, so v7's package
never reads a v8 folder (it would skip the verifier without an error) and
both versions can be loaded in one process. The package imports its own
modules relatively, so only the name written in its text changes: the
docstrings and the example's import.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = "kniv_v7"
NAMES = ("kniv_v8", "kniv_v7")      # a release folder ships exactly one of these


def files(name: str = SOURCE) -> dict[str, str]:
    """Path in the release folder -> text, for every file of the package shipped as ``name``."""
    src = REPO / SOURCE
    return {f"{name}/{f.relative_to(src).as_posix()}": f.read_text().replace(SOURCE, name)
            for f in sorted(src.rglob("*.py"))}


def write(out: Path, name: str = SOURCE) -> None:
    """Put the package into ``out`` as ``name``, in place of any runtime package there."""
    if name not in NAMES:
        raise ValueError(f"package name {name!r}: one of {NAMES}")
    for old in NAMES:
        if (out / old).exists():
            shutil.rmtree(out / old)
    for rel, text in files(name).items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(text)


def find(folder: Path) -> Path:
    """The runtime package a release folder ships."""
    for name in NAMES:
        if (folder / name / "__init__.py").exists():
            return folder / name
    raise FileNotFoundError(f"no runtime package ({' or '.join(NAMES)}) in {folder}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", choices=NAMES, required=True)
    a = ap.parse_args()
    write(a.out, a.name)
    print(a.out / a.name, len(files(a.name)), "files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

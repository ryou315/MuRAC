"""Build and self-verify the sealed reviewer-driven V6 source-data ledger."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

LEDGER_NAME = "SHA256SUMS.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def build_ledger(root: Path) -> dict[str, str]:
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    symlinks = sorted(
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_symlink()
    )
    if symlinks:
        raise RuntimeError(f"reviewer-v6 source data must not contain symlinks: {symlinks}")
    files = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.name != LEDGER_NAME),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    if not files:
        raise RuntimeError("reviewer-v6 source-data directory is empty")
    hashes = {path.relative_to(root).as_posix(): sha256_file(path) for path in files}
    ledger = root / LEDGER_NAME
    ledger.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in hashes.items()),
        encoding="utf-8",
        newline="\n",
    )
    for name, expected in hashes.items():
        if sha256_file(root / name) != expected:
            raise RuntimeError(f"source-data ledger self-verification failed: {name}")
    return hashes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    hashes = build_ledger(args.root)
    print(f"hashed {len(hashes)} reviewer-v6 source-data files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

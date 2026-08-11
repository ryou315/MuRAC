"""Verify that a delivered source directory exactly matches a Git checkout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def run_git(repo: Path, *args: str, binary: bool = False) -> str | bytes:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=not binary,
    )
    return completed.stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--delivered-source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--required-commit", action="append", default=[])
    args = parser.parse_args()
    repo = args.repo.resolve()
    delivered = args.delivered_source.resolve()

    raw_files = run_git(repo, "ls-files", "--stage", "-z", binary=True)
    assert isinstance(raw_files, bytes)
    tracked_blobs: dict[str, str] = {}
    for entry in (value for value in raw_files.split(b"\0") if value):
        metadata, raw_path = entry.split(b"\t", maxsplit=1)
        _mode, blob, stage = metadata.decode("ascii").split()
        if stage != "0":
            raise ValueError(f"unmerged Git index entry: {raw_path!r}")
        tracked_blobs[raw_path.decode("utf-8")] = blob
    relative_paths = sorted(tracked_blobs)
    delivered_files = {
        path.relative_to(delivered).as_posix()
        for path in delivered.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }
    tracked_files = set(relative_paths)
    untracked_delivery_files = sorted(delivered_files - tracked_files)
    repo_only_files = sorted(tracked_files - delivered_files)
    head = str(run_git(repo, "rev-parse", "HEAD")).strip()
    rows: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for relative in sorted(delivered_files):
        checkout_path = repo / relative
        delivered_path = delivered / relative
        checkout_hash = sha256(checkout_path) if relative in tracked_files else None
        delivered_hash = sha256(delivered_path)
        matches = checkout_hash == delivered_hash
        delivered_blob = str(
            run_git(repo, "hash-object", str(delivered_path))
        ).strip()
        row = {
            "relative_path": relative,
            "commit": head,
            "commit_blob_sha1": tracked_blobs.get(relative),
            "delivered_blob_sha1": delivered_blob,
            "sha256": delivered_hash,
            "byte_identical": matches
            and tracked_blobs.get(relative) == delivered_blob,
        }
        rows.append(row)
        if not row["byte_identical"]:
            mismatches.append(row)
    required_commits: list[dict[str, Any]] = []
    for commit in args.required_commit:
        found = (
            subprocess.run(
                ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
                cwd=repo,
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        required_commits.append({"commit": commit, "found": found})

    status = str(run_git(repo, "status", "--porcelain")).strip()
    args.mapping.parent.mkdir(parents=True, exist_ok=True)
    with args.mapping.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    passed = (
        not mismatches
        and not untracked_delivery_files
        and not status
        and all(row["found"] for row in required_commits)
    )
    report = {
        "status": "pass" if passed else "fail",
        "verification_scope": (
            "Every file shipped in 05_REPRODUCIBILITY/source must be tracked at "
            "the checked-out commit and byte-identical. Repository-only paper and "
            "numeric-artifact paths are delivered elsewhere in the submission package."
        ),
        "head": head,
        "checkout_clean": not status,
        "repository_tracked_file_count": len(relative_paths),
        "delivered_source_file_count": len(delivered_files),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "untracked_delivery_file_count": len(untracked_delivery_files),
        "untracked_delivery_files": untracked_delivery_files,
        "repository_only_file_count": len(repo_only_files),
        "repository_only_files": repo_only_files,
        "required_commits": required_commits,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

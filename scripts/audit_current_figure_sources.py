"""Verify package-relative current sources and outputs for Figures 3 and 5."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def required(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"missing required current package path: {relative}")
    return path


def relative_records(root: Path, paths: list[Path]) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in paths
    ]


def audit(root: Path) -> dict[str, Any]:
    figure3_canonical = required(
        root,
        "04_SOURCE_DATA_AND_AUDIT/source_data/all_learned_policy_operating_curves_v5.csv",
    )
    figure3_copies = [
        required(root, relative)
        for relative in (
            "04_SOURCE_DATA_AND_AUDIT/source_data/figure3_policy_frontiers_source.csv",
            "02_EDITABLE_LATEX_SOURCE/figures/figure3_policy_frontiers_source.csv",
            "05_REPRODUCIBILITY/source/paper/figures/figure3_policy_frontiers_source.csv",
            "05_REPRODUCIBILITY/source/paper/source_data/current/"
            "all_learned_policy_operating_curves_v5.csv",
        )
    ]
    figure5_canonical = required(
        root, "04_SOURCE_DATA_AND_AUDIT/source_data/figure5_systems_source.csv"
    )
    figure5_copies = [
        required(root, relative)
        for relative in (
            "02_EDITABLE_LATEX_SOURCE/figures/figure5_systems_source.csv",
            "05_REPRODUCIBILITY/source/paper/figures/figure5_systems_source.csv",
            "05_REPRODUCIBILITY/source/paper/source_data/current/figure5_systems_source.csv",
        )
    ]
    figure5_outputs = [
        required(root, f"02_EDITABLE_LATEX_SOURCE/figures/figure5_systems.{suffix}")
        for suffix in ("pdf", "svg", "png", "tiff")
    ]

    figure3_hash = sha256(figure3_canonical)
    figure5_hash = sha256(figure5_canonical)
    if csv_rows(figure3_canonical) != 136:
        raise ValueError("Figure 3 canonical source is not the 136-point Route-B aggregate")
    for path in figure3_copies:
        if csv_rows(path) != 136 or sha256(path) != figure3_hash:
            raise ValueError(f"Figure 3 current-source drift: {path.relative_to(root)}")
    if csv_rows(figure5_canonical) != 20:
        raise ValueError("Figure 5 canonical source is not the 20-row systems source")
    for path in figure5_copies:
        if csv_rows(path) != 20 or sha256(path) != figure5_hash:
            raise ValueError(f"Figure 5 current-source drift: {path.relative_to(root)}")

    figure3_manifest_path = required(
        root, "REVISION_CONTROL/FIGURE3_BUILD_MANIFEST_V5.json"
    )
    figure3_manifest = load_json(figure3_manifest_path)
    expected_figure3_source = figure3_canonical.relative_to(root).as_posix()
    if Path(figure3_manifest["source"]).name != figure3_canonical.name:
        raise ValueError("Figure 3 manifest does not name the canonical source file")
    if figure3_manifest["source_sha256"] != figure3_hash:
        raise ValueError("Figure 3 manifest canonical hash mismatch")
    if figure3_manifest.get("point_count") != 136 or figure3_manifest.get(
        "selected_point_count"
    ) != 24:
        raise ValueError("Figure 3 manifest point/selection count mismatch")

    known_figure3 = {figure3_canonical, *figure3_copies}
    unmapped_figure3 = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*figure3*source*.csv")
        if "legacy" not in {part.lower() for part in path.parts}
        and "withdrawn" not in {part.lower() for part in path.parts}
        and path not in known_figure3
    ]
    if unmapped_figure3:
        raise ValueError(f"unmapped current-looking Figure 3 sources: {unmapped_figure3}")

    report = {
        "status": "pass",
        "path_policy": "all machine-readable paths are package-relative and required",
        "temporary_or_package_external_path_count": 0,
        "figure3": {
            "canonical": expected_figure3_source,
            "canonical_sha256": figure3_hash,
            "row_count": 136,
            "selected_point_count": 24,
            "required_byte_identical_current_copies": relative_records(root, figure3_copies),
            "legacy_114_row_source_in_current_graph": False,
            "build_manifest": figure3_manifest_path.relative_to(root).as_posix(),
        },
        "figure5": {
            "canonical": figure5_canonical.relative_to(root).as_posix(),
            "canonical_sha256": figure5_hash,
            "row_count": 20,
            "required_byte_identical_current_copies": relative_records(root, figure5_copies),
            "current_outputs": relative_records(root, figure5_outputs),
        },
    }
    if "_source_git" in json.dumps(report):
        raise ValueError("package-external temporary path leaked into current audit")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.package_root.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

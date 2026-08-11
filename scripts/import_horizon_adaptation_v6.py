"""Validate and import only compact, text-free V6 horizon evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

HORIZON_PROTOCOL_SHA256 = "18df7a2455453cb3d9c631177d6848462795975107601c43c7159c3f487ca559"
HORIZON_CODE_COMMIT = "54b62083d82754bec2eadf5da38f5ee09000a994"
MODELS = ("qwen3-8b", "deepseek-r1-distill-llama-8b")
HORIZONS = (1024, 2048, 4096)
FORBIDDEN_CONTENT_KEYS = {
    "answer",
    "checkpoints",
    "generated_text",
    "generation",
    "gold_answer",
    "problem",
    "prompt",
    "question",
    "reasoning_text",
    "solution",
    "trajectory_text",
    "trajectory_token_ids",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def nested_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key).lower())
            keys.update(nested_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(nested_keys(child))
    return keys


def require_safe_json(path: Path) -> dict[str, Any]:
    value = load_json(path)
    forbidden = nested_keys(value) & FORBIDDEN_CONTENT_KEYS
    if forbidden:
        raise RuntimeError(
            f"restricted content keys in compact evidence: {path}: {sorted(forbidden)}"
        )
    return value


def require_file(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"artifact path escapes root: {relative}")
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    if path.stat().st_size > 50 * 1024 * 1024:
        raise RuntimeError(f"compact evidence file exceeds 50 MiB: {relative}")
    return path


def validate_start_gate(path: Path, manifest_path: Path) -> dict[str, Any]:
    gate = require_safe_json(path)
    cohort = gate.get("cohort_audit", {})
    valid = (
        gate.get("status") == "locked_before_horizon_adaptation_outcomes"
        and gate.get("code_commit") == HORIZON_CODE_COMMIT
        and gate.get("manifest_sha256") == HORIZON_PROTOCOL_SHA256
        and sha256_file(manifest_path) == HORIZON_PROTOCOL_SHA256
        and cohort.get("status") == "ok"
        and cohort.get("selected_item_count") == 500
        and cohort.get("role_counts")
        == {
            "probe_train": 281,
            "probe_validation": 75,
            "calibration": 62,
            "evaluation": 82,
        }
        and cohort.get("math500_question_overlap_count") == 0
        and cohort.get("confirmation_question_overlap_count") == 0
        and cohort.get("question_text_exported") is False
    )
    if not valid:
        raise RuntimeError("horizon start gate does not match the frozen protocol")
    return gate


def validate_orchestration(path: Path, start_gate_path: Path) -> dict[str, Any]:
    value = require_safe_json(path)
    views = value.get("view_summaries", {})
    valid_views = True
    for split in ("development", "final"):
        summaries = views.get(split, {})
        valid_views = valid_views and len(summaries) == 6
        for summary in summaries.values():
            removed = summary.get("future_information_removed", {})
            valid_views = (
                valid_views
                and summary.get("status") == "ok"
                and summary.get("code_commit") == HORIZON_CODE_COMMIT
                and summary.get("trajectory_count") == 1000
                and all(removed.values())
                and len(removed) == 4
            )
    valid = (
        value.get("status") == "ok"
        and value.get("code_commit") == HORIZON_CODE_COMMIT
        and value.get("manifest_sha256") == HORIZON_PROTOCOL_SHA256
        and value.get("start_gate_sha256") == sha256_file(start_gate_path)
        and value.get("expected_controller_units") == 60
        and len(value.get("collection_results", [])) == 16
        and len(value.get("feature_results", [])) == 16
        and len(value.get("reliability_results", [])) == 16
        and len(value.get("training_results", [])) == 60
        and len(value.get("margin_results", [])) == 6
        and len(value.get("evaluation_results", [])) == 60
        and value.get("base_model_generation_invoked") is True
        and value.get("final_test_margin_calibration_invoked") is False
        and valid_views
    )
    if not valid:
        raise RuntimeError("horizon orchestration summary failed acceptance checks")
    return value


def validate_analysis(path: Path, orchestration_path: Path) -> dict[str, Any]:
    value = require_safe_json(path)
    jobs = value.get("jobs", {})
    expected_jobs = {f"{model}/horizon-{horizon}" for model in MODELS for horizon in HORIZONS}
    jobs_valid = set(jobs) == expected_jobs
    for job in jobs.values():
        existence = job.get("existence", {})
        jobs_valid = (
            jobs_valid
            and existence.get("trajectory_count") == 1000
            and existence.get("item_count") == 500
            and len(job.get("per_seed", {})) == 5
        )
    valid = (
        value.get("status") == "ok"
        and value.get("analysis_code_commit") == HORIZON_CODE_COMMIT
        and value.get("manifest_sha256") == HORIZON_PROTOCOL_SHA256
        and value.get("orchestration_sha256") == sha256_file(orchestration_path)
        and jobs_valid
        and value.get("interpretation_contract", {}).get("separate_from_v5_zero_shot") is True
    )
    if not valid:
        raise RuntimeError("horizon analysis report failed acceptance checks")
    return value


def validate_margin(path: Path) -> dict[str, Any]:
    value = require_safe_json(path)
    margin = value.get("selected", {}).get("stop_margin")
    valid = (
        value.get("status") == "ok"
        and value.get("code_commit") == HORIZON_CODE_COMMIT
        and value.get("selection_split") == "development_calibration_only"
        and value.get("test_outcomes_accessed") is False
        and value.get("calibration_item_count") == 62
        and value.get("calibration_trajectory_count") == 124
        and value.get("lambda_cost") == 0.8
        and value.get("lambda_damage") == 0.5
        and value.get("fixed_budget_tokens") == 1024.0
        and isinstance(margin, int | float)
        and math.isfinite(float(margin))
    )
    if not valid:
        raise RuntimeError(f"horizon common-margin report failed acceptance checks: {path}")
    return value


def validate_csv(path: Path, *, expected_rows: int | tuple[int, int]) -> None:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = {str(value) for value in reader.fieldnames or []}
        rows = list(reader)
    forbidden = headers & FORBIDDEN_CONTENT_KEYS
    if forbidden:
        raise RuntimeError(f"restricted columns in compact CSV: {path}: {sorted(forbidden)}")
    if isinstance(expected_rows, tuple):
        valid_count = expected_rows[0] <= len(rows) <= expected_rows[1]
    else:
        valid_count = len(rows) == expected_rows
    if not valid_count:
        raise RuntimeError(f"unexpected compact CSV row count: {path}: {len(rows)}")


def expected_compact_paths() -> set[str]:
    paths = {
        "horizon_adaptation_v6.yaml",
        "START_GATE.json",
        "orchestration_summary.json",
        "horizon_adaptation_report.json",
        "horizon_primary_operating_points.csv",
        "horizon_full_minus_disabled.csv",
        "horizon_damage_predictability.csv",
        "horizon_adaptation_summary.txt",
    }
    paths.update(
        f"margins/{model}/horizon-{horizon}/common_margin_report.json"
        for model in MODELS
        for horizon in HORIZONS
    )
    return paths


def validate_imported_compact(destination: Path) -> dict[str, Any]:
    destination = destination.resolve()
    if not destination.is_dir():
        raise NotADirectoryError(destination)
    symlinks = {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_symlink()
    }
    if symlinks:
        raise RuntimeError(
            f"compact horizon import contains symlinks: {sorted(symlinks)}"
        )
    import_manifest = require_safe_json(destination / "IMPORT_MANIFEST.json")
    entries = import_manifest.get("files", [])
    expected_paths = expected_compact_paths()
    expected_tree = expected_paths | {"IMPORT_MANIFEST.json"}
    actual_tree = {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file()
    }
    valid_header = (
        import_manifest.get("status") == "ok"
        and import_manifest.get("horizon_protocol_sha256") == HORIZON_PROTOCOL_SHA256
        and import_manifest.get("horizon_code_commit") == HORIZON_CODE_COMMIT
        and import_manifest.get("imported_file_count") == len(expected_paths)
        and import_manifest.get("restricted_content_exported") is False
        and isinstance(entries, list)
        and {str(entry.get("path")) for entry in entries} == expected_paths
        and actual_tree == expected_tree
    )
    if not valid_header:
        raise RuntimeError("compact horizon import manifest failed acceptance checks")
    for entry in entries:
        relative = str(entry["path"])
        path = require_file(destination, relative)
        if sha256_file(path) != entry.get("sha256"):
            raise RuntimeError(f"compact horizon import hash mismatch: {relative}")
        if path.stat().st_size != entry.get("bytes"):
            raise RuntimeError(f"compact horizon import size mismatch: {relative}")

    manifest = destination / "horizon_adaptation_v6.yaml"
    start_gate = destination / "START_GATE.json"
    orchestration = destination / "orchestration_summary.json"
    report = destination / "horizon_adaptation_report.json"
    validate_start_gate(start_gate, manifest)
    validate_orchestration(orchestration, start_gate)
    validate_analysis(report, orchestration)
    validate_csv(destination / "horizon_primary_operating_points.csv", expected_rows=60)
    validate_csv(destination / "horizon_full_minus_disabled.csv", expected_rows=180)
    validate_csv(
        destination / "horizon_damage_predictability.csv",
        expected_rows=(90, 150),
    )
    expected_summary = (
        "Horizon-adapted and historical zero-shot results are separate estimands.\n"
        "Existence, predictability, and exploitability are not interchangeable.\n"
    )
    if (destination / "horizon_adaptation_summary.txt").read_text(
        encoding="utf-8"
    ) != expected_summary:
        raise RuntimeError("compact horizon interpretation summary changed")
    for model in MODELS:
        for horizon in HORIZONS:
            validate_margin(
                destination / "margins" / model / f"horizon-{horizon}" / "common_margin_report.json"
            )
    return import_manifest


def import_compact(artifact_root: Path, manifest_path: Path, destination: Path) -> dict[str, Any]:
    artifact_root = artifact_root.resolve()
    manifest_path = manifest_path.resolve()
    destination = destination.resolve()
    if not artifact_root.is_dir():
        raise NotADirectoryError(artifact_root)
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise FileNotFoundError(manifest_path)
    if destination.exists():
        raise FileExistsError(destination)

    start_gate = require_file(artifact_root, "START_GATE.json")
    orchestration = require_file(artifact_root, "orchestrator/orchestration_summary.json")
    report = require_file(artifact_root, "analysis/horizon_adaptation_report.json")
    validate_start_gate(start_gate, manifest_path)
    validate_orchestration(orchestration, start_gate)
    validate_analysis(report, orchestration)

    copy_specs: list[tuple[Path, str]] = [
        (manifest_path, "horizon_adaptation_v6.yaml"),
        (start_gate, "START_GATE.json"),
        (orchestration, "orchestration_summary.json"),
        (report, "horizon_adaptation_report.json"),
    ]
    analysis_csvs = (
        ("horizon_primary_operating_points.csv", 60),
        ("horizon_full_minus_disabled.csv", 180),
        ("horizon_damage_predictability.csv", (90, 150)),
    )
    for name, expected_rows in analysis_csvs:
        path = require_file(artifact_root, f"analysis/{name}")
        validate_csv(path, expected_rows=expected_rows)
        copy_specs.append((path, name))
    summary = require_file(artifact_root, "analysis/horizon_adaptation_summary.txt")
    copy_specs.append((summary, "horizon_adaptation_summary.txt"))
    for model in MODELS:
        for horizon in HORIZONS:
            relative = f"margins/{model}/horizon-{horizon}/common_margin_report.json"
            path = require_file(artifact_root, relative)
            validate_margin(path)
            copy_specs.append((path, relative))

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".horizon-adaptation-import-", dir=destination.parent))
    committed = False
    try:
        entries = []
        for source, relative in copy_specs:
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            entries.append(
                {
                    "path": relative,
                    "sha256": sha256_file(target),
                    "bytes": target.stat().st_size,
                }
            )
        import_manifest = {
            "status": "ok",
            "horizon_protocol_sha256": HORIZON_PROTOCOL_SHA256,
            "horizon_code_commit": HORIZON_CODE_COMMIT,
            "imported_file_count": len(entries),
            "restricted_content_exported": False,
            "files": entries,
        }
        (staging / "IMPORT_MANIFEST.json").write_text(
            json.dumps(import_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        validate_imported_compact(staging)
        staging.replace(destination)
        committed = True
        return import_manifest
    finally:
        if not committed and staging.exists():
            shutil.rmtree(staging)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    result = import_compact(args.artifact_root, args.manifest, args.destination)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Validate and import compact V6 horizon matched-frontier evidence."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

HORIZON_FRONTIER_PROTOCOL_SHA256 = (
    "9201a1ee33450ca77b01233fc312cbc6f297e16454f07da2b2cd5c04d7ee8a34"
)
HORIZON_FRONTIER_CODE_COMMIT = "61c90d13b646cb6174bdb07f07413fd589d04c89"
HORIZON_PROTOCOL_SHA256 = "18df7a2455453cb3d9c631177d6848462795975107601c43c7159c3f487ca559"
MODELS = ("qwen3-8b", "deepseek-r1-distill-llama-8b")
HORIZONS = (1024, 2048, 4096)
SEEDS = (20260804, 20260811, 20260818, 20260825, 20260901)
FORBIDDEN_CONTENT_KEYS = {
    "answer",
    "checkpoints",
    "generated_text",
    "generation",
    "gold_answer",
    "hidden",
    "problem",
    "prompt",
    "question",
    "reasoning_text",
    "solution",
    "token_ids",
    "trajectory_text",
    "trajectory_token_ids",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _nested_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key).lower())
            keys.update(_nested_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(_nested_keys(child))
    return keys


def safe_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    forbidden = _nested_keys(value) & FORBIDDEN_CONTENT_KEYS
    if forbidden:
        raise RuntimeError(f"restricted content keys in {path}: {sorted(forbidden)}")
    return value


def require_file(root: Path, relative: str, *, max_mib: int = 50) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"artifact path escapes root: {relative}")
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    if path.stat().st_size > max_mib * 1024 * 1024:
        raise RuntimeError(f"compact evidence file exceeds {max_mib} MiB: {relative}")
    return path


def validate_csv(path: Path, *, minimum: int, maximum: int) -> int:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = {str(value).lower() for value in reader.fieldnames or []}
        rows = list(reader)
    forbidden = headers & FORBIDDEN_CONTENT_KEYS
    if forbidden:
        raise RuntimeError(f"restricted columns in {path}: {sorted(forbidden)}")
    if not minimum <= len(rows) <= maximum:
        raise RuntimeError(f"unexpected row count in {path}: {len(rows)}")
    return len(rows)


def validate_policy_gzip(path: Path) -> int:
    count = 0
    with gzip.open(path, mode="rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError("matched policy gzip contains a non-object row")
            forbidden = _nested_keys(value) & FORBIDDEN_CONTENT_KEYS
            if forbidden:
                raise RuntimeError(
                    f"restricted row keys in matched policy gzip: {sorted(forbidden)}"
                )
            count += 1
    if count < 60000 or count % 1000 != 0:
        raise RuntimeError(f"matched policy row support is invalid: {count}")
    return count


def expected_paths() -> set[str]:
    return {
        "horizon_matched_frontier_v6.yaml",
        "score_replay/START_GATE.json",
        "score_replay/orchestration_summary.json",
        "horizon_matched_token_summary.csv",
        "horizon_matched_accuracy_summary.csv",
        "horizon_pareto_summary.json",
        "horizon_matched_policy_rows.jsonl.gz",
        "horizon_matched_frontier_report.json",
        "input_output_sha256.json",
    }


def _validate_start_gate(path: Path, protocol: Path) -> dict[str, Any]:
    value = safe_json(path)
    valid = (
        value.get("status") == "locked_before_horizon_frontier_outcome_analysis"
        and value.get("code_commit") == HORIZON_FRONTIER_CODE_COMMIT
        and value.get("protocol_sha256") == HORIZON_FRONTIER_PROTOCOL_SHA256
        and sha256_file(protocol) == HORIZON_FRONTIER_PROTOCOL_SHA256
        and value.get("base_model_generation_allowed") is False
        and value.get("interpolation_allowed") is False
        and value.get("extrapolation_allowed") is False
    )
    if not valid:
        raise RuntimeError("horizon-frontier start gate failed acceptance")
    return value


def _validate_orchestration(path: Path, start_gate: Path) -> dict[str, Any]:
    value = safe_json(path)
    units = value.get("units", [])
    observed = {
        (str(row.get("model")), int(row.get("horizon", 0)), int(row.get("training_seed", 0)))
        for row in units
    }
    expected = {
        (model, horizon, seed)
        for model in MODELS
        for horizon in HORIZONS
        for seed in SEEDS
    }
    units_valid = len(units) == 30 and observed == expected
    for unit in units:
        units_valid = (
            units_valid
            and unit.get("status") == "ok"
            and unit.get("item_count") == 500
            and unit.get("trajectory_count") == 1000
            and unit.get("protocol_sha256") == HORIZON_FRONTIER_PROTOCOL_SHA256
            and unit.get("horizon_protocol_sha256") == HORIZON_PROTOCOL_SHA256
            and unit.get("base_model_generation_invoked") is False
            and unit.get("restricted_content_exported") is False
        )
    valid = (
        value.get("status") == "ok"
        and value.get("code_commit") == HORIZON_FRONTIER_CODE_COMMIT
        and value.get("protocol_sha256") == HORIZON_FRONTIER_PROTOCOL_SHA256
        and value.get("start_gate_sha256") == sha256_file(start_gate)
        and value.get("expected_unit_count") == 30
        and value.get("completed_unit_count") == 30
        and value.get("base_model_generation_invoked") is False
        and units_valid
    )
    if not valid:
        raise RuntimeError("horizon-frontier orchestration failed acceptance")
    return value


def _validate_analysis(path: Path, orchestration: Path) -> dict[str, Any]:
    value = safe_json(path)
    overlap = value.get("overlap", {})
    expected_panels = {
        f"{model}/horizon-{horizon}" for model in MODELS for horizon in HORIZONS
    }
    summaries = value.get("training_seed_effect_summaries", {})
    required = {
        (
            f"matched_token/{model}/horizon-{horizon}/overlap_50_percent/"
            "murac-full_minus_murac-damage-disabled/correct"
        )
        for model in MODELS
        for horizon in HORIZONS
    }
    contract = value.get("interpretation_contract", {})
    valid = (
        value.get("status") == "ok"
        and value.get("analysis_code_commit") == HORIZON_FRONTIER_CODE_COMMIT
        and value.get("protocol_sha256") == HORIZON_FRONTIER_PROTOCOL_SHA256
        and value.get("score_orchestration_sha256") == sha256_file(orchestration)
        and set(overlap) == expected_panels
        and required <= set(summaries)
        and contract.get("same_margin_is_not_same_operating_point") is True
        and contract.get("interpolation_used") is False
        and contract.get("extrapolation_used") is False
        and contract.get("unmatched_strict_caliper_rows_are_na") is True
        and contract.get("training_seeds_analyzed_separately") is True
        and contract.get("historical_zero_shot_is_separate") is True
    )
    if not valid:
        raise RuntimeError("horizon matched-frontier analysis failed acceptance")
    return value


def validate_imported(destination: Path) -> dict[str, Any]:
    destination = destination.resolve()
    if not destination.is_dir():
        raise NotADirectoryError(destination)
    symlinks = {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_symlink()
    }
    if symlinks:
        raise RuntimeError(f"horizon-frontier import contains symlinks: {sorted(symlinks)}")
    manifest = safe_json(destination / "IMPORT_MANIFEST.json")
    entries = manifest.get("files", [])
    expected = expected_paths()
    actual = {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file()
    }
    valid = (
        manifest.get("status") == "ok"
        and manifest.get("protocol_sha256") == HORIZON_FRONTIER_PROTOCOL_SHA256
        and manifest.get("code_commit") == HORIZON_FRONTIER_CODE_COMMIT
        and manifest.get("imported_file_count") == len(expected)
        and manifest.get("restricted_content_exported") is False
        and {str(row.get("path")) for row in entries} == expected
        and actual == expected | {"IMPORT_MANIFEST.json"}
    )
    if not valid:
        raise RuntimeError("horizon-frontier import manifest failed acceptance")
    for entry in entries:
        path = require_file(destination, str(entry["path"]), max_mib=100)
        if sha256_file(path) != entry.get("sha256") or path.stat().st_size != entry.get("bytes"):
            raise RuntimeError(f"horizon-frontier imported byte mismatch: {entry['path']}")
    protocol = destination / "horizon_matched_frontier_v6.yaml"
    start_gate = destination / "score_replay/START_GATE.json"
    orchestration = destination / "score_replay/orchestration_summary.json"
    report = destination / "horizon_matched_frontier_report.json"
    _validate_start_gate(start_gate, protocol)
    _validate_orchestration(orchestration, start_gate)
    _validate_analysis(report, orchestration)
    validate_csv(destination / "horizon_matched_token_summary.csv", minimum=180, maximum=180)
    validate_csv(destination / "horizon_matched_accuracy_summary.csv", minimum=60, maximum=1500)
    pareto = safe_json(destination / "horizon_pareto_summary.json")
    if pareto.get("status") != "ok" or len(pareto.get("panels", {})) != 30:
        raise RuntimeError("horizon Pareto summary is incomplete")
    validate_policy_gzip(destination / "horizon_matched_policy_rows.jsonl.gz")
    seal = safe_json(destination / "input_output_sha256.json")
    expected_outputs = {
        "horizon_matched_token_summary.csv",
        "horizon_matched_accuracy_summary.csv",
        "horizon_pareto_summary.json",
        "horizon_matched_policy_rows.jsonl.gz",
        "horizon_matched_frontier_report.json",
    }
    if (
        seal.get("status") != "ok"
        or seal.get("protocol_sha256") != HORIZON_FRONTIER_PROTOCOL_SHA256
        or seal.get("code_commit") != HORIZON_FRONTIER_CODE_COMMIT
        or set(seal.get("outputs", {})) != expected_outputs
    ):
        raise RuntimeError("horizon-frontier analysis seal is incomplete")
    return manifest


def import_compact(
    protocol: Path,
    score_root: Path,
    analysis_root: Path,
    destination: Path,
) -> dict[str, Any]:
    protocol = protocol.resolve()
    score_root = score_root.resolve()
    analysis_root = analysis_root.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    start_gate = require_file(score_root, "START_GATE.json")
    orchestration = require_file(score_root, "orchestration_summary.json")
    _validate_start_gate(start_gate, protocol)
    _validate_orchestration(orchestration, start_gate)
    report = require_file(analysis_root, "horizon_matched_frontier_report.json")
    _validate_analysis(report, orchestration)
    copy_specs = [
        (protocol, "horizon_matched_frontier_v6.yaml"),
        (start_gate, "score_replay/START_GATE.json"),
        (orchestration, "score_replay/orchestration_summary.json"),
        (report, "horizon_matched_frontier_report.json"),
    ]
    for name, minimum, maximum in (
        ("horizon_matched_token_summary.csv", 180, 180),
        ("horizon_matched_accuracy_summary.csv", 60, 1500),
    ):
        path = require_file(analysis_root, name)
        validate_csv(path, minimum=minimum, maximum=maximum)
        copy_specs.append((path, name))
    pareto = require_file(analysis_root, "horizon_pareto_summary.json")
    if len(safe_json(pareto).get("panels", {})) != 30:
        raise RuntimeError("horizon Pareto summary is incomplete")
    copy_specs.append((pareto, pareto.name))
    policy = require_file(
        analysis_root, "horizon_matched_policy_rows.jsonl.gz", max_mib=100
    )
    validate_policy_gzip(policy)
    copy_specs.append((policy, policy.name))
    seal = require_file(analysis_root, "input_output_sha256.json")
    safe_json(seal)
    copy_specs.append((seal, seal.name))

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".horizon-frontier-import-", dir=destination.parent))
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
            "protocol_sha256": HORIZON_FRONTIER_PROTOCOL_SHA256,
            "code_commit": HORIZON_FRONTIER_CODE_COMMIT,
            "imported_file_count": len(entries),
            "restricted_content_exported": False,
            "files": entries,
        }
        (staging / "IMPORT_MANIFEST.json").write_text(
            json.dumps(import_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        validate_imported(staging)
        staging.replace(destination)
        committed = True
        return import_manifest
    finally:
        if not committed and staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--score-root", required=True, type=Path)
    parser.add_argument("--analysis-root", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = import_compact(
        args.protocol,
        args.score_root,
        args.analysis_root,
        args.destination,
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

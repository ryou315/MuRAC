from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from scripts.import_horizon_frontier_v6 import (
    HORIZON_FRONTIER_CODE_COMMIT,
    HORIZON_FRONTIER_PROTOCOL_SHA256,
    HORIZON_PROTOCOL_SHA256,
    HORIZONS,
    MODELS,
    SEEDS,
    import_compact,
    sha256_file,
    validate_imported,
    validate_policy_gzip,
)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_csv(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "horizon", "controller"])
        writer.writeheader()
        for index in range(count):
            writer.writerow(
                {
                    "model": MODELS[index % len(MODELS)],
                    "horizon": HORIZONS[index % len(HORIZONS)],
                    "controller": "murac-full",
                }
            )


def build_fixture(score_root: Path, analysis_root: Path, protocol: Path) -> None:
    gate = {
        "status": "locked_before_horizon_frontier_outcome_analysis",
        "code_commit": HORIZON_FRONTIER_CODE_COMMIT,
        "protocol_sha256": HORIZON_FRONTIER_PROTOCOL_SHA256,
        "base_model_generation_allowed": False,
        "interpolation_allowed": False,
        "extrapolation_allowed": False,
    }
    gate_path = score_root / "START_GATE.json"
    write_json(gate_path, gate)
    units = [
        {
            "status": "ok",
            "model": model,
            "horizon": horizon,
            "training_seed": seed,
            "item_count": 500,
            "trajectory_count": 1000,
            "protocol_sha256": HORIZON_FRONTIER_PROTOCOL_SHA256,
            "horizon_protocol_sha256": HORIZON_PROTOCOL_SHA256,
            "base_model_generation_invoked": False,
            "restricted_content_exported": False,
        }
        for model in MODELS
        for horizon in HORIZONS
        for seed in SEEDS
    ]
    orchestration = {
        "status": "ok",
        "code_commit": HORIZON_FRONTIER_CODE_COMMIT,
        "protocol_sha256": HORIZON_FRONTIER_PROTOCOL_SHA256,
        "start_gate_sha256": sha256_file(gate_path),
        "expected_unit_count": 30,
        "completed_unit_count": 30,
        "base_model_generation_invoked": False,
        "units": units,
    }
    orchestration_path = score_root / "orchestration_summary.json"
    write_json(orchestration_path, orchestration)
    overlap = {
        f"{model}/horizon-{horizon}": {
            "token_overlap": {"lower": 100.0, "upper": 200.0},
            "accuracy_overlap": {"lower": 0.5, "upper": 0.6},
        }
        for model in MODELS
        for horizon in HORIZONS
    }
    summaries = {
        (
            f"matched_token/{model}/horizon-{horizon}/overlap_50_percent/"
            "murac-full_minus_murac-damage-disabled/correct"
        ): {
            "defined_seed_count": 0,
            "mean": None,
            "sample_sd": None,
            "min": None,
            "max": None,
        }
        for model in MODELS
        for horizon in HORIZONS
    }
    report = {
        "status": "ok",
        "analysis_code_commit": HORIZON_FRONTIER_CODE_COMMIT,
        "protocol_sha256": HORIZON_FRONTIER_PROTOCOL_SHA256,
        "score_orchestration_sha256": sha256_file(orchestration_path),
        "overlap": overlap,
        "training_seed_effect_summaries": summaries,
        "interpretation_contract": {
            "same_margin_is_not_same_operating_point": True,
            "interpolation_used": False,
            "extrapolation_used": False,
            "unmatched_strict_caliper_rows_are_na": True,
            "training_seeds_analyzed_separately": True,
            "historical_zero_shot_is_separate": True,
        },
    }
    write_json(analysis_root / "horizon_matched_frontier_report.json", report)
    write_csv(analysis_root / "horizon_matched_token_summary.csv", 180)
    write_csv(analysis_root / "horizon_matched_accuracy_summary.csv", 60)
    write_json(
        analysis_root / "horizon_pareto_summary.json",
        {"status": "ok", "panels": {f"panel-{index}": {} for index in range(30)}},
    )
    policy_path = analysis_root / "horizon_matched_policy_rows.jsonl.gz"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    row = json.dumps({"item_id": "safe", "correct": True}) + "\n"
    with gzip.open(policy_path, "wt", encoding="utf-8") as handle:
        for _ in range(60000):
            handle.write(row)
    outputs = {
        name: "0" * 64
        for name in (
            "horizon_matched_token_summary.csv",
            "horizon_matched_accuracy_summary.csv",
            "horizon_pareto_summary.json",
            "horizon_matched_policy_rows.jsonl.gz",
            "horizon_matched_frontier_report.json",
        )
    }
    write_json(
        analysis_root / "input_output_sha256.json",
        {
            "status": "ok",
            "protocol_sha256": HORIZON_FRONTIER_PROTOCOL_SHA256,
            "code_commit": HORIZON_FRONTIER_CODE_COMMIT,
            "outputs": outputs,
        },
    )
    assert sha256_file(protocol) == HORIZON_FRONTIER_PROTOCOL_SHA256


def test_horizon_frontier_import_is_exact_and_hash_sealed(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    protocol = repo / "configs/experiment/reviewer_v6/horizon_matched_frontier_v6.yaml"
    score_root = tmp_path / "score"
    analysis_root = tmp_path / "analysis"
    build_fixture(score_root, analysis_root, protocol)
    destination = tmp_path / "accepted"

    manifest = import_compact(protocol, score_root, analysis_root, destination)

    assert manifest["status"] == "ok"
    assert manifest["imported_file_count"] == 9
    assert sum(path.is_file() for path in destination.rglob("*")) == 10
    assert validate_imported(destination)["restricted_content_exported"] is False


def test_horizon_frontier_import_rejects_unlisted_file(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    protocol = repo / "configs/experiment/reviewer_v6/horizon_matched_frontier_v6.yaml"
    score_root = tmp_path / "score"
    analysis_root = tmp_path / "analysis"
    build_fixture(score_root, analysis_root, protocol)
    destination = tmp_path / "accepted"
    import_compact(protocol, score_root, analysis_root, destination)
    (destination / "extra.txt").write_text("not sealed\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="import manifest failed"):
        validate_imported(destination)


def test_horizon_frontier_policy_gzip_rejects_restricted_keys(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"prompt": "must not pass"}) + "\n")

    with pytest.raises(RuntimeError, match="restricted row keys"):
        validate_policy_gzip(path)

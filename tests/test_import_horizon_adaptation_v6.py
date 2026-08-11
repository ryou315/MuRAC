from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.import_horizon_adaptation_v6 import (
    HORIZON_CODE_COMMIT,
    HORIZON_PROTOCOL_SHA256,
    HORIZONS,
    MODELS,
    import_compact,
    require_safe_json,
    sha256_file,
    validate_imported_compact,
)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_csv(path: Path, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "metric", "estimate"])
        writer.writeheader()
        for index in range(rows):
            writer.writerow({"model": "qwen3-8b", "metric": "correct", "estimate": index})


def build_fixture(root: Path, manifest: Path) -> None:
    gate = {
        "status": "locked_before_horizon_adaptation_outcomes",
        "code_commit": HORIZON_CODE_COMMIT,
        "manifest_sha256": HORIZON_PROTOCOL_SHA256,
        "cohort_audit": {
            "status": "ok",
            "selected_item_count": 500,
            "role_counts": {
                "probe_train": 281,
                "probe_validation": 75,
                "calibration": 62,
                "evaluation": 82,
            },
            "math500_question_overlap_count": 0,
            "confirmation_question_overlap_count": 0,
            "question_text_exported": False,
        },
    }
    gate_path = root / "START_GATE.json"
    write_json(gate_path, gate)
    view = {
        "status": "ok",
        "code_commit": HORIZON_CODE_COMMIT,
        "trajectory_count": 1000,
        "future_information_removed": {
            "trajectory_tokens_after_horizon": True,
            "trajectory_text_after_horizon": True,
            "feature_rows_after_horizon": True,
            "reliability_paths_after_horizon": True,
        },
    }
    orchestration = {
        "status": "ok",
        "code_commit": HORIZON_CODE_COMMIT,
        "manifest_sha256": sha256_file(manifest),
        "start_gate_sha256": sha256_file(gate_path),
        "expected_controller_units": 60,
        "collection_results": [{} for _ in range(16)],
        "feature_results": [{} for _ in range(16)],
        "reliability_results": [{} for _ in range(16)],
        "training_results": [{} for _ in range(60)],
        "margin_results": [{} for _ in range(6)],
        "evaluation_results": [{} for _ in range(60)],
        "base_model_generation_invoked": True,
        "final_test_margin_calibration_invoked": False,
        "view_summaries": {
            split: {f"{model}/{horizon}": view for model in MODELS for horizon in HORIZONS}
            for split in ("development", "final")
        },
    }
    orchestration_path = root / "orchestrator/orchestration_summary.json"
    write_json(orchestration_path, orchestration)
    jobs = {
        f"{model}/horizon-{horizon}": {
            "existence": {"trajectory_count": 1000, "item_count": 500},
            "per_seed": {str(seed): {} for seed in range(5)},
        }
        for model in MODELS
        for horizon in HORIZONS
    }
    write_json(
        root / "analysis/horizon_adaptation_report.json",
        {
            "status": "ok",
            "analysis_code_commit": HORIZON_CODE_COMMIT,
            "manifest_sha256": HORIZON_PROTOCOL_SHA256,
            "orchestration_sha256": sha256_file(orchestration_path),
            "jobs": jobs,
            "interpretation_contract": {"separate_from_v5_zero_shot": True},
        },
    )
    write_csv(root / "analysis/horizon_primary_operating_points.csv", 60)
    write_csv(root / "analysis/horizon_full_minus_disabled.csv", 180)
    write_csv(root / "analysis/horizon_damage_predictability.csv", 90)
    (root / "analysis/horizon_adaptation_summary.txt").write_text(
        "Horizon-adapted and historical zero-shot results are separate estimands.\n"
        "Existence, predictability, and exploitability are not interchangeable.\n",
        encoding="utf-8",
    )
    for model in MODELS:
        for horizon in HORIZONS:
            write_json(
                root / "margins" / model / f"horizon-{horizon}" / "common_margin_report.json",
                {
                    "status": "ok",
                    "code_commit": HORIZON_CODE_COMMIT,
                    "selection_split": "development_calibration_only",
                    "test_outcomes_accessed": False,
                    "calibration_item_count": 62,
                    "calibration_trajectory_count": 124,
                    "lambda_cost": 0.8,
                    "lambda_damage": 0.5,
                    "fixed_budget_tokens": 1024.0,
                    "selected": {"stop_margin": 0.25},
                },
            )
    write_json(
        root / "development/raw/not-for-export.json",
        {"question": "must never be copied"},
    )


def test_compact_import_is_allowlisted_and_hash_sealed(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    manifest = repo / "configs/experiment/reviewer_v6/horizon_adaptation_v6.yaml"
    artifact = tmp_path / "artifact"
    build_fixture(artifact, manifest)
    destination = tmp_path / "accepted"

    report = import_compact(artifact, manifest, destination)

    assert report["status"] == "ok"
    assert report["imported_file_count"] == 14
    assert report["restricted_content_exported"] is False
    assert (destination / "IMPORT_MANIFEST.json").is_file()
    assert not (destination / "development").exists()
    assert sum(path.is_file() for path in destination.rglob("*")) == 15
    assert validate_imported_compact(destination)["status"] == "ok"
    for entry in report["files"]:
        assert sha256_file(destination / entry["path"]) == entry["sha256"]


def test_compact_json_rejects_raw_content_keys(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.json"
    write_json(path, {"nested": {"prompt": "not admissible"}})

    with pytest.raises(RuntimeError, match="restricted content keys"):
        require_safe_json(path)


def test_compact_import_rejects_files_outside_the_exact_allowlist(
    tmp_path: Path,
) -> None:
    repo = Path(__file__).resolve().parents[1]
    manifest = repo / "configs/experiment/reviewer_v6/horizon_adaptation_v6.yaml"
    artifact = tmp_path / "artifact"
    build_fixture(artifact, manifest)
    destination = tmp_path / "accepted"
    import_compact(artifact, manifest, destination)
    (destination / "unexpected.txt").write_text(
        "not manifest-sealed\n", encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="import manifest failed"):
        validate_imported_compact(destination)

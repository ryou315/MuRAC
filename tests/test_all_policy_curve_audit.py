from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from murac.statistics.cluster_bootstrap import item_cluster_bootstrap
from murac.statistics.curve_reaggregation import summarize_curve_method_rows

SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_all_policy_curves.py"
SPEC = importlib.util.spec_from_file_location("audit_all_policy_curves", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _row(item: str, seed: int, value: float) -> dict[str, Any]:
    return {
        "item_id": item,
        "trajectory_seed": seed,
        "stop_index": int(value > 0),
        "reasoning_tokens": 128.0 + value,
        "total_tokens": 132.0 + value,
        "correct": value > 0,
        "negative_flip_incident": False,
        "positive_flip_capture": value > 1,
        "premature_stop_error": value < 0,
        "prevented_full_budget_damage": False,
    }


def _group(family: str = "lynx_fixed_probe") -> list[dict[str, str]]:
    selected_id = AUDIT.expected_selection(family, "qwen3-8b")
    method_ids = {
        "lynx_fixed_probe": ["lynx-c0.8", "lynx-c0.9", "lynx-c0.95"],
    }[family]
    rows = []
    for index, (parameter, threshold, window) in enumerate(sorted(AUDIT.EXPECTED_GRIDS[family])):
        method_id = method_ids[index]
        rows.append(
            {
                "tuning_parameter_value": parameter,
                "threshold": threshold,
                "persistence_window": window,
                "point_index": str(index),
                "selected": str(method_id == selected_id),
                "method_id": method_id,
                "selection_evidence_scope": "development_calibration_only",
            }
        )
    return rows


def _aggregate_point(summary: dict[str, Any]) -> dict[str, str]:
    point: dict[str, str] = {"method_id": "method-a", "method_rows_sha256": "hash"}
    for metric, columns in AUDIT.AGGREGATE_METRICS.items():
        for field, column in zip(("estimate", "lower", "upper"), columns, strict=True):
            point[column] = str(summary[metric][field])
    for event_name, prefix in AUDIT.EVENT_PREFIXES.items():
        exact = summary["sparse_event_item_sensitivity"][event_name]
        point[f"{prefix}_item_exact_estimate"] = str(exact["estimate"])
        point[f"{prefix}_item_exact_ci95_low"] = str(exact["lower"])
        point[f"{prefix}_item_exact_ci95_high"] = str(exact["upper"])
    return point


def test_vectorized_curve_reaggregation_matches_scalar_item_bootstrap() -> None:
    rows = [_row("a", 1, 1.0), _row("a", 2, 2.0), _row("b", 1, -1.0)]
    rebuilt = summarize_curve_method_rows(rows, resamples=100, seed=17)
    scalar_rows = [{"item_id": row["item_id"], "value": row["reasoning_tokens"]} for row in rows]
    scalar = item_cluster_bootstrap(
        scalar_rows,
        lambda values: sum(row["value"] for row in values) / len(values),
        resamples=100,
        seed=17,
    )
    assert rebuilt["reasoning_tokens"] == scalar


def test_missing_grid_point_fails_closed() -> None:
    with pytest.raises(ValueError, match="parameter grid"):
        AUDIT.validate_curve_group("qwen3-8b", "math500", "lynx_fixed_probe", _group()[:-1])


def test_two_selected_points_fail_closed() -> None:
    rows = _group()
    rows[1]["selected"] = "True"
    with pytest.raises(ValueError, match="one selected point"):
        AUDIT.validate_curve_group("qwen3-8b", "math500", "lynx_fixed_probe", rows)


def test_tampered_aggregate_is_detected() -> None:
    rows = [_row("a", 1, 1.0), _row("b", 1, -1.0)]
    summary = summarize_curve_method_rows(rows, resamples=20, seed=9)
    point = _aggregate_point(summary)
    point["mean_reasoning_tokens"] = str(float(point["mean_reasoning_tokens"]) + 1.0)
    mismatches, maximum = AUDIT.compare_reaggregation(point, summary)
    assert mismatches == 1
    assert maximum == 1.0


def test_row_hash_mismatch_fails_closed() -> None:
    point = {"method_id": "method-a", "method_rows_sha256": "expected"}
    with pytest.raises(ValueError, match="row hash mismatch"):
        AUDIT.verify_method_row_support(point, [_row("a", 1, 1.0)], "tampered")


def test_aggregate_without_independent_rows_fails_closed() -> None:
    point = {"method_id": "method-a", "method_rows_sha256": "expected"}
    with pytest.raises(ValueError, match="no independent rows"):
        AUDIT.verify_method_row_support(point, [], "expected")


def test_selection_reconstruction_uses_production_resolver(tmp_path: Path) -> None:
    protocol_relative = (
        "05_REPRODUCIBILITY/source/docs/FROZEN_OPERATING_POINTS.md"
    )
    source_relative = (
        "05_REPRODUCIBILITY/source/configs/experiment/corrective_v3/"
        "m4_lynx_final_math500_qwen_causal_v3.yaml"
    )
    comparison_relative = (
        "05_REPRODUCIBILITY/source/configs/experiment/corrective_v3/"
        "m4_compare_final_math500_qwen_causal_v3.yaml"
    )
    protocol = tmp_path / protocol_relative
    source = tmp_path / source_relative
    comparison = tmp_path / comparison_relative
    protocol.parent.mkdir(parents=True)
    source.parent.mkdir(parents=True)
    protocol.write_text(
        "| Method | Frozen operating point |\n"
        "|---|---|\n"
        "| LYNX-compatible | confidence `0.80` |\n"
        "## DeepSeek-R1-Distill-Llama-8B replication\n"
        "| Method | Frozen operating point |\n"
        "|---|---|\n"
        "| LYNX-compatible | confidence `0.80` |\n",
        encoding="utf-8",
    )
    source.write_text("confidence:\n  - 0.8\n  - 0.9\n  - 0.95\n", encoding="utf-8")
    comparison.write_text(
        "baseline_methods:\n  - lynx-c0.8\n", encoding="utf-8"
    )
    artifact = {
        "records": [
            {
                "model_id": "qwen3-8b",
                "dataset_id": "math500",
                "method_family": "lynx_fixed_probe",
                "selection_evidence": [
                    {"file": protocol_relative},
                    {"file": source_relative},
                    {"file": comparison_relative},
                ],
            }
        ]
    }
    reconstructed = AUDIT.reconstruct_frozen_selections(tmp_path, artifact)
    assert reconstructed[("qwen3-8b", "math500", "lynx_fixed_probe")] == "lynx-c0.8"


def test_documented_learnstop_plateau_is_allowed() -> None:
    report = {
        "calibrations": {
            "0.15": {"selected": {"fallback": True, "threshold": None}},
            "0.2": {"selected": {"fallback": True, "threshold": None}},
        }
    }
    classification, evidence = AUDIT.classify_decision_plateau(
        "learnstop_scalar", ["learnstop-a0.15", "learnstop-a0.2"], report
    )
    assert classification == "documented_decision_plateau"
    assert "fallback=true" in evidence


def test_nonfinite_json_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"value": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-standard JSON constant"):
        AUDIT.strict_json(path)


def test_canonical_method_row_digest_is_sensitive_to_method_rows() -> None:
    row = _row("a", 1, 1.0)
    canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    first = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    row["reasoning_tokens"] += 1
    changed = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    assert hashlib.sha256(changed.encode("utf-8")).hexdigest() != first

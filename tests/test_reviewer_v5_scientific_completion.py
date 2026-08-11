from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.audit_reviewer_v5_scientific_completion import (
    LONG_JOBS,
    SOURCE_FILES,
    audit_long_orchestration,
    audit_long_report,
    audit_near_native,
    audit_source_hashes,
    sha256_file,
)


def interval(estimate: float) -> dict[str, float]:
    return {
        "estimate": estimate,
        "lower": max(0.0, estimate - 0.05),
        "upper": min(1.0, estimate + 0.05),
    }


def seed_summary() -> dict[str, Any]:
    return {
        "mean": 0.1,
        "sample_sd": 0.02,
        "min": 0.08,
        "max": 0.12,
        "defined_seed_count": 5,
        "requested_seed_count": 5,
    }


def complete_long_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "status": "ok",
        "existence": {},
        "predictability": {},
        "exploitability": {},
        "interpretation_contract": {
            "existence": "events",
            "predictability": "prediction",
            "exploitability": "control",
            "non_equivalence": "separate",
        },
    }
    prediction_metrics = ("prevalence", "auroc", "auprc", "brier", "ece_10_bin")
    control_metrics = (
        "correct",
        "reasoning_tokens",
        "total_tokens",
        "negative_flip_incident",
        "premature_stop_error",
        "prevented_full_budget_damage",
        "common_evaluation_utility",
    )
    for job, (trajectory_count, item_count) in LONG_JOBS.items():
        report["existence"][job] = {
            "trajectory_count": trajectory_count,
            "item_count": item_count,
            "fixed_budget_accuracy": {
                budget: {
                    **interval(0.5),
                    "exact_checkpoint_trajectory_count": trajectory_count,
                    "carried_forward_natural_termination_count": 0,
                }
                for budget in ("1024", "2048", "4096")
            },
            "horizon_resolution_rule": "Exact checkpoint or verified natural EOS carry-forward.",
            "any_harmful_later_transition": interval(0.1),
            "any_repair_later_transition": interval(0.2),
            "pairwise_transitions": {
                transition: {
                    "harmful_absolute": interval(0.1),
                    "repair_absolute": interval(0.2),
                }
                for transition in ("1024_to_2048", "1024_to_4096", "2048_to_4096")
            },
        }
        report["predictability"][job] = {
            "five_seed_summary": {
                transition: {metric: seed_summary() for metric in prediction_metrics}
                for transition in ("1024_to_2048", "2048_to_4096")
            }
        }
        report["exploitability"][job] = {
            "five_seed_summary": {metric: seed_summary() for metric in control_metrics}
        }
    return report


def test_long_report_audit_accepts_complete_separated_report() -> None:
    report = complete_long_report()
    assert audit_long_report(report) == []
    report["existence"]["math500-qwen3-8b"]["trajectory_count"] = 999
    assert audit_long_report(report) == ["math500-qwen3-8b: unexpected trajectory count"]


def test_long_orchestration_requires_hashes_prefixes_and_all_units() -> None:
    data = {
        "status": "ok",
        "jobs": {
            job: {
                "prefix_audit": {"status": "ok"},
                "trajectory_sha256": "a" * 64,
                "feature_manifest_sha256": "b" * 64,
            }
            for job in LONG_JOBS
        },
    }
    replay = {
        "status": "ok",
        "failure_count": 0,
        "planned_count": 40,
        "executed_count": 40,
        "skipped_count": 0,
        "results": [{"returncode": 0} for _ in range(40)],
    }
    assert audit_long_orchestration(data, replay) == []
    replay["executed_count"] = 39
    assert audit_long_orchestration(data, replay) == [
        "long-budget replay does not account for all 40 units"
    ]


def test_near_native_audit_enforces_accounting_and_non_equivalence() -> None:
    report = {
        "status": "ok",
        "decision_signal_uses_gold_labels": False,
        "summary": {
            "trajectory_count": 1000,
            "item_count": 500,
            "accuracy": interval(0.5),
            "reasoning_tokens": {"estimate": 500.0, "lower": 490.0, "upper": 510.0},
            "total_tokens": {"estimate": 520.0, "lower": 510.0, "upper": 530.0},
        },
        "answer_probe_count": {"estimate": 2.0, "lower": 1.8, "upper": 2.2},
        "cumulative_finalization_tokens": {
            "estimate": 20.0,
            "lower": 18.0,
            "upper": 22.0,
        },
        "threshold_reached_rate": 0.2,
        "implementation_fidelity": {"equivalence_claim": False},
    }
    orchestration = {
        "status": "ok",
        "executed_shards": 5,
        "skipped_shards": [],
        "answer_consistency_report_sha256": "c" * 64,
    }
    assert audit_near_native(report, orchestration, "c" * 64) == []
    report["implementation_fidelity"]["equivalence_claim"] = True
    assert audit_near_native(report, orchestration, "c" * 64) == [
        "near-native non-equivalence declaration is missing"
    ]


def test_source_hash_audit_requires_every_final_artifact(tmp_path: Path) -> None:
    lines = []
    for name in SOURCE_FILES:
        path = tmp_path / name
        path.write_text(json.dumps({"name": name}) + "\n", encoding="utf-8")
        lines.append(f"{sha256_file(path).upper()}  {name}")
    (tmp_path / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert audit_source_hashes(tmp_path) == []
    (tmp_path / SOURCE_FILES[0]).write_text("changed\n", encoding="utf-8")
    assert audit_source_hashes(tmp_path) == [
        f"SHA256SUMS entry does not verify: {SOURCE_FILES[0]}",
        f"reviewer-v5 source hash mismatch or missing entry: {SOURCE_FILES[0]}",
    ]

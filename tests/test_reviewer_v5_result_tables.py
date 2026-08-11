from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.build_reviewer_v5_result_tables import JOB_ORDER, build_tables


def interval(estimate: float) -> dict[str, float]:
    return {"estimate": estimate, "lower": estimate - 0.1, "upper": estimate + 0.1}


def seed_summary(mean: float) -> dict[str, Any]:
    return {
        "mean": mean,
        "sample_sd": 0.02,
        "min": mean - 0.02,
        "max": mean + 0.02,
        "defined_seed_count": 5,
        "requested_seed_count": 5,
    }


def fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    jobs = {
        "math500-qwen3-8b": {"model": "Qwen3-8B", "dataset": "MATH-500"},
        "math500-deepseek-r1-distill-llama-8b": {
            "model": "DeepSeek-R1-Distill-Llama-8B",
            "dataset": "MATH-500",
        },
        "aime-2024-2025-qwen3-8b": {
            "model": "Qwen3-8B",
            "dataset": "AIME 2024--2025",
        },
        "aime-2024-2025-deepseek-r1-distill-llama-8b": {
            "model": "DeepSeek-R1-Distill-Llama-8B",
            "dataset": "AIME 2024--2025",
        },
    }
    manifest = tmp_path / "long.yaml"
    manifest.write_text(yaml.safe_dump({"jobs": jobs}), encoding="utf-8")
    report: dict[str, Any] = {
        "status": "ok",
        "existence": {},
        "predictability": {},
        "exploitability": {},
    }
    for job in JOB_ORDER:
        report["existence"][job] = {
            "fixed_budget_accuracy": {
                "1024": interval(0.5),
                "2048": interval(0.55),
                "4096": interval(0.6),
            },
            "any_harmful_later_transition": interval(0.1),
            "any_repair_later_transition": interval(0.2),
            "pairwise_transitions": {
                transition: {
                    "harmful_absolute": interval(0.1),
                    "repair_absolute": interval(0.2),
                    "quadrant_rates": {
                        "CC": interval(0.4),
                        "CI": interval(0.1),
                        "IC": interval(0.2),
                        "II": interval(0.3),
                    },
                }
                for transition in ("1024_to_2048", "1024_to_4096", "2048_to_4096")
            },
        }
        report["predictability"][job] = {
            "five_seed_summary": {
                "1024_to_2048": {
                    "prevalence": seed_summary(0.1),
                    "auprc": seed_summary(0.3),
                    "auroc": seed_summary(0.6),
                    "brier": seed_summary(0.2),
                    "ece_10_bin": seed_summary(0.15),
                },
                "2048_to_4096": {
                    "prevalence": seed_summary(0.2),
                    "auprc": seed_summary(0.4),
                    "auroc": seed_summary(0.7),
                    "brier": seed_summary(0.25),
                    "ece_10_bin": seed_summary(0.18),
                },
            }
        }
        report["exploitability"][job] = {
            "five_seed_summary": {
                "correct": {
                    **seed_summary(-0.01),
                    "positive_seed_count": 1,
                    "negative_seed_count": 3,
                },
                "total_tokens": seed_summary(-80.0),
                "common_evaluation_utility": {
                    **seed_summary(0.2),
                    "positive_seed_count": 4,
                    "negative_seed_count": 1,
                },
            }
        }
    long_report = tmp_path / "long.json"
    long_report.write_text(json.dumps(report), encoding="utf-8")
    near_report = tmp_path / "near.json"
    near_report.write_text(
        json.dumps(
            {
                "status": "ok",
                "method": "answer-consistency-near-native",
                "summary": {
                    "accuracy": interval(0.5),
                    "reasoning_tokens": {
                        "estimate": 512.0,
                        "lower": 500.0,
                        "upper": 524.0,
                    },
                    "total_tokens": {
                        "estimate": 530.0,
                        "lower": 518.0,
                        "upper": 542.0,
                    },
                    "premature_stop_error_rate": interval(0.12),
                    "prevented_full_budget_damage_rate": interval(0.03),
                },
                "answer_probe_count": {
                    "estimate": 1.5,
                    "lower": 1.4,
                    "upper": 1.6,
                },
                "cumulative_finalization_tokens": {
                    "estimate": 18.0,
                    "lower": 16.0,
                    "upper": 20.0,
                },
                "threshold_reached_rate": 0.25,
                "implementation_fidelity": {"equivalence_claim": False},
            }
        ),
        encoding="utf-8",
    )
    return manifest, long_report, near_report


def test_build_tables_preserves_intervals_and_accounting(tmp_path: Path) -> None:
    manifest, long_report, near_report = fixtures(tmp_path)
    output = tmp_path / "tables"
    result = build_tables(manifest, long_report, near_report, output)
    assert result["status"] == "ok"
    assert len(result["generated_tables"]) == 6
    accuracy = (output / "table_long_budget_accuracy_v5.tex").read_text(encoding="utf-8")
    assert r"50.0 [40.0, 60.0]\%" in accuracy
    assert "\n+\\midrule" not in accuracy
    pairwise = (output / "table_long_budget_pairwise_transition_v5.tex").read_text(
        encoding="utf-8"
    )
    assert (
        r"1024--2048 & 40.0 [30.0, 50.0]\% & 10.0 [0.0, 20.0]\% & "
        r"20.0 [10.0, 30.0]\% & 30.0 [20.0, 40.0]\%"
        in pairwise
    )
    near = (output / "table_answer_consistency_v5.tex").read_text(encoding="utf-8")
    assert "Reasoning tokens & 512.0 & [500.0, 524.0]" in near
    assert "Cumulative probe-output tokens & 18.0 & [16.0, 20.0]" in near
    assert "Answer probes & 1.50 & [1.40, 1.60]" in near
    assert r"Premature-stop error & 12.0\% & [2.0, 22.0]\%" in near
    assert r"Prevented full-budget damage & 3.0\% & [-7.0, 13.0]\%" in near
    assert r"25.0\%" in near
    assert "\n+\\midrule" not in near
    control = (output / "table_long_budget_control_v5.tex").read_text(encoding="utf-8")
    assert control.startswith(r"\begin{table*}")
    assert control.rstrip().endswith(r"\end{table*}")
    assert r"$\Delta$ tokens" in control
    assert r"-80.0 $\pm$ 0.0" in control
    assert r"0.200 $\pm$ 0.020" in control
    assert r"[0.180, 0.220]" in control
    assert "4/1/0" in control
    assert "DeepSeek & MATH-500" in control
    prediction = (output / "table_long_budget_prediction_v5.tex").read_text(
        encoding="utf-8"
    )
    assert "Prev. & AUPRC & AUROC & Brier & ECE" in prediction
    assert r"1024--2048 & 0.100 $\pm$ 0.020 & 0.300 $\pm$ 0.020" in prediction
    expected_environments = {
        "table_long_budget_accuracy_v5.tex": "sidewaystable",
        "table_long_budget_transition_v5.tex": "table",
        "table_long_budget_pairwise_transition_v5.tex": "sidewaystable",
        "table_long_budget_prediction_v5.tex": "sidewaystable",
    }
    for filename, environment in expected_environments.items():
        rendered = (output / filename).read_text(encoding="utf-8")
        assert rendered.startswith(rf"\begin{{{environment}}}")
        assert rendered.rstrip().endswith(rf"\end{{{environment}}}")
    assert r"\resizebox{0.98\textheight}{!}{%" in pairwise
    assert r"\resizebox{0.98\textheight}{!}{%" in prediction
    normalized = json.loads(
        (output / "reviewer_v5_result_summary.json").read_text(encoding="utf-8")
    )
    assert normalized["near_native"]["implementation_fidelity"]["equivalence_claim"] is False
    assert (
        normalized["long_budget"]["math500-qwen3-8b"]
        ["full_minus_damage_disabled_total_tokens"]["mean"]
        == -80.0
    )
    assert (
        normalized["long_budget"]["math500-qwen3-8b"]
        ["full_minus_damage_disabled_common_utility"]["mean"]
        == 0.2
    )
    assert normalized["inputs"]["long_report_sha256"]
    assert set(normalized["generated_table_sha256"]) == set(result["generated_tables"])
    assert all(len(value) == 64 for value in normalized["generated_table_sha256"].values())


def test_build_tables_rejects_incomplete_report(tmp_path: Path) -> None:
    manifest, long_report, near_report = fixtures(tmp_path)
    value = json.loads(long_report.read_text(encoding="utf-8"))
    value["status"] = "pending"
    long_report.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not complete"):
        build_tables(manifest, long_report, near_report, tmp_path / "tables")

"""Analyze frozen V6 horizon-specific controller families."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import yaml

from murac.evaluation.prediction_metrics import summarize_binary_predictions
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.statistics.paired import paired_item_bootstrap_difference

POLICY_METRICS = (
    "correct",
    "total_tokens",
    "negative_flip_incident",
    "premature_stop_error",
    "prevented_full_budget_damage",
    "common_evaluation_utility",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("horizon manifest must be a mapping")
    return value


def seed_summary(values: list[float]) -> dict[str, Any]:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return {
        "mean": statistics.fmean(finite),
        "sample_sd": statistics.stdev(finite) if len(finite) > 1 else 0.0,
        "min": min(finite),
        "max": max(finite),
        "positive_count": sum(value > 0 for value in finite),
        "negative_count": sum(value < 0 for value in finite),
        "zero_count": sum(value == 0 for value in finite),
        "seed_count": len(finite),
    }


def add_utility(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **row,
            "common_evaluation_utility": (
                float(row["correct"])
                - 0.8 * float(row["total_tokens"]) / 1024.0
                - 0.5 * float(row["negative_flip_incident"])
            ),
        }
        for row in rows
    ]


def mean_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        metric: statistics.fmean(float(row[metric]) for row in rows) for metric in POLICY_METRICS
    }


def exact_primary_rows(path: Path, method: str) -> list[dict[str, Any]]:
    rows = [row for row in read_jsonl(path) if str(row["method"]) == method]
    if len(rows) != 1000:
        raise RuntimeError(f"expected 1000 primary rows for {method}: {path}")
    return add_utility(rows)


def pareto_rank(points: dict[str, tuple[float, float]], method: str) -> int:
    accuracy, tokens = points[method]
    dominators = sum(
        other != method
        and other_accuracy >= accuracy
        and other_tokens <= tokens
        and (other_accuracy > accuracy or other_tokens < tokens)
        for other, (other_accuracy, other_tokens) in points.items()
    )
    return 1 + dominators


def adjacent_harmful_summary(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    actionable = 0
    harmful = 0
    harmful_trajectories = 0
    harmful_items = set()
    for trajectory in trajectories:
        values = [bool(point["stop_correct"]) for point in trajectory["checkpoints"]]
        events = [values[index] and not values[index + 1] for index in range(len(values) - 1)]
        actionable += len(events)
        harmful += sum(events)
        if any(events):
            harmful_trajectories += 1
            harmful_items.add(str(trajectory["item_id"]))
    return {
        "trajectory_count": len(trajectories),
        "item_count": len({str(row["item_id"]) for row in trajectories}),
        "actionable_checkpoint_count": actionable,
        "harmful_adjacent_count": harmful,
        "harmful_adjacent_prevalence": harmful / actionable if actionable else None,
        "trajectory_any_harmful_rate": harmful_trajectories / len(trajectories),
        "item_any_harmful_rate": len(harmful_items)
        / len({str(row["item_id"]) for row in trajectories}),
        "harmful_item_count": len(harmful_items),
    }


def analyze(manifest_path: Path, output_root: Path, report_dir: Path) -> dict[str, Any]:
    manifest = read_yaml(manifest_path)
    orchestration_path = output_root / "orchestrator/orchestration_summary.json"
    orchestration = json.loads(orchestration_path.read_text(encoding="utf-8"))
    if orchestration.get("status") != "ok":
        raise RuntimeError("horizon orchestration is not complete")
    if orchestration.get("manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError("horizon orchestration manifest hash mismatch")
    models = list(manifest["models"])
    horizons = [int(value) for value in manifest["horizons"]]
    seeds = [int(value) for value in manifest["controller_training_seeds"]]
    variants = ["murac-full", "murac-damage-disabled"]
    report: dict[str, Any] = {
        "status": "ok",
        "analysis_code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "orchestration": str(orchestration_path),
        "orchestration_sha256": sha256_file(orchestration_path),
        "uncertainty": {
            "evaluation": "item-clustered 95% bootstrap with decoder seeds nested within item",
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 20260804,
            "training": (
                "five frozen seeds summarized by mean, sample SD, min, max, and sign counts"
            ),
        },
        "jobs": {},
    }
    operating_rows = []
    contrast_rows = []
    predictability_rows = []
    for model in models:
        for horizon in horizons:
            job_name = f"{model}/horizon-{horizon}"
            view = output_root / "views/final" / model / f"horizon-{horizon}"
            trajectories = read_jsonl(view / "trajectories/m1_records.jsonl")
            if len(trajectories) != int(manifest["frozen_final_test"]["expected_trajectories"]):
                raise RuntimeError(f"unexpected final trajectory count: {job_name}")
            job: dict[str, Any] = {
                "horizon": horizon,
                "existence": adjacent_harmful_summary(trajectories),
                "per_seed": {},
            }
            per_metric = {metric: [] for metric in POLICY_METRICS}
            per_prediction = {
                metric: [] for metric in ("prevalence", "auroc", "auprc", "brier", "ece_10_bin")
            }
            pareto_by_variant = {variant: [] for variant in variants}
            for seed in seeds:
                primary = {}
                summaries = {}
                fixed_rows = None
                for variant in variants:
                    evaluation = (
                        output_root
                        / "controllers"
                        / model
                        / f"horizon-{horizon}"
                        / variant
                        / f"seed-{seed}/evaluation"
                    )
                    rows = exact_primary_rows(evaluation / "policy_rows.jsonl", variant)
                    primary[variant] = rows
                    summaries[variant] = mean_metrics(rows)
                    if fixed_rows is None:
                        fixed_rows = [
                            row
                            for row in read_jsonl(evaluation / "policy_rows.jsonl")
                            if str(row["method"]).startswith("fixed-")
                        ]
                    if variant == "murac-full":
                        predictions = [
                            row
                            for row in read_jsonl(evaluation / "prediction_rows.jsonl")
                            if row["head"] == "damage_short"
                        ]
                        prediction = summarize_binary_predictions(predictions)
                        for metric in per_prediction:
                            estimate = prediction[metric].get("estimate")
                            if estimate is not None:
                                per_prediction[metric].append(float(estimate))
                                predictability_rows.append(
                                    {
                                        "model": model,
                                        "horizon": horizon,
                                        "training_seed": seed,
                                        "metric": metric,
                                        **prediction[metric],
                                    }
                                )
                points = {
                    variant: (
                        summaries[variant]["correct"],
                        summaries[variant]["total_tokens"],
                    )
                    for variant in variants
                }
                fixed_methods = sorted({str(row["method"]) for row in fixed_rows or []})
                for method in fixed_methods:
                    rows = [row for row in fixed_rows or [] if row["method"] == method]
                    points[method] = (
                        statistics.fmean(float(row["correct"]) for row in rows),
                        statistics.fmean(float(row["total_tokens"]) for row in rows),
                    )
                ranks = {variant: pareto_rank(points, variant) for variant in variants}
                for variant in variants:
                    pareto_by_variant[variant].append(ranks[variant])
                    operating_rows.append(
                        {
                            "model": model,
                            "horizon": horizon,
                            "training_seed": seed,
                            "variant": variant,
                            **summaries[variant],
                            "pareto_rank": ranks[variant],
                        }
                    )
                contrasts = {
                    metric: paired_item_bootstrap_difference(
                        primary["murac-full"],
                        primary["murac-damage-disabled"],
                        metric,
                        resamples=int(manifest["analysis"]["bootstrap_resamples"]),
                        seed=int(manifest["analysis"]["bootstrap_seed"]),
                    )
                    for metric in POLICY_METRICS
                }
                for metric, interval in contrasts.items():
                    per_metric[metric].append(float(interval["estimate"]))
                    contrast_rows.append(
                        {
                            "model": model,
                            "horizon": horizon,
                            "training_seed": seed,
                            "metric": metric,
                            **interval,
                        }
                    )
                job["per_seed"][str(seed)] = {
                    "primary_operating_points": summaries,
                    "pareto_rank_among_full_disabled_and_fixed_budgets": ranks,
                    "full_minus_damage_disabled": contrasts,
                }
            job["five_seed_summary"] = {
                "full_minus_damage_disabled": {
                    metric: seed_summary(values) for metric, values in per_metric.items()
                },
                "damage_predictability": {
                    metric: seed_summary(values)
                    for metric, values in per_prediction.items()
                    if values
                },
                "pareto": {
                    variant: {
                        "rank_summary": seed_summary([float(value) for value in ranks]),
                        "nondominated_seed_count": sum(value == 1 for value in ranks),
                    }
                    for variant, ranks in pareto_by_variant.items()
                },
            }
            report["jobs"][job_name] = job
    report["interpretation_contract"] = {
        "separate_from_v5_zero_shot": True,
        "existence": "Observed adjacent correct-to-incorrect events in each final horizon view.",
        "predictability": "Frozen full-controller damage-head discrimination and calibration.",
        "exploitability": (
            "Paired full-minus-disabled primary-policy outcomes at one "
            "development-selected common margin."
        ),
        "non_equivalence": "No layer is treated as evidence for either of the other two.",
        "deepseek_sparse_events": (
            "Undefined or unstable discrimination under sparse positives is reported, "
            "not pooled away."
        ),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_dir / "horizon_adaptation_report.json", report)
    for filename, rows in (
        ("horizon_primary_operating_points.csv", operating_rows),
        ("horizon_full_minus_disabled.csv", contrast_rows),
        ("horizon_damage_predictability.csv", predictability_rows),
    ):
        with (report_dir / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row))
            )
            writer.writeheader()
            writer.writerows(rows)
    atomic_write_text(
        report_dir / "horizon_adaptation_summary.txt",
        "Horizon-adapted and historical zero-shot results are separate estimands.\n"
        "Existence, predictability, and exploitability are not interchangeable.\n",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = analyze(args.manifest.resolve(), args.output_root.resolve(), args.report_dir.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

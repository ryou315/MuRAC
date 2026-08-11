"""Aggregate training-seed and item-cluster uncertainty without conflating them."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import yaml

from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit

FUNCTIONAL_LABELS = {
    "murac-full": "damage-enabled controller",
    "murac-damage-disabled": "damage-disabled controller",
    "reforc-common-framework-adaptation": (
        "future-reward forecaster (common-framework adaptation)"
    ),
    "simple-probe": "current-correctness probe",
    "fixed-512": "fixed 512-token budget",
}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def summarize_seed_values(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("at least one seed value is required")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("seed values must be finite")
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _completed_attempt(
    unit_root: Path,
    *,
    code_commit: str,
    manifest_sha256: str,
) -> Path:
    matches = []
    for path in unit_root.glob("attempt-*/COMPLETED.json"):
        completed = read_json(path)
        if (
            completed.get("status") == "ok"
            and completed.get("code_commit") == code_commit
            and completed.get("manifest_sha256") == manifest_sha256
        ):
            matches.append(path.parent)
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one completed frozen attempt under {unit_root}, found {len(matches)}"
        )
    return matches[0]


def _selected_summary(method: str, attempt: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if method in {"murac-full", "murac-damage-disabled"}:
        report = read_json(attempt / "evaluation/replay_report.json")
        candidates = [name for name in report["methods"] if not name.startswith("fixed-")]
        if len(candidates) != 1:
            raise RuntimeError(f"controller report has ambiguous learned methods: {candidates}")
        return report["methods"][candidates[0]]
    if method == "reforc-common-framework-adaptation":
        report = read_json(attempt / "evaluation/reforc_report.json")
        candidates = list(report["methods"])
        if len(candidates) != 1:
            raise RuntimeError(f"forecaster report has ambiguous methods: {candidates}")
        return report["methods"][candidates[0]]
    report = read_json(attempt / "evaluation/baseline_report.json")
    name = str(manifest["evaluation"]["stochastic_simple_baseline"])
    return report["methods"][name]


def _metric_record(summary: dict[str, Any], metric: str) -> dict[str, float]:
    value = summary[metric]
    return {
        "estimate": float(value["estimate"]),
        "lower": float(value["lower"]),
        "upper": float(value["upper"]),
    }


def _common_utility(metrics: dict[str, dict[str, float]]) -> float:
    return (
        metrics["accuracy"]["estimate"]
        - 0.8 * metrics["total_tokens"]["estimate"] / 1024.0
        - 0.5 * metrics["negative_flip_incident_rate"]["estimate"]
    )


def _sign_counts(values: list[float], *, tolerance: float = 1e-12) -> dict[str, int]:
    return {
        "positive": sum(value > tolerance for value in values),
        "zero": sum(abs(value) <= tolerance for value in values),
        "negative": sum(value < -tolerance for value in values),
    }


def analyze(manifest_path: Path, output_root: Path, report_dir: Path) -> dict[str, Any]:
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("seed robustness manifest must be a mapping")
    orchestration = read_json(output_root / "orchestrator/orchestration_summary.json")
    if orchestration.get("status") != "ok" or int(orchestration.get("failure_count", -1)) != 0:
        raise RuntimeError("seed robustness orchestration did not complete cleanly")
    code_commit = str(orchestration["code_commit"])
    manifest_sha = str(orchestration["manifest_sha256"])
    seeds = [int(value) for value in manifest["seeds"]]
    metrics = [str(value) for value in manifest["report_metrics"]]
    methods = [str(value) for value in manifest["methods"]]

    per_seed: dict[str, dict[str, dict[str, Any]]] = {}
    training_summary: dict[str, Any] = {}
    stability: dict[str, Any] = {}
    csv_rows = []
    for model in manifest["models"]:
        per_seed[model] = {}
        training_summary[model] = {}
        attempts: dict[tuple[str, int], Path] = {}
        for method in methods:
            per_seed[model][method] = {}
            for seed in seeds:
                attempt = _completed_attempt(
                    output_root / model / method / f"seed-{seed}",
                    code_commit=code_commit,
                    manifest_sha256=manifest_sha,
                )
                attempts[(method, seed)] = attempt
                summary = _selected_summary(method, attempt, manifest)
                metric_values = {metric: _metric_record(summary, metric) for metric in metrics}
                utility = _common_utility(metric_values)
                per_seed[model][method][str(seed)] = {
                    "attempt": str(attempt),
                    "metrics": metric_values,
                    "common_evaluation_utility": utility,
                }
                for metric, value in metric_values.items():
                    csv_rows.append(
                        {
                            "model": model,
                            "method": FUNCTIONAL_LABELS[method],
                            "training_seed": seed,
                            "metric": metric,
                            **value,
                        }
                    )

        fixed_by_seed = {}
        for seed in seeds:
            controller_report = read_json(
                attempts[("murac-full", seed)] / "evaluation/replay_report.json"
            )
            fixed_by_seed[str(seed)] = {
                metric: _metric_record(controller_report["methods"]["fixed-512"], metric)
                for metric in metrics
            }
        for metric in metrics:
            estimates = [fixed_by_seed[str(seed)][metric]["estimate"] for seed in seeds]
            if len(set(estimates)) != 1:
                raise RuntimeError(f"fixed-512 changed across controller seeds: {model}/{metric}")
        per_seed[model]["fixed-512"] = fixed_by_seed

        for method in [*methods, "fixed-512"]:
            method_metrics = {}
            utilities = []
            for metric in metrics:
                values = [
                    (
                        per_seed[model][method][str(seed)]["metrics"][metric]["estimate"]
                        if method != "fixed-512"
                        else per_seed[model][method][str(seed)][metric]["estimate"]
                    )
                    for seed in seeds
                ]
                method_metrics[metric] = summarize_seed_values(values)
            if method != "fixed-512":
                utilities = [
                    float(per_seed[model][method][str(seed)]["common_evaluation_utility"])
                    for seed in seeds
                ]
            else:
                utilities = [_common_utility(per_seed[model][method][str(seed)]) for seed in seeds]
            training_summary[model][method] = {
                "functional_label": FUNCTIONAL_LABELS[method],
                "training_seed_applicable": method != "fixed-512",
                "seed_count": len(seeds),
                "metrics": method_metrics,
                "common_evaluation_utility": summarize_seed_values(utilities),
            }

        ranks = {}
        for seed in seeds:
            utilities = {
                method: (
                    float(per_seed[model][method][str(seed)]["common_evaluation_utility"])
                    if method != "fixed-512"
                    else _common_utility(per_seed[model][method][str(seed)])
                )
                for method in [*methods, "fixed-512"]
            }
            ordered = sorted(utilities, key=lambda method: (-utilities[method], method))
            ranks[str(seed)] = {
                "ordered_methods": ordered,
                "utilities": utilities,
                "damage_enabled_rank": ordered.index("murac-full") + 1,
            }

        contrasts = {}
        for baseline in [
            "murac-damage-disabled",
            "reforc-common-framework-adaptation",
            "simple-probe",
            "fixed-512",
        ]:
            metric_differences = {}
            for metric in metrics:
                values = []
                for seed in seeds:
                    full = per_seed[model]["murac-full"][str(seed)]["metrics"][metric]["estimate"]
                    baseline_record = per_seed[model][baseline][str(seed)]
                    other = (
                        baseline_record["metrics"][metric]["estimate"]
                        if baseline != "fixed-512"
                        else baseline_record[metric]["estimate"]
                    )
                    values.append(float(full) - float(other))
                metric_differences[metric] = {
                    "damage_enabled_minus_baseline": summarize_seed_values(values),
                    "sign_counts": _sign_counts(values),
                    "all_same_strict_sign": max(_sign_counts(values).values()) == len(values),
                    "per_seed": dict(zip((str(seed) for seed in seeds), values, strict=True)),
                }
            contrasts[baseline] = metric_differences
        stability[model] = {
            "rank_by_seed": ranks,
            "damage_enabled_rank_stable": len(
                {record["damage_enabled_rank"] for record in ranks.values()}
            )
            == 1,
            "contrasts": contrasts,
        }

    report = {
        "status": "ok",
        "analysis_type": "training-seed robustness with separate evaluation intervals",
        "code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "experiment_code_commit": code_commit,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "training_uncertainty": (
            "Across the five frozen controller-training seeds: mean, sample SD, minimum, "
            "and maximum. These descriptive seed summaries are not item-level confidence "
            "intervals."
        ),
        "evaluation_uncertainty": (
            "Within each trained seed, lower/upper values are the existing item-clustered "
            "95% bootstrap interval with decoder seeds nested within item."
        ),
        "common_evaluation_utility": "accuracy - 0.8*total_tokens/1024 - 0.5*negative_flip",
        "models": training_summary,
        "stability": stability,
        "per_seed": per_seed,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_dir / "seed_robustness_report.json", report)
    with (report_dir / "seed_robustness_per_seed.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "method",
                "training_seed",
                "metric",
                "estimate",
                "lower",
                "upper",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)
    atomic_write_text(
        report_dir / "seed_robustness_summary.txt",
        "Training uncertainty: five-seed mean/sample-SD/min/max.\n"
        "Evaluation uncertainty: item-clustered 95% interval within each seed.\n"
        "See seed_robustness_report.json for sign, rank, and margin stability.\n",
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
    result = analyze(
        args.manifest.resolve(),
        args.output_root.resolve(),
        args.report_dir.resolve(),
    )
    print(json.dumps({"status": result["status"], "models": list(result["models"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

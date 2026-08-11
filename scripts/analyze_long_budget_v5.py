"""Separate existence, predictability, and exploitability at long horizons."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from murac.evaluation.prediction_metrics import summarize_binary_predictions
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.statistics.cluster_bootstrap import item_cluster_bootstrap
from murac.statistics.paired import paired_item_bootstrap_difference

POLICY_METRICS = (
    "correct",
    "reasoning_tokens",
    "total_tokens",
    "negative_flip_incident",
    "premature_stop_error",
    "prevented_full_budget_damage",
    "common_evaluation_utility",
)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def csv_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    """Return a stable union of fields for heterogeneous metric records."""
    if not rows:
        raise ValueError("cannot serialize an empty CSV row set")
    return list(dict.fromkeys(key for row in rows for key in row))


def mean_interval(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    if not rows:
        return {
            "estimate": None,
            "lower": None,
            "upper": None,
            "trajectory_count": 0,
            "item_count": 0,
            "defined": False,
        }

    def statistic(sample: list[dict[str, Any]]) -> float:
        return statistics.fmean(float(row[key]) for row in sample)

    return {
        **item_cluster_bootstrap(rows, statistic),
        "trajectory_count": len(rows),
        "item_count": len({str(row["item_id"]) for row in rows}),
        "defined": True,
    }


def seed_summary(values: list[float | None]) -> dict[str, Any]:
    finite = [float(value) for value in values if value is not None and math.isfinite(value)]
    return {
        "mean": statistics.fmean(finite) if finite else None,
        "sample_sd": statistics.stdev(finite) if len(finite) > 1 else (0.0 if finite else None),
        "min": min(finite) if finite else None,
        "max": max(finite) if finite else None,
        "defined_seed_count": len(finite),
        "requested_seed_count": len(values),
    }


def reliability_bins(rows: list[dict[str, Any]], *, bins: int = 10) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    for index in range(bins):
        lower = float(edges[index])
        upper = float(edges[index + 1])
        selected = [
            row
            for row in rows
            if float(row["score"]) >= lower
            and (float(row["score"]) <= upper if index == bins - 1 else float(row["score"]) < upper)
        ]
        result.append(
            {
                "bin": index,
                "lower": lower,
                "upper": upper,
                "count": len(selected),
                "mean_score": (
                    statistics.fmean(float(row["score"]) for row in selected) if selected else None
                ),
                "empirical_rate": (
                    statistics.fmean(float(row["target"]) for row in selected) if selected else None
                ),
            }
        )
    return result


def checkpoint_at_horizon(
    trajectory: dict[str, Any], budget: int
) -> tuple[dict[str, Any], bool]:
    """Resolve a fixed horizon, carrying a natural terminal state forward."""

    checkpoints = list(trajectory["checkpoints"])
    exact = [point for point in checkpoints if int(point["token_budget"]) == budget]
    if len(exact) == 1:
        return exact[0], False
    if len(exact) > 1:
        raise RuntimeError(f"trajectory has duplicate checkpoint budget: {budget}")
    final = checkpoints[-1]
    if (
        bool(trajectory.get("trajectory_natural_termination"))
        and int(final["token_budget"]) < budget
    ):
        return final, True
    raise RuntimeError(
        f"trajectory lacks horizon {budget} without an earlier natural terminal state"
    )


def transition_existence(
    trajectories: list[dict[str, Any]], reported_budgets: list[int]
) -> dict[str, Any]:
    by_budget: dict[int, list[dict[str, Any]]] = {budget: [] for budget in reported_budgets}
    normalized = []
    for trajectory in trajectories:
        base = {
            "item_id": str(trajectory["item_id"]),
            "trajectory_seed": int(trajectory["seed"]),
        }
        checkpoints = {}
        carried_forward = {}
        for budget in reported_budgets:
            point, carried = checkpoint_at_horizon(trajectory, budget)
            checkpoints[budget] = bool(point["stop_correct"])
            carried_forward[budget] = carried
            by_budget[budget].append(
                {
                    **base,
                    "correct": checkpoints[budget],
                    "carried_forward_natural_termination": carried,
                }
            )
        normalized.append((base, checkpoints, carried_forward))

    fixed_accuracy = {}
    for budget, rows in by_budget.items():
        carried_count = sum(bool(row["carried_forward_natural_termination"]) for row in rows)
        fixed_accuracy[str(budget)] = {
            **mean_interval(rows, "correct"),
            "exact_checkpoint_trajectory_count": len(rows) - carried_count,
            "carried_forward_natural_termination_count": carried_count,
        }
    pairs = {}
    for start_index, start in enumerate(reported_budgets[:-1]):
        for end in reported_budgets[start_index + 1 :]:
            rows = []
            for base, checkpoints, _carried_forward in normalized:
                before = checkpoints[start]
                after = checkpoints[end]
                rows.append(
                    {
                        **base,
                        "cc": before and after,
                        "ci": before and not after,
                        "ic": not before and after,
                        "ii": not before and not after,
                        "start_correct": before,
                        "start_incorrect": not before,
                        "harmful": before and not after,
                        "repair": not before and after,
                    }
                )
            start_correct = [row for row in rows if row["start_correct"]]
            start_incorrect = [row for row in rows if row["start_incorrect"]]
            pairs[f"{start}_to_{end}"] = {
                "quadrant_counts": dict(
                    Counter(
                        "CC" if row["cc"] else "CI" if row["ci"] else "IC" if row["ic"] else "II"
                        for row in rows
                    )
                ),
                "quadrant_rates": {
                    name.upper(): mean_interval(rows, name) for name in ("cc", "ci", "ic", "ii")
                },
                "harmful_absolute": mean_interval(rows, "harmful"),
                "harmful_conditional_on_start_correct": mean_interval(start_correct, "harmful"),
                "repair_absolute": mean_interval(rows, "repair"),
                "repair_conditional_on_start_incorrect": mean_interval(start_incorrect, "repair"),
            }

    any_harmful_rows = []
    for base, checkpoints, _carried_forward in normalized:
        sequence = [checkpoints[budget] for budget in reported_budgets]
        any_harmful_rows.append(
            {
                **base,
                "any_harmful_later_transition": any(
                    sequence[left] and not sequence[right]
                    for left in range(len(sequence))
                    for right in range(left + 1, len(sequence))
                ),
                "any_repair_later_transition": any(
                    not sequence[left] and sequence[right]
                    for left in range(len(sequence))
                    for right in range(left + 1, len(sequence))
                ),
            }
        )
    return {
        "trajectory_count": len(trajectories),
        "item_count": len({str(row["item_id"]) for row in trajectories}),
        "fixed_budget_accuracy": fixed_accuracy,
        "horizon_resolution_rule": (
            "Use the exact requested checkpoint when present; after verified natural EOS, "
            "carry the terminal answer and correctness forward to longer nominal horizons."
        ),
        "pairwise_transitions": pairs,
        "any_harmful_later_transition": mean_interval(
            any_harmful_rows, "any_harmful_later_transition"
        ),
        "any_repair_later_transition": mean_interval(
            any_harmful_rows, "any_repair_later_transition"
        ),
    }


def completed_replay_attempt(
    unit_root: Path,
    *,
    replay_code_commit: str,
    long_manifest_sha256: str,
    seed_manifest_sha256: str,
    long_data_code_commit: str,
    seed_experiment_code_commit: str,
) -> Path:
    matches = []
    for path in unit_root.glob("attempt-*/COMPLETED.json"):
        value = read_json(path)
        if (
            value.get("status") == "ok"
            and value.get("code_commit") == replay_code_commit
            and value.get("long_manifest_sha256") == long_manifest_sha256
            and value.get("seed_manifest_sha256") == seed_manifest_sha256
            and value.get("long_data_code_commit") == long_data_code_commit
            and value.get("seed_experiment_code_commit") == seed_experiment_code_commit
        ):
            matches.append(path.parent)
    if len(matches) != 1:
        raise RuntimeError(f"expected one matching replay attempt under {unit_root}")
    return matches[0]


def learned_policy_rows(attempt: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(attempt / "evaluation/policy_rows.jsonl")
    methods = sorted(
        {str(row["method"]) for row in rows if not str(row["method"]).startswith("fixed-")}
    )
    if len(methods) != 1:
        raise RuntimeError(f"ambiguous learned policy methods in {attempt}: {methods}")
    return [row for row in rows if row["method"] == methods[0]]


def add_common_utility(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def analyze(
    long_manifest_path: Path,
    seed_manifest_path: Path,
    long_output_root: Path,
    replay_output_root: Path,
    report_dir: Path,
) -> dict[str, Any]:
    long_manifest = read_yaml(long_manifest_path)
    seed_manifest = read_yaml(seed_manifest_path)
    long_summary = read_json(long_output_root / "orchestrator/orchestration_summary.json")
    replay_summary = read_json(replay_output_root / "orchestrator/orchestration_summary.json")
    if long_summary.get("status") != "ok" or replay_summary.get("status") != "ok":
        raise RuntimeError("long-budget data and replay orchestration must both be complete")
    if long_summary.get("manifest_sha256") != sha256_file(long_manifest_path):
        raise RuntimeError("long-budget data summary does not match the supplied manifest")
    if replay_summary.get("long_manifest_sha256") != sha256_file(long_manifest_path):
        raise RuntimeError("replay summary does not match the supplied long-budget manifest")
    if replay_summary.get("seed_manifest_sha256") != sha256_file(seed_manifest_path):
        raise RuntimeError("replay summary does not match the supplied seed manifest")

    seeds = [int(value) for value in seed_manifest["seeds"]]
    budgets = [int(value) for value in long_manifest["reported_full_budgets"]]
    completion_keys = {
        "replay_code_commit": str(replay_summary["code_commit"]),
        "long_manifest_sha256": str(replay_summary["long_manifest_sha256"]),
        "seed_manifest_sha256": str(replay_summary["seed_manifest_sha256"]),
        "long_data_code_commit": str(replay_summary["long_data_code_commit"]),
        "seed_experiment_code_commit": str(replay_summary["seed_experiment_code_commit"]),
    }
    existence = {}
    predictability = {}
    exploitability = {}
    predictability_csv = []
    exploitability_csv = []

    for job_name, job in long_manifest["jobs"].items():
        long_job = long_summary["jobs"][job_name]
        trajectory_path = Path(long_job["trajectory_records"])
        if sha256_file(trajectory_path) != long_job["trajectory_sha256"]:
            raise RuntimeError(f"trajectory hash changed after orchestration: {job_name}")
        trajectories = read_jsonl(trajectory_path)
        if len(trajectories) != int(job["expected_trajectories"]):
            raise RuntimeError(f"unexpected trajectory count: {job_name}")
        existence[job_name] = transition_existence(trajectories, budgets)
        predictability[job_name] = {}
        exploitability[job_name] = {"per_seed": {}}

        attempts = {}
        for method in ("murac-full", "murac-damage-disabled"):
            for seed in seeds:
                attempts[(method, seed)] = completed_replay_attempt(
                    replay_output_root / job_name / method / f"seed-{seed}",
                    **completion_keys,
                )

        for seed in seeds:
            attempt = attempts[("murac-full", seed)]
            prediction_rows = [
                row
                for row in read_jsonl(attempt / "evaluation/prediction_rows.jsonl")
                if row["head"] == "damage_short"
            ]
            per_transition = {}
            for start_budget in budgets[:-1]:
                checkpoint_index = [
                    int(value) for value in long_manifest["checkpoint_budgets"]
                ].index(start_budget)
                end_budget = budgets[budgets.index(start_budget) + 1]
                selected = [
                    {key: value for key, value in row.items() if key != "head"}
                    for row in prediction_rows
                    if int(row["checkpoint_index"]) == checkpoint_index
                ]
                summary = summarize_binary_predictions(selected)
                transition_name = f"{start_budget}_to_{end_budget}"
                per_transition[transition_name] = {
                    "metrics": summary,
                    "reliability_bins": reliability_bins(selected),
                }
                for metric in ("prevalence", "auroc", "auprc", "brier", "ece_10_bin"):
                    predictability_csv.append(
                        {
                            "job": job_name,
                            "model": job["model"],
                            "training_seed": seed,
                            "transition": transition_name,
                            "metric": metric,
                            **summary[metric],
                        }
                    )
            predictability[job_name][str(seed)] = per_transition

            full_rows = add_common_utility(learned_policy_rows(attempt))
            disabled_rows = add_common_utility(
                learned_policy_rows(attempts[("murac-damage-disabled", seed)])
            )
            contrasts = {
                metric: paired_item_bootstrap_difference(full_rows, disabled_rows, metric)
                for metric in POLICY_METRICS
            }
            exploitability[job_name]["per_seed"][str(seed)] = contrasts
            for metric, interval in contrasts.items():
                exploitability_csv.append(
                    {
                        "job": job_name,
                        "model": job["model"],
                        "training_seed": seed,
                        "metric": metric,
                        **interval,
                    }
                )

        transition_names = list(next(iter(predictability[job_name].values())))
        predictability[job_name]["five_seed_summary"] = {
            transition: {
                metric: seed_summary(
                    [
                        predictability[job_name][str(seed)][transition]["metrics"][metric].get(
                            "estimate"
                        )
                        for seed in seeds
                    ]
                )
                for metric in ("prevalence", "auroc", "auprc", "brier", "ece_10_bin")
            }
            for transition in transition_names
        }
        exploitability[job_name]["five_seed_summary"] = {
            metric: {
                **seed_summary(
                    [
                        exploitability[job_name]["per_seed"][str(seed)][metric]["estimate"]
                        for seed in seeds
                    ]
                ),
                "positive_seed_count": sum(
                    exploitability[job_name]["per_seed"][str(seed)][metric]["estimate"] > 0
                    for seed in seeds
                ),
                "negative_seed_count": sum(
                    exploitability[job_name]["per_seed"][str(seed)][metric]["estimate"] < 0
                    for seed in seeds
                ),
            }
            for metric in POLICY_METRICS
        }

    report = {
        "status": "ok",
        "analysis_code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "provenance": {
            "long_manifest": str(long_manifest_path),
            "seed_manifest": str(seed_manifest_path),
            "long_data_summary": str(long_output_root / "orchestrator/orchestration_summary.json"),
            "replay_summary": str(replay_output_root / "orchestrator/orchestration_summary.json"),
            **completion_keys,
        },
        "uncertainty": {
            "evaluation": (
                "item-clustered 95% percentile bootstrap; decoder seeds nested within item"
            ),
            "training": (
                "five frozen training seeds summarized by mean, sample SD, minimum, and maximum"
            ),
        },
        "existence": existence,
        "predictability": predictability,
        "exploitability": exploitability,
        "interpretation_contract": {
            "existence": "Whether correct-to-incorrect continuation events occur.",
            "predictability": (
                "Whether the frozen damage head discriminates and calibrates those events."
            ),
            "exploitability": (
                "Whether enabling the damage component changes policy outcomes versus "
                "the matched disabled controller."
            ),
            "non_equivalence": (
                "Evidence for any one layer is not evidence for either of the other two layers."
            ),
        },
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_dir / "long_budget_report.json", report)
    for filename, rows in (
        ("long_budget_predictability.csv", predictability_csv),
        ("long_budget_exploitability.csv", exploitability_csv),
    ):
        with (report_dir / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fieldnames(rows))
            writer.writeheader()
            writer.writerows(rows)
    atomic_write_text(
        report_dir / "long_budget_summary.txt",
        "Existence, predictability, and exploitability are reported separately.\n"
        "No layer is used as a proxy for either of the other two.\n",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--long-manifest", required=True, type=Path)
    parser.add_argument("--seed-manifest", required=True, type=Path)
    parser.add_argument("--long-output-root", required=True, type=Path)
    parser.add_argument("--replay-output-root", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = analyze(
        args.long_manifest.resolve(),
        args.seed_manifest.resolve(),
        args.long_output_root.resolve(),
        args.replay_output_root.resolve(),
        args.report_dir.resolve(),
    )
    print(json.dumps({"status": result["status"], "jobs": list(result["existence"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

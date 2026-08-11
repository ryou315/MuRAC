"""Analyze the prospectively locked confirmation once, regardless of direction."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import yaml

from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.statistics.cluster_bootstrap import item_cluster_bootstrap
from murac.statistics.paired import paired_item_bootstrap_difference

METHODS = ("murac-full", "murac-damage-disabled", "fixed-512")
CONTRASTS = (
    ("murac-full", "murac-damage-disabled"),
    ("murac-full", "fixed-512"),
)
ROW_METRICS = {
    "accuracy": "correct",
    "total_tokens": "total_tokens",
    "negative_flip_incident_rate": "negative_flip_incident",
    "premature_stop_error_rate": "premature_stop_error",
    "prevented_full_budget_damage_rate": "prevented_full_budget_damage",
}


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


def seed_summary(values: list[float]) -> dict[str, float]:
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("seed summary values must be finite and non-empty")
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def completed_attempt(unit_root: Path, summary: dict[str, Any]) -> Path:
    expected = {
        key: summary[key]
        for key in (
            "code_commit",
            "confirmation_data_code_commit",
            "seed_experiment_code_commit",
            "execution_manifest_sha256",
            "seed_manifest_sha256",
            "cohort_lock_sha256",
        )
    }
    matches = []
    for path in unit_root.glob("attempt-*/COMPLETED.json"):
        value = read_json(path)
        if value.get("status") == "ok" and all(
            value.get(key) == expected_value for key, expected_value in expected.items()
        ):
            matches.append(path.parent)
    if len(matches) != 1:
        raise RuntimeError(f"expected one matching replay attempt under {unit_root}")
    return matches[0]


def method_rows(attempt: Path, method: str) -> list[dict[str, Any]]:
    rows = read_jsonl(attempt / "evaluation/policy_rows.jsonl")
    if method == "fixed-512":
        selected = [row for row in rows if row["method"] == method]
    else:
        learned = sorted(
            {str(row["method"]) for row in rows if not str(row["method"]).startswith("fixed-")}
        )
        if len(learned) != 1:
            raise RuntimeError(f"ambiguous learned method in {attempt}: {learned}")
        selected = [row for row in rows if row["method"] == learned[0]]
    if not selected:
        raise RuntimeError(f"method rows are empty: {attempt}/{method}")
    return [
        {
            **row,
            "common_evaluation_utility": (
                float(row["correct"])
                - 0.8 * float(row["total_tokens"]) / 1024.0
                - 0.5 * float(row["negative_flip_incident"])
            ),
        }
        for row in selected
    ]


def interval(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    def statistic(sample: list[dict[str, Any]]) -> float:
        return statistics.fmean(float(row[key]) for row in sample)

    return item_cluster_bootstrap(rows, statistic)


def policy_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        **{name: interval(rows, key) for name, key in ROW_METRICS.items()},
        "common_evaluation_utility": interval(rows, "common_evaluation_utility"),
        "trajectory_count": len(rows),
        "item_count": len({str(row["item_id"]) for row in rows}),
    }


def confirmation_existence(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for trajectory in trajectories:
        correctness = [bool(row["stop_correct"]) for row in trajectory["checkpoints"]]
        rows.append(
            {
                "item_id": str(trajectory["item_id"]),
                "trajectory_seed": int(trajectory["seed"]),
                "any_correct_to_later_incorrect": any(
                    correctness[left] and not correctness[right]
                    for left in range(len(correctness))
                    for right in range(left + 1, len(correctness))
                ),
                "any_incorrect_to_later_correct": any(
                    not correctness[left] and correctness[right]
                    for left in range(len(correctness))
                    for right in range(left + 1, len(correctness))
                ),
            }
        )
    return {
        "trajectory_count": len(rows),
        "item_count": len({row["item_id"] for row in rows}),
        "harmful_continuation": interval(rows, "any_correct_to_later_incorrect"),
        "repair": interval(rows, "any_incorrect_to_later_correct"),
    }


def analyze(
    execution_path: Path,
    seed_path: Path,
    confirmation_root: Path,
    replay_root: Path,
    report_dir: Path,
) -> dict[str, Any]:
    execution = read_yaml(execution_path)
    seed_manifest = read_yaml(seed_path)
    data_summary = read_json(confirmation_root / "orchestrator/orchestration_summary.json")
    replay_summary = read_json(replay_root / "orchestrator/orchestration_summary.json")
    if data_summary.get("status") != "ok" or replay_summary.get("status") != "ok":
        raise RuntimeError("confirmation data and replay orchestration must be complete")
    if data_summary.get("manifest_sha256") != sha256_file(execution_path):
        raise RuntimeError("confirmation data execution hash mismatch")
    if replay_summary.get("execution_manifest_sha256") != sha256_file(execution_path):
        raise RuntimeError("confirmation replay execution hash mismatch")
    if replay_summary.get("seed_manifest_sha256") != sha256_file(seed_path):
        raise RuntimeError("confirmation replay seed hash mismatch")
    seeds = [int(value) for value in seed_manifest["seeds"]]
    models = {}
    csv_rows = []
    for model in execution["models"]:
        trajectories_path = Path(data_summary["jobs"][model]["trajectory_records"])
        if sha256_file(trajectories_path) != data_summary["jobs"][model]["trajectory_sha256"]:
            raise RuntimeError(f"confirmation trajectories changed: {model}")
        trajectories = read_jsonl(trajectories_path)
        per_seed = {}
        attempts = {}
        for method in ("murac-full", "murac-damage-disabled"):
            for seed in seeds:
                attempts[(method, seed)] = completed_attempt(
                    replay_root / model / method / f"seed-{seed}", replay_summary
                )
        for seed in seeds:
            rows = {
                "murac-full": method_rows(attempts[("murac-full", seed)], "murac-full"),
                "murac-damage-disabled": method_rows(
                    attempts[("murac-damage-disabled", seed)],
                    "murac-damage-disabled",
                ),
                "fixed-512": method_rows(attempts[("murac-full", seed)], "fixed-512"),
            }
            summaries = {method: policy_summary(values) for method, values in rows.items()}
            contrasts = {}
            for left, right in CONTRASTS:
                name = f"{left}_minus_{right}"
                contrasts[name] = {
                    metric: paired_item_bootstrap_difference(rows[left], rows[right], row_key)
                    for metric, row_key in {
                        **ROW_METRICS,
                        "common_evaluation_utility": "common_evaluation_utility",
                    }.items()
                }
            per_seed[str(seed)] = {
                "attempts": {
                    method: str(attempts[(method, seed)])
                    for method in ("murac-full", "murac-damage-disabled")
                },
                "methods": summaries,
                "contrasts": contrasts,
            }
            for method, summary in summaries.items():
                for metric in [*execution["metrics"], "common_evaluation_utility"]:
                    csv_rows.append(
                        {
                            "model": model,
                            "training_seed": seed,
                            "method": method,
                            "metric": metric,
                            **summary[metric],
                        }
                    )

        for metric in [*execution["metrics"], "common_evaluation_utility"]:
            fixed_values = [
                per_seed[str(seed)]["methods"]["fixed-512"][metric]["estimate"] for seed in seeds
            ]
            if len(set(fixed_values)) != 1:
                raise RuntimeError(f"fixed-512 changed across controller seeds: {model}/{metric}")
        five_seed_methods = {
            method: {
                metric: seed_summary(
                    [per_seed[str(seed)]["methods"][method][metric]["estimate"] for seed in seeds]
                )
                for metric in [*execution["metrics"], "common_evaluation_utility"]
            }
            for method in METHODS
        }
        five_seed_contrasts = {}
        for left, right in CONTRASTS:
            name = f"{left}_minus_{right}"
            five_seed_contrasts[name] = {}
            for metric in [*execution["metrics"], "common_evaluation_utility"]:
                values = [
                    per_seed[str(seed)]["contrasts"][name][metric]["estimate"] for seed in seeds
                ]
                five_seed_contrasts[name][metric] = {
                    **seed_summary(values),
                    "positive_seed_count": sum(value > 0 for value in values),
                    "zero_seed_count": sum(value == 0 for value in values),
                    "negative_seed_count": sum(value < 0 for value in values),
                }
        models[model] = {
            "existence": confirmation_existence(trajectories),
            "per_seed": per_seed,
            "five_seed_methods": five_seed_methods,
            "five_seed_contrasts": five_seed_contrasts,
        }

    report = {
        "status": "ok",
        "analysis_code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "execution_manifest_sha256": sha256_file(execution_path),
        "seed_manifest_sha256": sha256_file(seed_path),
        "cohort_lock_sha256": execution["cohort_lock_sha256"],
        "confirmation_data_code_commit": data_summary["code_commit"],
        "confirmation_replay_code_commit": replay_summary["code_commit"],
        "outcome_handling": "reported regardless of direction; no outcome-guided retuning",
        "uncertainty": {
            "evaluation": (
                "item-clustered 95% percentile bootstrap; decoder seeds nested within item"
            ),
            "training": (
                "five frozen training seeds summarized separately by mean/sample-SD/min/max"
            ),
        },
        "models": models,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report_dir / "confirmation_report.json", report)
    with (report_dir / "confirmation_per_seed.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    atomic_write_text(
        report_dir / "confirmation_summary.txt",
        "Prospectively locked 200-item confirmation; reported once without "
        "outcome-guided retuning.\n",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-manifest", required=True, type=Path)
    parser.add_argument("--seed-manifest", required=True, type=Path)
    parser.add_argument("--confirmation-output-root", required=True, type=Path)
    parser.add_argument("--replay-output-root", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = analyze(
        args.execution_manifest.resolve(),
        args.seed_manifest.resolve(),
        args.confirmation_output_root.resolve(),
        args.replay_output_root.resolve(),
        args.report_dir.resolve(),
    )
    print(json.dumps({"status": result["status"], "models": list(result["models"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

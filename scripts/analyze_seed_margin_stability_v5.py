"""Analyze frozen margin sweeps without altering the primary operating point."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import yaml

from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, git_commit


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def utility(summary: dict[str, Any]) -> float:
    return (
        float(summary["accuracy"]["estimate"])
        - 0.8 * float(summary["total_tokens"]["estimate"]) / 1024.0
        - 0.5 * float(summary["negative_flip_incident_rate"]["estimate"])
    )


def seed_summary(values: list[float]) -> dict[str, float]:
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("margin summary values must be finite and non-empty")
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def completed_attempt(unit_root: Path, summary: dict[str, Any]) -> Path:
    matches = []
    for path in unit_root.glob("attempt-*/COMPLETED.json"):
        value = read_json(path)
        if (
            value.get("status") == "ok"
            and value.get("code_commit") == summary["code_commit"]
            and value.get("margin_manifest_sha256") == summary["margin_manifest_sha256"]
            and value.get("seed_manifest_sha256") == summary["seed_manifest_sha256"]
            and value.get("seed_experiment_code_commit") == summary["seed_experiment_code_commit"]
        ):
            matches.append(path.parent)
    if len(matches) != 1:
        raise RuntimeError(f"expected one matching margin attempt under {unit_root}")
    return matches[0]


def margin_from_method(name: str) -> float:
    marker = "-margin-"
    if marker not in name:
        raise ValueError(f"operating curve method lacks margin suffix: {name}")
    return float(name.rsplit(marker, 1)[1])


def analyze(
    margin_manifest_path: Path,
    seed_manifest_path: Path,
    output_root: Path,
    report_path: Path,
) -> dict[str, Any]:
    margin_manifest = read_yaml(margin_manifest_path)
    seed_manifest = read_yaml(seed_manifest_path)
    orchestration = read_json(output_root / "orchestrator/orchestration_summary.json")
    if orchestration.get("status") != "ok" or orchestration.get("failure_count") != 0:
        raise RuntimeError("margin orchestration did not complete cleanly")
    if orchestration.get("margin_manifest_sha256") != sha256_file(margin_manifest_path):
        raise RuntimeError("margin summary manifest hash mismatch")
    if orchestration.get("seed_manifest_sha256") != sha256_file(seed_manifest_path):
        raise RuntimeError("seed summary manifest hash mismatch")
    tolerance = float(margin_manifest["near_optimal_utility_tolerance"])
    seeds = [int(value) for value in seed_manifest["seeds"]]
    results = {}
    for model, model_spec in seed_manifest["models"].items():
        results[model] = {}
        frozen_margin = float(model_spec["selected_stop_margin"])
        for method in margin_manifest["methods"]:
            per_seed = {}
            for seed in seeds:
                attempt = completed_attempt(
                    output_root / model / method / f"seed-{seed}", orchestration
                )
                replay = read_json(attempt / "evaluation/replay_report.json")
                candidates = []
                for name, metrics in replay["operating_curve"].items():
                    margin = margin_from_method(name)
                    candidates.append(
                        {
                            "margin": margin,
                            "utility": utility(metrics),
                            "accuracy": float(metrics["accuracy"]["estimate"]),
                            "total_tokens": float(metrics["total_tokens"]["estimate"]),
                            "negative_flip": float(
                                metrics["negative_flip_incident_rate"]["estimate"]
                            ),
                        }
                    )
                candidates.sort(
                    key=lambda row: (
                        -row["utility"],
                        -row["accuracy"],
                        row["total_tokens"],
                        row["negative_flip"],
                        row["margin"],
                    )
                )
                best = candidates[0]
                frozen = next(row for row in candidates if row["margin"] == frozen_margin)
                near = [
                    row["margin"]
                    for row in candidates
                    if best["utility"] - row["utility"] <= tolerance
                ]
                per_seed[str(seed)] = {
                    "attempt": str(attempt),
                    "best": best,
                    "frozen": frozen,
                    "near_optimal_margins": sorted(near),
                    "frozen_utility_regret": best["utility"] - frozen["utility"],
                    "frozen_is_near_optimal": frozen_margin in near,
                    "curve": sorted(candidates, key=lambda row: row["margin"]),
                }
            best_margins = [per_seed[str(seed)]["best"]["margin"] for seed in seeds]
            regrets = [per_seed[str(seed)]["frozen_utility_regret"] for seed in seeds]
            results[model][method] = {
                "frozen_primary_margin": frozen_margin,
                "per_seed": per_seed,
                "best_margin_summary": seed_summary(best_margins),
                "frozen_utility_regret_summary": seed_summary(regrets),
                "distinct_best_margins": sorted(set(best_margins)),
                "frozen_near_optimal_seed_count": sum(
                    per_seed[str(seed)]["frozen_is_near_optimal"] for seed in seeds
                ),
                "seed_count": len(seeds),
            }
    report = {
        "status": "ok",
        "analysis_code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "margin_experiment_code_commit": orchestration["code_commit"],
        "margin_manifest_sha256": orchestration["margin_manifest_sha256"],
        "seed_manifest_sha256": orchestration["seed_manifest_sha256"],
        "selection_rule": margin_manifest["selection_rule"],
        "near_optimal_utility_tolerance": tolerance,
        "primary_operating_points_unchanged": True,
        "results": results,
    }
    atomic_write_json(report_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin-manifest", required=True, type=Path)
    parser.add_argument("--seed-manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = analyze(
        args.margin_manifest.resolve(),
        args.seed_manifest.resolve(),
        args.output_root.resolve(),
        args.report.resolve(),
    )
    print(json.dumps({"status": report["status"], "models": list(report["results"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

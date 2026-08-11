"""Analyze exact V6 controller curves at matched tokens and matched accuracy."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from murac.evaluation.oracle_damage import stop_indices_from_gaps
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.statistics.paired import (
    exact_mcnemar_pvalue,
    holm_adjust,
    paired_item_bootstrap_difference,
    paired_wilcoxon_pvalue,
)

PRIMARY = ("murac-full", "murac-damage-disabled", "murac-oracle-damage")
ALL_CONTROLLERS = (*PRIMARY, "murac-learned-damage-plugin", "fixed-512")
COMPARISONS = (
    ("murac-oracle-damage", "murac-damage-disabled"),
    ("murac-oracle-damage", "murac-full"),
    ("murac-full", "murac-damage-disabled"),
)
GAP_KEYS = {
    "murac-full": "full_gap",
    "murac-damage-disabled": "disabled_gap",
    "murac-oracle-damage": "oracle_gap",
    "murac-learned-damage-plugin": "plugin_gap",
}


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buffer.getvalue())


def load_points(path: Path) -> list[dict[str, Any]]:
    numeric = {
        "training_seed": int,
        "margin": float,
        "item_count": int,
        "trajectory_count": int,
        "accuracy": float,
        "mean_reasoning_tokens": float,
        "mean_finalization_tokens": float,
        "mean_total_tokens": float,
        "negative_flip_incident_rate": float,
        "positive_flip_capture_rate": float,
        "premature_stop_error_rate": float,
        "prevented_full_budget_damage_rate": float,
    }
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            for key, converter in numeric.items():
                if key == "margin" and not raw[key]:
                    row[key] = None
                else:
                    row[key] = converter(raw[key])
            rows.append(row)
    return rows


def compress_curve(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain the strongest deterministic point at each exact token mean."""

    by_tokens: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_tokens[float(row["mean_total_tokens"])].append(row)
    result = []
    for tokens in sorted(by_tokens):
        result.append(
            min(
                by_tokens[tokens],
                key=lambda row: (
                    -float(row["accuracy"]),
                    float(row["negative_flip_incident_rate"]),
                    float(row["premature_stop_error_rate"]),
                    str(row["stop_signature_sha256"]),
                ),
            )
        )
    return result


def nearest_token_point(
    curve: list[dict[str, Any]], target: float
) -> tuple[dict[str, Any], float, bool]:
    selected = min(
        curve,
        key=lambda row: (
            abs(float(row["mean_total_tokens"]) - target),
            float(row["mean_total_tokens"]),
            -float(row["accuracy"]),
            str(row["stop_signature_sha256"]),
        ),
    )
    distance = abs(float(selected["mean_total_tokens"]) - target)
    caliper = max(1.0, 0.005 * target)
    return selected, distance, distance <= caliper


def minimum_token_point(
    curve: list[dict[str, Any]], target_accuracy: float
) -> dict[str, Any] | None:
    eligible = [row for row in curve if float(row["accuracy"]) >= target_accuracy]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda row: (
            float(row["mean_total_tokens"]),
            -float(row["accuracy"]),
            float(row["negative_flip_incident_rate"]),
            str(row["stop_signature_sha256"]),
        ),
    )


def nondominated_indices(rows: list[dict[str, Any]]) -> set[int]:
    frontier = set()
    for index, candidate in enumerate(rows):
        dominated = any(
            other_index != index
            and float(other["accuracy"]) >= float(candidate["accuracy"])
            and float(other["mean_total_tokens"]) <= float(candidate["mean_total_tokens"])
            and (
                float(other["accuracy"]) > float(candidate["accuracy"])
                or float(other["mean_total_tokens"])
                < float(candidate["mean_total_tokens"])
            )
            for other_index, other in enumerate(rows)
        )
        if not dominated:
            frontier.add(index)
    return frontier


def score_arrays(path: Path) -> dict[str, Any]:
    records = read_jsonl(path)
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(str(row["item_id"]), int(row["trajectory_seed"]))].append(row)
    keys = sorted(grouped)
    if len(keys) != len(set(keys)):
        raise RuntimeError("score export duplicates an item/decoder-seed key")
    maximum_time = max(len(grouped[key]) for key in keys)
    lengths = np.asarray([len(grouped[key]) for key in keys], dtype=np.int64)
    correctness = np.zeros((len(keys), maximum_time), dtype=np.bool_)
    reasoning = np.zeros((len(keys), maximum_time), dtype=np.int64)
    finalization = np.zeros((len(keys), maximum_time), dtype=np.int64)
    gaps = {
        name: np.full((len(keys), maximum_time), np.nan, dtype=np.float64)
        for name in GAP_KEYS.values()
    }
    for row_index, key in enumerate(keys):
        rows = sorted(grouped[key], key=lambda row: int(row["checkpoint_index"]))
        if [int(row["checkpoint_index"]) for row in rows] != list(range(len(rows))):
            raise RuntimeError("score checkpoints are not contiguous")
        for checkpoint_index, row in enumerate(rows):
            correctness[row_index, checkpoint_index] = bool(row["stop_correct"])
            reasoning[row_index, checkpoint_index] = int(row["token_budget"])
            finalization[row_index, checkpoint_index] = int(row["finalization_tokens"])
            for gap_key in gaps:
                if row[gap_key] is not None:
                    gaps[gap_key][row_index, checkpoint_index] = float(row[gap_key])
    prefix_correct = np.zeros_like(correctness)
    prefix_incorrect = np.zeros_like(correctness)
    for index in range(1, maximum_time):
        prefix_correct[:, index] = prefix_correct[:, index - 1] | correctness[:, index - 1]
        prefix_incorrect[:, index] = prefix_incorrect[:, index - 1] | ~correctness[:, index - 1]
    return {
        "keys": keys,
        "lengths": lengths,
        "correctness": correctness,
        "reasoning": reasoning,
        "finalization": finalization,
        "gaps": gaps,
        "prefix_correct": prefix_correct,
        "prefix_incorrect": prefix_incorrect,
    }


def reconstruct_outcomes(
    arrays: dict[str, Any], point: dict[str, Any]
) -> list[dict[str, Any]]:
    controller = str(point["controller"])
    lengths = arrays["lengths"]
    reasoning = arrays["reasoning"]
    if controller == "fixed-512":
        indices = np.zeros(len(lengths), dtype=np.int64)
        for row_index, length in enumerate(lengths):
            available = np.flatnonzero(reasoning[row_index, :length] <= 512)
            indices[row_index] = int(available[-1]) if len(available) else 0
    else:
        margin = point["margin"]
        if margin is None:
            raise RuntimeError("a scored controller point is missing its margin")
        indices = stop_indices_from_gaps(
            arrays["gaps"][GAP_KEYS[controller]], lengths, margin=float(margin)
        )
    signature = __import__("hashlib").sha256(
        np.asarray(indices, dtype="<i2").tobytes()
    ).hexdigest()
    if signature != point["stop_signature_sha256"]:
        raise RuntimeError("selected operating point cannot be reconstructed from score rows")
    row_indices = np.arange(len(indices))
    selected_correct = arrays["correctness"][row_indices, indices]
    selected_reasoning = arrays["reasoning"][row_indices, indices]
    selected_finalization = arrays["finalization"][row_indices, indices]
    full_correct = arrays["correctness"][row_indices, lengths - 1]
    negative = ~selected_correct & arrays["prefix_correct"][row_indices, indices]
    positive = selected_correct & arrays["prefix_incorrect"][row_indices, indices]
    premature = ~selected_correct & full_correct
    prevented = selected_correct & ~full_correct
    rows = []
    for row_index, (item_id, decoder_seed) in enumerate(arrays["keys"]):
        rows.append(
            {
                "item_id": item_id,
                "trajectory_seed": decoder_seed,
                "correct": bool(selected_correct[row_index]),
                "reasoning_tokens": int(selected_reasoning[row_index]),
                "finalization_tokens": int(selected_finalization[row_index]),
                "total_tokens": int(
                    selected_reasoning[row_index] + selected_finalization[row_index]
                ),
                "negative_flip_incident": bool(negative[row_index]),
                "positive_flip_capture": bool(positive[row_index]),
                "premature_stop_error": bool(premature[row_index]),
                "prevented_full_budget_damage": bool(prevented[row_index]),
            }
        )
    return rows


def paired_correctness(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> float:
    def keyed(rows: list[dict[str, Any]]) -> dict[tuple[str, int], bool]:
        result = {}
        for row in rows:
            key = (str(row["item_id"]), int(row["trajectory_seed"]))
            if key in result:
                raise RuntimeError("paired rows duplicate an item/decoder-seed key")
            result[key] = bool(row["correct"])
        return result

    left_values = keyed(left)
    right_values = keyed(right)
    if set(left_values) != set(right_values):
        raise RuntimeError("paired correctness rows are not aligned")
    keys = sorted(left_values)
    return exact_mcnemar_pvalue(
        [left_values[key] for key in keys], [right_values[key] for key in keys]
    )


def targets_from_overlap(lower: float, upper: float) -> list[tuple[str, float]]:
    if lower > upper:
        raise RuntimeError("controller operating ranges do not overlap")
    values = [
        ("overlap_25_percent", lower + 0.25 * (upper - lower)),
        ("overlap_50_percent", lower + 0.50 * (upper - lower)),
        ("overlap_75_percent", lower + 0.75 * (upper - lower)),
    ]
    result = []
    seen = set()
    for name, value in values:
        key = round(value, 12)
        if key not in seen:
            result.append((name, value))
            seen.add(key)
    return result


def accuracy_grid(lower: float, upper: float) -> list[float]:
    if lower > upper:
        raise RuntimeError("controller accuracy ranges do not overlap")
    values = {round(lower, 12), round(upper, 12)}
    start = math.ceil((lower - 1e-12) / 0.05)
    end = math.floor((upper + 1e-12) / 0.05)
    values.update(round(index * 0.05, 12) for index in range(start, end + 1))
    return sorted(value for value in values if lower - 1e-12 <= value <= upper + 1e-12)


def seed_summary(values: list[float]) -> dict[str, Any]:
    return {
        "defined_seed_count": len(values),
        "mean": statistics.fmean(values) if values else None,
        "sample_sd": statistics.stdev(values) if len(values) > 1 else (0.0 if values else None),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "positive_seed_count": sum(value > 0.0 for value in values),
        "negative_seed_count": sum(value < 0.0 for value in values),
        "zero_seed_count": sum(value == 0.0 for value in values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--oracle-protocol-sha256", required=True)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = read_yaml(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    if protocol_hash != args.protocol_sha256.lower():
        raise RuntimeError("matched-frontier protocol hash mismatch")

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    models = [str(value) for value in protocol["models"]]
    cohorts = [str(value) for value in protocol["cohorts"]]
    seeds = [int(value) for value in protocol["controller_training_seeds"]]
    points: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    arrays: dict[tuple[str, str, int], dict[str, Any]] = {}
    input_hashes: dict[str, str] = {str(protocol_path): protocol_hash}
    for model in models:
        for cohort in cohorts:
            for seed in seeds:
                unit = input_root / cohort / model / f"seed-{seed}"
                report_path = unit / "oracle_damage_report.json"
                report = read_json(report_path)
                if report.get("status") != "ok":
                    raise RuntimeError(f"oracle unit did not pass: {unit}")
                if report.get("protocol_sha256") != args.oracle_protocol_sha256.lower():
                    raise RuntimeError(f"oracle protocol hash mismatch in {unit}")
                point_path = unit / "operating_points.csv"
                score_path = unit / "checkpoint_scores.jsonl"
                points[(model, cohort, seed)] = load_points(point_path)
                arrays[(model, cohort, seed)] = score_arrays(score_path)
                unit_inputs = (
                    report_path,
                    point_path,
                    score_path,
                    unit / "input_output_sha256.json",
                )
                for path in unit_inputs:
                    input_hashes[str(path)] = sha256_file(path)

    token_rows = []
    accuracy_rows = []
    pareto_panels = {}
    selected: dict[tuple[str, str, int, str, str, str], dict[str, Any]] = {}
    overlap_report = {}
    for model in models:
        for cohort in cohorts:
            curves: dict[tuple[int, str], list[dict[str, Any]]] = {}
            for seed in seeds:
                unit_points = points[(model, cohort, seed)]
                for controller in ALL_CONTROLLERS:
                    kind = "single_point" if controller == "fixed-512" else "exact_deterministic"
                    controller_rows = [
                        row
                        for row in unit_points
                        if row["controller"] == controller and row["curve_kind"] == kind
                    ]
                    if not controller_rows:
                        raise RuntimeError(
                            f"missing {controller} curve for {model}/{cohort}/{seed}"
                        )
                    curves[(seed, controller)] = compress_curve(controller_rows)

            token_lower = max(
                min(float(row["mean_total_tokens"]) for row in curves[(seed, controller)])
                for seed in seeds
                for controller in PRIMARY
            )
            token_upper = min(
                max(float(row["mean_total_tokens"]) for row in curves[(seed, controller)])
                for seed in seeds
                for controller in PRIMARY
            )
            token_targets = targets_from_overlap(token_lower, token_upper)
            accuracy_lower = max(
                min(float(row["accuracy"]) for row in curves[(seed, controller)])
                for seed in seeds
                for controller in PRIMARY
            )
            accuracy_upper = min(
                max(float(row["accuracy"]) for row in curves[(seed, controller)])
                for seed in seeds
                for controller in PRIMARY
            )
            accuracy_targets = accuracy_grid(accuracy_lower, accuracy_upper)
            panel_key = f"{model}/{cohort}"
            overlap_report[panel_key] = {
                "token_overlap": {"lower": token_lower, "upper": token_upper},
                "token_targets": [{"name": name, "value": value} for name, value in token_targets],
                "accuracy_overlap": {"lower": accuracy_lower, "upper": accuracy_upper},
                "accuracy_targets": accuracy_targets,
            }

            for seed in seeds:
                for target_name, target in token_targets:
                    for controller in ALL_CONTROLLERS:
                        point, distance, matched = nearest_token_point(
                            curves[(seed, controller)], target
                        )
                        result = {
                            "model": model,
                            "cohort": cohort,
                            "training_seed": seed,
                            "target_name": target_name,
                            "target_tokens": target,
                            "controller": controller,
                            "matched": matched,
                            "absolute_token_distance": distance,
                            **{
                                key: point[key]
                                for key in point
                                if key
                                not in {"model", "cohort", "training_seed", "controller"}
                            },
                        }
                        if not matched:
                            for key in (
                                "margin",
                                "stop_signature_sha256",
                                "accuracy",
                                "mean_reasoning_tokens",
                                "mean_finalization_tokens",
                                "mean_total_tokens",
                                "negative_flip_incident_rate",
                                "positive_flip_capture_rate",
                                "premature_stop_error_rate",
                                "prevented_full_budget_damage_rate",
                            ):
                                result[key] = None
                        else:
                            selected[
                                (
                                    "matched_token",
                                    panel_key,
                                    seed,
                                    target_name,
                                    controller,
                                    "point",
                                )
                            ] = point
                        token_rows.append(result)
                for target in accuracy_targets:
                    target_name = f"accuracy_{target:.12g}"
                    for controller in ALL_CONTROLLERS:
                        point = minimum_token_point(curves[(seed, controller)], target)
                        result = {
                            "model": model,
                            "cohort": cohort,
                            "training_seed": seed,
                            "target_name": target_name,
                            "target_accuracy": target,
                            "controller": controller,
                            "achievable": point is not None,
                        }
                        if point is None:
                            result.update(
                                {
                                    "margin": None,
                                    "stop_signature_sha256": None,
                                    "accuracy": None,
                                    "mean_reasoning_tokens": None,
                                    "mean_finalization_tokens": None,
                                    "mean_total_tokens": None,
                                    "negative_flip_incident_rate": None,
                                    "positive_flip_capture_rate": None,
                                    "premature_stop_error_rate": None,
                                    "prevented_full_budget_damage_rate": None,
                                }
                            )
                        else:
                            result.update({key: point[key] for key in point if key not in result})
                            selected[
                                (
                                    "matched_accuracy",
                                    panel_key,
                                    seed,
                                    target_name,
                                    controller,
                                    "point",
                                )
                            ] = point
                        accuracy_rows.append(result)

                all_points = [
                    row
                    for controller in ALL_CONTROLLERS
                    for row in curves[(seed, controller)]
                ]
                frontier = nondominated_indices(all_points)
                contributions: dict[str, int] = defaultdict(int)
                for index in frontier:
                    contributions[str(all_points[index]["controller"])] += 1
                dominance = {}
                for left in ALL_CONTROLLERS:
                    dominance[left] = {}
                    left_rows = [row for row in all_points if row["controller"] == left]
                    for right in ALL_CONTROLLERS:
                        if left == right:
                            continue
                        right_rows = [row for row in all_points if row["controller"] == right]
                        dominance[left][right] = sum(
                            any(
                                float(other["accuracy"]) >= float(candidate["accuracy"])
                                and float(other["mean_total_tokens"])
                                <= float(candidate["mean_total_tokens"])
                                and (
                                    float(other["accuracy"]) > float(candidate["accuracy"])
                                    or float(other["mean_total_tokens"])
                                    < float(candidate["mean_total_tokens"])
                                )
                                for other in right_rows
                            )
                            for candidate in left_rows
                        )
                pareto_panels[f"{panel_key}/seed-{seed}"] = {
                    "observed_point_count": len(all_points),
                    "nondominated_point_count": len(frontier),
                    "accuracy_range": [
                        min(float(row["accuracy"]) for row in all_points),
                        max(float(row["accuracy"]) for row in all_points),
                    ],
                    "token_range": [
                        min(float(row["mean_total_tokens"]) for row in all_points),
                        max(float(row["mean_total_tokens"]) for row in all_points),
                    ],
                    "controller_frontier_contribution": dict(sorted(contributions.items())),
                    "frontier_points": [
                        {
                            "controller": all_points[index]["controller"],
                            "accuracy": all_points[index]["accuracy"],
                            "mean_total_tokens": all_points[index]["mean_total_tokens"],
                            "stop_signature_sha256": all_points[index]["stop_signature_sha256"],
                        }
                        for index in sorted(
                            frontier,
                            key=lambda value: (
                                float(all_points[value]["mean_total_tokens"]),
                                -float(all_points[value]["accuracy"]),
                                str(all_points[value]["controller"]),
                            ),
                        )
                    ],
                    "pairwise_dominated_point_counts": dominance,
                }

    policy_rows = []
    outcome_cache: dict[tuple[str, str, int, str, str, str], list[dict[str, Any]]] = {}
    for key, point in sorted(selected.items()):
        family, panel_key, seed, target_name, controller, _ = key
        model, cohort = panel_key.split("/", 1)
        outcomes = reconstruct_outcomes(arrays[(model, cohort, seed)], point)
        outcome_cache[(family, panel_key, seed, target_name, controller, "rows")] = outcomes
        for row in outcomes:
            policy_rows.append(
                {
                    "analysis_family": family,
                    "model": model,
                    "cohort": cohort,
                    "training_seed": seed,
                    "target_name": target_name,
                    "controller": controller,
                    "margin": point["margin"],
                    "stop_signature_sha256": point["stop_signature_sha256"],
                    **row,
                }
            )

    inference = []
    raw_pvalues: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    token_inference_name = str(
        protocol["paired_inference"]["selected_operating_points"]["matched_token"]
    )
    metrics = [str(value) for value in protocol["paired_inference"]["metrics"]]
    resamples = int(protocol["paired_inference"]["bootstrap_resamples"])
    bootstrap_seed = int(protocol["paired_inference"]["bootstrap_seed"])
    for model in models:
        for cohort in cohorts:
            panel_key = f"{model}/{cohort}"
            accuracy_names = [
                f"accuracy_{value:.12g}" for value in overlap_report[panel_key]["accuracy_targets"]
            ]
            accuracy_inference_name = accuracy_names[(len(accuracy_names) - 1) // 2]
            for family, target_name in (
                ("matched_token", token_inference_name),
                ("matched_accuracy", accuracy_inference_name),
            ):
                for seed in seeds:
                    for left_name, right_name in COMPARISONS:
                        left = outcome_cache.get(
                            (family, panel_key, seed, target_name, left_name, "rows")
                        )
                        right = outcome_cache.get(
                            (family, panel_key, seed, target_name, right_name, "rows")
                        )
                        if left is None or right is None:
                            inference.append(
                                {
                                    "status": "unmatched",
                                    "analysis_family": family,
                                    "model": model,
                                    "cohort": cohort,
                                    "training_seed": seed,
                                    "target_name": target_name,
                                    "left": left_name,
                                    "right": right_name,
                                }
                            )
                            continue
                        result = {
                            "status": "defined",
                            "analysis_family": family,
                            "model": model,
                            "cohort": cohort,
                            "training_seed": seed,
                            "target_name": target_name,
                            "left": left_name,
                            "right": right_name,
                            "difference_direction": "left_minus_right",
                            "metrics": {},
                            "trajectory_level_exact_mcnemar_pvalue_sensitivity": (
                                paired_correctness(left, right)
                            ),
                        }
                        comparison_key = (
                            f"{model}/{cohort}/seed-{seed}/{target_name}/{left_name}_vs_{right_name}"
                        )
                        raw_pvalues[(family, "mcnemar")][comparison_key] = result[
                            "trajectory_level_exact_mcnemar_pvalue_sensitivity"
                        ]
                        for metric in metrics:
                            interval = paired_item_bootstrap_difference(
                                left,
                                right,
                                metric,
                                resamples=resamples,
                                seed=bootstrap_seed,
                            )
                            pvalue = paired_wilcoxon_pvalue(left, right, metric)
                            result["metrics"][metric] = {
                                "item_clustered_bootstrap": interval,
                                "item_level_wilcoxon_pvalue": pvalue,
                            }
                            raw_pvalues[(family, metric)][comparison_key] = pvalue
                        result["comparison_key"] = comparison_key
                        inference.append(result)

    adjusted = {
        family_metric: holm_adjust(values)
        for family_metric, values in raw_pvalues.items()
        if values
    }
    for row in inference:
        if row["status"] != "defined":
            continue
        key = row["comparison_key"]
        family = row["analysis_family"]
        row["trajectory_level_exact_mcnemar_holm_sensitivity"] = adjusted[
            (family, "mcnemar")
        ][key]
        for metric in metrics:
            row["metrics"][metric]["item_level_wilcoxon_holm"] = adjusted[
                (family, metric)
            ][key]

    summaries = {}
    grouped_effects: dict[tuple[str, str, str, str, str, str], list[float]] = defaultdict(list)
    for row in inference:
        if row["status"] != "defined":
            continue
        for metric in metrics:
            grouped_effects[
                (
                    row["analysis_family"],
                    row["model"],
                    row["cohort"],
                    row["target_name"],
                    f"{row['left']}_minus_{row['right']}",
                    metric,
                )
            ].append(row["metrics"][metric]["item_clustered_bootstrap"]["estimate"])
    for key, values in sorted(grouped_effects.items()):
        summaries["/".join(key)] = seed_summary(values)

    token_path = output_root / "matched_token_summary.csv"
    accuracy_path = output_root / "matched_accuracy_summary.csv"
    pareto_path = output_root / "pareto_summary.json"
    policy_path = output_root / "matched_policy_rows.jsonl"
    report_path = output_root / "matched_frontier_report.json"
    write_csv(token_path, token_rows)
    write_csv(accuracy_path, accuracy_rows)
    atomic_write_json(
        pareto_path,
        {
            "status": "ok",
            "analysis_role": protocol["analysis_role"],
            "panels": pareto_panels,
        },
    )
    atomic_write_text(
        policy_path,
        "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in policy_rows),
    )
    report = {
        "status": "ok",
        "analysis_role": protocol["analysis_role"],
        "protocol_sha256": protocol_hash,
        "oracle_protocol_sha256": args.oracle_protocol_sha256.lower(),
        "code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "unit_count": len(points),
        "matched_token_row_count": len(token_rows),
        "matched_accuracy_row_count": len(accuracy_rows),
        "matched_policy_row_count": len(policy_rows),
        "overlaps": overlap_report,
        "paired_inference": inference,
        "training_seed_effect_summaries": summaries,
        "statistical_unit": "item with decoder seeds nested within item; training seeds separate",
        "interpolation_used": False,
        "extrapolation_used": False,
    }
    atomic_write_json(report_path, report)
    output_hashes = {
        path.name: sha256_file(path)
        for path in (token_path, accuracy_path, pareto_path, policy_path, report_path)
    }
    atomic_write_json(
        output_root / "input_output_sha256.json",
        {
            "status": "ok",
            "protocol_sha256": protocol_hash,
            "inputs": dict(sorted(input_hashes.items())),
            "outputs": output_hashes,
        },
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "unit_count": len(points),
                "matched_token_rows": len(token_rows),
                "matched_accuracy_rows": len(accuracy_rows),
                "paired_comparisons": len(inference),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

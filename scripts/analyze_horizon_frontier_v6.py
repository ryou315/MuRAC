"""Analyze exact matched frontiers for frozen horizon-adapted controllers."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from murac.evaluation.oracle_damage import stop_indices_from_gaps
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, git_commit
from murac.statistics.paired import (
    paired_item_bootstrap_difference,
    paired_wilcoxon_pvalue,
)
from scripts.analyze_matched_frontier_v6 import (
    accuracy_grid,
    compress_curve,
    load_points,
    minimum_token_point,
    nearest_token_point,
    nondominated_indices,
    paired_correctness,
    read_json,
    read_yaml,
    seed_summary,
    targets_from_overlap,
    write_csv,
)

PRIMARY = ("murac-full", "murac-damage-disabled")
ALL_CONTROLLERS = (*PRIMARY, "fixed-full-budget")
GAP_KEYS = {
    "murac-full": "full_gap",
    "murac-damage-disabled": "disabled_gap",
}
COMPARISON = "murac-full_minus_murac-damage-disabled"


def score_arrays(path: Path) -> dict[str, Any]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grouped[(str(row["item_id"]), int(row["trajectory_seed"]))].append(row)
    keys = sorted(grouped)
    if len(keys) != 1000 or len({key[0] for key in keys}) != 500:
        raise RuntimeError("horizon score rows do not use the frozen support")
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
            raise RuntimeError("horizon score checkpoints are not contiguous")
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
    if controller not in GAP_KEYS:
        raise RuntimeError("paired reconstruction requires a scored primary controller")
    indices = stop_indices_from_gaps(
        arrays["gaps"][GAP_KEYS[controller]],
        arrays["lengths"],
        margin=float(point["margin"]),
    )
    signature = hashlib.sha256(np.asarray(indices, dtype="<i2").tobytes()).hexdigest()
    if signature != str(point["stop_signature_sha256"]):
        raise RuntimeError("matched horizon point cannot be reconstructed")
    row_indices = np.arange(len(indices))
    selected_correct = arrays["correctness"][row_indices, indices]
    selected_reasoning = arrays["reasoning"][row_indices, indices]
    selected_finalization = arrays["finalization"][row_indices, indices]
    full_correct = arrays["correctness"][row_indices, arrays["lengths"] - 1]
    negative = ~selected_correct & arrays["prefix_correct"][row_indices, indices]
    premature = ~selected_correct & full_correct
    return [
        {
            "item_id": item_id,
            "trajectory_seed": decoder_seed,
            "correct": bool(selected_correct[row_index]),
            "total_tokens": int(
                selected_reasoning[row_index] + selected_finalization[row_index]
            ),
            "negative_flip_incident": bool(negative[row_index]),
            "premature_stop_error": bool(premature[row_index]),
        }
        for row_index, (item_id, decoder_seed) in enumerate(arrays["keys"])
    ]


def _write_gzip_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows
    ).encode("utf-8")
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as handle:
        handle.write(payload)
    path.write_bytes(buffer.getvalue())


def _selected_point_fields(point: dict[str, Any]) -> dict[str, Any]:
    return {
        key: point[key]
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
        )
    }


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    protocol_path = args.protocol.resolve()
    protocol = read_yaml(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    if protocol_hash != args.protocol_sha256.lower():
        raise RuntimeError("horizon matched-frontier protocol hash mismatch")
    repo_root = protocol_path.parents[3]
    score_root = args.score_root.resolve()
    orchestration_path = score_root / "orchestration_summary.json"
    orchestration = read_json(orchestration_path)
    if (
        orchestration.get("status") != "ok"
        or orchestration.get("protocol_sha256") != protocol_hash
        or orchestration.get("expected_unit_count") != 30
        or orchestration.get("completed_unit_count") != 30
        or orchestration.get("base_model_generation_invoked") is not False
    ):
        raise RuntimeError("horizon score replay orchestration is incomplete")
    models = [str(value) for value in protocol["models"]]
    horizons = [int(value) for value in protocol["horizons"]]
    seeds = [int(value) for value in protocol["controller_training_seeds"]]
    points: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    arrays: dict[tuple[str, int, int], dict[str, Any]] = {}
    input_paths: dict[str, Path] = {
        "frontier_protocol": protocol_path,
        "score_orchestration": orchestration_path,
    }
    for model in models:
        for horizon in horizons:
            for seed in seeds:
                unit = score_root / model / f"horizon-{horizon}" / f"seed-{seed}"
                report_path = unit / "horizon_frontier_unit_report.json"
                report = read_json(report_path)
                if (
                    report.get("status") != "ok"
                    or report.get("protocol_sha256") != protocol_hash
                    or report.get("item_count") != 500
                    or report.get("trajectory_count") != 1000
                    or report.get("base_model_generation_invoked") is not False
                    or report.get("restricted_content_exported") is not False
                ):
                    raise RuntimeError(f"horizon score replay unit is invalid: {unit}")
                point_path = unit / "operating_points.csv"
                score_path = unit / "checkpoint_scores.jsonl"
                points[(model, horizon, seed)] = load_points(point_path)
                arrays[(model, horizon, seed)] = score_arrays(score_path)
                for path in (
                    report_path,
                    point_path,
                    score_path,
                    unit / "input_output_sha256.json",
                ):
                    input_paths[str(path)] = path

    token_rows = []
    accuracy_rows = []
    pareto_panels = {}
    overlap_report = {}
    selected: dict[tuple[str, str, int, int, str, str], dict[str, Any]] = {}
    for model in models:
        for horizon in horizons:
            curves: dict[tuple[int, str], list[dict[str, Any]]] = {}
            for seed in seeds:
                unit_points = points[(model, horizon, seed)]
                for controller in ALL_CONTROLLERS:
                    kind = (
                        "single_point"
                        if controller == "fixed-full-budget"
                        else "exact_deterministic"
                    )
                    rows = [
                        row
                        for row in unit_points
                        if row["controller"] == controller and row["curve_kind"] == kind
                    ]
                    if not rows:
                        raise RuntimeError(
                            f"missing {controller} curve for {model}/horizon-{horizon}/seed-{seed}"
                        )
                    curves[(seed, controller)] = compress_curve(rows)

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
            panel = f"{model}/horizon-{horizon}"
            overlap_report[panel] = {
                "token_overlap": {"lower": token_lower, "upper": token_upper},
                "token_targets": [
                    {"name": name, "value": value} for name, value in token_targets
                ],
                "accuracy_overlap": {"lower": accuracy_lower, "upper": accuracy_upper},
                "accuracy_targets": accuracy_targets,
            }
            for seed in seeds:
                for target_name, target in token_targets:
                    for controller in PRIMARY:
                        point, distance, matched = nearest_token_point(
                            curves[(seed, controller)], target
                        )
                        row = {
                            "model": model,
                            "horizon": horizon,
                            "training_seed": seed,
                            "target_name": target_name,
                            "target_tokens": target,
                            "controller": controller,
                            "matched": matched,
                            "absolute_token_distance": distance,
                        }
                        if matched:
                            row.update(_selected_point_fields(point))
                            selected[
                                (
                                    "matched_token",
                                    model,
                                    horizon,
                                    seed,
                                    target_name,
                                    controller,
                                )
                            ] = point
                        else:
                            row.update({key: None for key in _selected_point_fields(point)})
                        token_rows.append(row)
                for target in accuracy_targets:
                    target_name = f"accuracy_{target:.12g}"
                    for controller in PRIMARY:
                        point = minimum_token_point(curves[(seed, controller)], target)
                        row = {
                            "model": model,
                            "horizon": horizon,
                            "training_seed": seed,
                            "target_name": target_name,
                            "target_accuracy": target,
                            "controller": controller,
                            "achievable": point is not None,
                        }
                        if point is not None:
                            row.update(_selected_point_fields(point))
                            selected[
                                (
                                    "matched_accuracy",
                                    model,
                                    horizon,
                                    seed,
                                    target_name,
                                    controller,
                                )
                            ] = point
                        else:
                            row.update(
                                {
                                    key: None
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
                                    )
                                }
                            )
                        accuracy_rows.append(row)

                all_points = [
                    row
                    for controller in ALL_CONTROLLERS
                    for row in curves[(seed, controller)]
                ]
                frontier = nondominated_indices(all_points)
                contributions: dict[str, int] = defaultdict(int)
                for index in frontier:
                    contributions[str(all_points[index]["controller"])] += 1
                pareto_panels[f"{panel}/seed-{seed}"] = {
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
                            "stop_signature_sha256": all_points[index][
                                "stop_signature_sha256"
                            ],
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
                }

    policy_rows = []
    outcomes: dict[tuple[str, str, int, int, str, str], list[dict[str, Any]]] = {}
    for key, point in sorted(selected.items()):
        family, model, horizon, seed, target_name, controller = key
        rows = reconstruct_outcomes(arrays[(model, horizon, seed)], point)
        outcomes[key] = rows
        for row in rows:
            policy_rows.append(
                {
                    "analysis_family": family,
                    "model": model,
                    "horizon": horizon,
                    "training_seed": seed,
                    "target_name": target_name,
                    "controller": controller,
                    "margin": point["margin"],
                    "stop_signature_sha256": point["stop_signature_sha256"],
                    **row,
                }
            )

    inference = []
    effects: dict[str, list[float]] = defaultdict(list)
    token_inference_name = str(
        protocol["paired_inference"]["selected_operating_points"]["matched_token"]
    )
    metrics = [str(value) for value in protocol["paired_inference"]["metrics"]]
    resamples = int(protocol["paired_inference"]["bootstrap_resamples"])
    bootstrap_seed = int(protocol["paired_inference"]["bootstrap_seed"])
    for model in models:
        for horizon in horizons:
            accuracy_targets = overlap_report[f"{model}/horizon-{horizon}"][
                "accuracy_targets"
            ]
            accuracy_inference_target = accuracy_targets[len(accuracy_targets) // 2]
            accuracy_inference_name = f"accuracy_{accuracy_inference_target:.12g}"
            for family, target_name in (
                ("matched_token", token_inference_name),
                ("matched_accuracy", accuracy_inference_name),
            ):
                for metric in metrics:
                    effects.setdefault(
                        (
                            f"{family}/{model}/horizon-{horizon}/{target_name}/"
                            f"{COMPARISON}/{metric}"
                        ),
                        [],
                    )
                for seed in seeds:
                    left_key = (family, model, horizon, seed, target_name, PRIMARY[0])
                    right_key = (family, model, horizon, seed, target_name, PRIMARY[1])
                    if left_key not in outcomes or right_key not in outcomes:
                        inference.append(
                            {
                                "analysis_family": family,
                                "model": model,
                                "horizon": horizon,
                                "training_seed": seed,
                                "target_name": target_name,
                                "comparison": COMPARISON,
                                "defined": False,
                                "reason": "strict_caliper_or_achievability_match_missing",
                            }
                        )
                        continue
                    left = outcomes[left_key]
                    right = outcomes[right_key]
                    for metric in metrics:
                        interval = paired_item_bootstrap_difference(
                            left,
                            right,
                            metric,
                            resamples=resamples,
                            seed=bootstrap_seed,
                        )
                        row = {
                            "analysis_family": family,
                            "model": model,
                            "horizon": horizon,
                            "training_seed": seed,
                            "target_name": target_name,
                            "comparison": COMPARISON,
                            "metric": metric,
                            "defined": True,
                            **interval,
                        }
                        if metric == "correct":
                            row["paired_sensitivity_pvalue"] = paired_correctness(left, right)
                        elif metric == "total_tokens":
                            row["paired_sensitivity_pvalue"] = paired_wilcoxon_pvalue(
                                left, right, metric
                            )
                        inference.append(row)
                        summary_key = (
                            f"{family}/{model}/horizon-{horizon}/{target_name}/"
                            f"{COMPARISON}/{metric}"
                        )
                        effects[summary_key].append(float(interval["estimate"]))

    effect_summaries = {key: seed_summary(values) for key, values in sorted(effects.items())}
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    token_path = output_root / "horizon_matched_token_summary.csv"
    accuracy_path = output_root / "horizon_matched_accuracy_summary.csv"
    pareto_path = output_root / "horizon_pareto_summary.json"
    policy_path = output_root / "horizon_matched_policy_rows.jsonl.gz"
    write_csv(token_path, token_rows)
    write_csv(accuracy_path, accuracy_rows)
    atomic_write_json(pareto_path, {"status": "ok", "panels": pareto_panels})
    _write_gzip_jsonl(policy_path, policy_rows)
    report = {
        "status": "ok",
        "analysis_code_commit": git_commit(repo_root),
        "protocol_sha256": protocol_hash,
        "score_orchestration_sha256": sha256_file(orchestration_path),
        "overlap": overlap_report,
        "paired_inference": inference,
        "training_seed_effect_summaries": effect_summaries,
        "interpretation_contract": {
            "same_margin_is_not_same_operating_point": True,
            "interpolation_used": False,
            "extrapolation_used": False,
            "unmatched_strict_caliper_rows_are_na": True,
            "training_seeds_analyzed_separately": True,
            "historical_zero_shot_is_separate": True,
        },
    }
    report_path = output_root / "horizon_matched_frontier_report.json"
    atomic_write_json(report_path, report)
    for path in (token_path, accuracy_path, pareto_path, policy_path, report_path):
        input_paths[f"output:{path.name}"] = path
    seal_path = output_root / "input_output_sha256.json"
    atomic_write_json(
        seal_path,
        {
            "status": "ok",
            "protocol_sha256": protocol_hash,
            "code_commit": git_commit(repo_root),
            "inputs": {
                name: {"path": str(path), "sha256": sha256_file(path)}
                for name, path in sorted(input_paths.items())
                if not name.startswith("output:")
            },
            "outputs": {
                path.name: sha256_file(path)
                for path in (token_path, accuracy_path, pareto_path, policy_path, report_path)
            },
        },
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--score-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    return parser


def main() -> int:
    report = analyze(build_parser().parse_args())
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

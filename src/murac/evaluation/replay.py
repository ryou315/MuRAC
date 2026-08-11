"""Leakage-aware offline replay for frozen checkpoint policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from murac.evaluation.prediction_metrics import summarize_binary_predictions
from murac.evaluation.split_selection import select_evaluation_records
from murac.labels.training_targets import cost_denominator
from murac.model.controller import ControllerConfig, MuRACController
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.statistics.cluster_bootstrap import (
    item_any_event_exact_interval,
    item_cluster_bootstrap,
)
from murac.training.dataset import controller_item_role, controller_item_split


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def replay_method_name(config: dict[str, Any], policy_source: str) -> str:
    """Resolve an optional frozen method label for cross-variant comparisons."""

    default = "murac-action-value" if policy_source == "action_value" else "murac-direct-policy"
    method_name = str(config.get("method_name", default)).strip()
    if not method_name:
        raise ValueError("method_name must be non-empty")
    return method_name


def choose_stop_index(
    action_values: np.ndarray,
    action_mask: np.ndarray,
    *,
    stop_margin: float = 0.0,
) -> int:
    """Replay a causal action-value sequence until the first STOP decision."""

    if action_values.ndim != 2 or action_mask.shape != action_values.shape:
        raise ValueError("action values and masks must share a two-dimensional shape")
    for index in range(len(action_values)):
        values = np.where(action_mask[index], action_values[index], -np.inf)
        if not np.isfinite(values).any():
            raise ValueError("each checkpoint must expose at least one action")
        continuation = values[1:]
        if not np.isfinite(continuation).any():
            return index
        if values[0] >= float(np.max(continuation)) + stop_margin:
            return index
    return len(action_values) - 1


def trajectory_outcome(
    trajectory: dict[str, Any],
    *,
    stop_index: int,
    method: str,
    controller_ms: float = 0.0,
) -> dict[str, Any]:
    checkpoints = trajectory["checkpoints"]
    if not 0 <= stop_index < len(checkpoints):
        raise ValueError("stop_index is outside the checkpoint sequence")
    selected = checkpoints[stop_index]
    earlier = checkpoints[:stop_index]
    return {
        "item_id": trajectory["item_id"],
        "trajectory_seed": int(trajectory["seed"]),
        "method": method,
        "stop_index": stop_index,
        "reasoning_tokens": int(selected["token_budget"]),
        "finalization_tokens": int(selected["finalization_tokens"]),
        "total_tokens": int(selected["token_budget"]) + int(selected["finalization_tokens"]),
        "correct": bool(selected["stop_correct"]),
        "full_budget_correct": bool(checkpoints[-1]["stop_correct"]),
        "negative_flip_incident": bool(
            not selected["stop_correct"] and any(row["stop_correct"] for row in earlier)
        ),
        "positive_flip_capture": bool(
            selected["stop_correct"] and any(not row["stop_correct"] for row in earlier)
        ),
        "premature_stop_error": bool(
            not selected["stop_correct"] and checkpoints[-1]["stop_correct"]
        ),
        "prevented_full_budget_damage": bool(
            selected["stop_correct"] and not checkpoints[-1]["stop_correct"]
        ),
        "controller_ms": float(controller_ms),
    }


def summarize_policy_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("policy rows must not be empty")

    def interval(name: str) -> dict[str, float]:
        samples = [{"item_id": row["item_id"], "value": float(row[name])} for row in rows]

        def mean_statistic(values: list[dict[str, Any]]) -> float:
            return sum(float(value["value"]) for value in values) / len(values)

        return item_cluster_bootstrap(samples, mean_statistic)

    event_names = (
        "negative_flip_incident",
        "positive_flip_capture",
        "premature_stop_error",
        "prevented_full_budget_damage",
    )

    return {
        "trajectory_count": len(rows),
        "item_count": len({row["item_id"] for row in rows}),
        "accuracy": interval("correct"),
        "reasoning_tokens": interval("reasoning_tokens"),
        "total_tokens": interval("total_tokens"),
        "negative_flip_incident_rate": interval("negative_flip_incident"),
        "positive_flip_capture_rate": interval("positive_flip_capture"),
        "premature_stop_error_rate": interval("premature_stop_error"),
        "prevented_full_budget_damage_rate": interval("prevented_full_budget_damage"),
        "mean_controller_ms": interval("controller_ms"),
        "sparse_event_item_sensitivity": {
            name: item_any_event_exact_interval(rows, name) for name in event_names
        },
    }


def calibrate_stop_margin(
    scored: list[dict[str, Any]],
    *,
    margins: list[float],
    lambda_cost: float,
    lambda_damage: float,
    utility_tolerance: float = 0.0,
    cost_mode: str = "fixed_budget_normalized",
    fixed_budget_tokens: float = 1024.0,
) -> dict[str, Any]:
    """Select a conservative STOP margin on item-disjoint calibration data."""

    if not scored or not margins:
        raise ValueError("margin calibration requires scored trajectories and margins")
    candidates = []
    for margin in sorted({float(value) for value in margins}):
        outcomes = []
        utilities = []
        for row in scored:
            trajectory = row["trajectory"]
            stop_index = choose_stop_index(row["values"], row["action_mask"], stop_margin=margin)
            outcome = trajectory_outcome(trajectory, stop_index=stop_index, method="calibration")
            maximum_budget = cost_denominator(
                trajectory["checkpoints"],
                cost_mode=cost_mode,
                fixed_budget_tokens=fixed_budget_tokens,
            )
            utility = (
                float(outcome["correct"])
                - lambda_cost * float(outcome["total_tokens"]) / maximum_budget
                - lambda_damage * float(outcome["negative_flip_incident"])
            )
            outcomes.append(outcome)
            utilities.append(utility)
        candidates.append(
            {
                "stop_margin": margin,
                "mean_utility": float(np.mean(utilities)),
                "accuracy": float(np.mean([row["correct"] for row in outcomes])),
                "mean_total_tokens": float(np.mean([row["total_tokens"] for row in outcomes])),
                "negative_flip_incident_rate": float(
                    np.mean([row["negative_flip_incident"] for row in outcomes])
                ),
            }
        )
    if utility_tolerance < 0.0:
        raise ValueError("utility_tolerance must be non-negative")
    best_utility = max(row["mean_utility"] for row in candidates)
    near_optimal = [
        row for row in candidates if row["mean_utility"] >= best_utility - utility_tolerance
    ]
    selected = max(
        near_optimal,
        key=lambda row: (
            row["accuracy"],
            row["mean_utility"],
            -row["mean_total_tokens"],
            row["stop_margin"],
        ),
    )
    return {
        "selected": selected,
        "lambda_cost": lambda_cost,
        "lambda_damage": lambda_damage,
        "utility_tolerance": utility_tolerance,
        "cost_mode": cost_mode,
        "fixed_budget_tokens": fixed_budget_tokens,
        "candidates": candidates,
    }


def evaluate_replay(config: dict[str, Any]) -> dict[str, Any]:
    trajectories = _read_jsonl(config["trajectory_records"])
    features = _read_jsonl(config["feature_manifest"])
    split = str(config["evaluation_split"])
    validation_ratio = float(config["validation_ratio"])
    calibration_config = config.get("calibration", {})
    calibrate_margin = bool(calibration_config.get("enabled", False))
    if split == "final_test":
        if calibrate_margin:
            raise ValueError("final_test replay forbids outcome-based margin calibration")
        trajectories = select_evaluation_records(
            trajectories,
            evaluation_split=split,
            validation_ratio=validation_ratio,
        )
    else:
        selected_ids = {
            f"{row['item_id']}-seed{row['seed']}"
            for row in trajectories
            if (
                controller_item_role(str(row["item_id"]), validation_ratio=validation_ratio)
                in {"calibration", "evaluation"}
                if calibrate_margin
                else controller_item_split(str(row["item_id"]), validation_ratio=validation_ratio)
                == split
            )
        }
        trajectories = [
            row for row in trajectories if f"{row['item_id']}-seed{row['seed']}" in selected_ids
        ]
    feature_map = {row["record_id"]: row for row in features}
    missing = [
        f"{row['item_id']}-seed{row['seed']}"
        for row in trajectories
        if f"{row['item_id']}-seed{row['seed']}" not in feature_map
    ]
    if missing:
        raise ValueError(f"evaluation trajectories missing features: {missing[:3]}")

    report = json.loads(Path(config["training_report"]).read_text(encoding="utf-8"))
    controller_config = ControllerConfig(**report["controller_config"])
    device = torch.device(str(config.get("device", "cpu")))
    model = MuRACController(controller_config).to(device)
    model.load_state_dict(load_file(config["controller_weights"], device=str(device)))
    model.eval()
    normalizer_mean = np.asarray(report["normalizer"]["mean"], dtype=np.float32)
    normalizer_scale = np.asarray(report["normalizer"]["scale"], dtype=np.float32)

    murac_rows = []
    scored_trajectories = []
    prediction_rows: dict[str, list[dict[str, Any]]] = {
        "p_now": [],
        "p_short": [],
        "damage_short": [],
    }
    fixed_rows: dict[str, list[dict[str, Any]]] = {
        f"fixed-{budget}": [] for budget in config["fixed_budgets"]
    }
    policy_source = str(config.get("policy_source", "action_value"))
    if policy_source not in {"action_value", "direct_policy"}:
        raise ValueError("policy_source must be action_value or direct_policy")
    method_name = replay_method_name(config, policy_source)
    with torch.inference_mode():
        for trajectory in trajectories:
            role = (
                "evaluation"
                if split == "final_test"
                else (
                    controller_item_role(
                        str(trajectory["item_id"]), validation_ratio=validation_ratio
                    )
                    if calibrate_margin
                    else "evaluation"
                )
            )
            record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
            with np.load(feature_map[record_id]["feature_file"]) as arrays:
                hidden = torch.from_numpy(arrays["hidden"].astype(np.float32)).unsqueeze(0)
                scalar_values = arrays["scalars"].astype(np.float32)
            scalars = torch.from_numpy(
                (scalar_values - normalizer_mean) / normalizer_scale
            ).unsqueeze(0)
            hidden = hidden.to(device)
            scalars = scalars.to(device)
            mask = torch.ones((1, hidden.shape[1]), dtype=torch.bool, device=device)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    outputs = model(hidden, scalars, checkpoint_mask=mask)
                    end.record()
                    end.synchronize()
                    controller_ms = float(start.elapsed_time(end))
            else:
                outputs = model(hidden, scalars, checkpoint_mask=mask)
                controller_ms = 0.0
            if policy_source == "action_value":
                score_tensor = outputs["action_values"]
            else:
                score_tensor = outputs["policy_logits"]
            values = score_tensor[0].detach().cpu().numpy()
            p_now_scores = torch.sigmoid(outputs["p_now_logits"])[0].cpu().numpy()
            p_short_scores = torch.sigmoid(outputs["p_short_logits"])[0].cpu().numpy()
            damage_scores = torch.sigmoid(outputs["damage_short_logits"])[0].cpu().numpy()
            for index, checkpoint in enumerate(trajectory["checkpoints"]):
                if role != "evaluation":
                    continue
                base = {
                    "item_id": trajectory["item_id"],
                    "trajectory_seed": int(trajectory["seed"]),
                    "checkpoint_index": index,
                }
                prediction_rows["p_now"].append(
                    {
                        **base,
                        "target": float(checkpoint["stop_correct"]),
                        "score": float(p_now_scores[index]),
                    }
                )
                if index + 1 < len(trajectory["checkpoints"]):
                    next_correct = bool(trajectory["checkpoints"][index + 1]["stop_correct"])
                    prediction_rows["p_short"].append(
                        {
                            **base,
                            "target": float(next_correct),
                            "score": float(p_short_scores[index]),
                        }
                    )
                    prediction_rows["damage_short"].append(
                        {
                            **base,
                            "target": float(checkpoint["stop_correct"] and not next_correct),
                            "score": float(damage_scores[index]),
                        }
                    )
            action_mask = np.zeros_like(values, dtype=np.bool_)
            action_mask[:, 0] = True
            if values.shape[1] >= 2:
                action_mask[:-1, 1] = True
            if values.shape[1] >= 3:
                action_mask[:-2, 2] = True
            scored_trajectories.append(
                {
                    "trajectory": trajectory,
                    "role": role,
                    "values": values,
                    "action_mask": action_mask,
                    "controller_ms": controller_ms,
                }
            )
            if role != "evaluation":
                continue
            for requested in config["fixed_budgets"]:
                available = [
                    index
                    for index, checkpoint in enumerate(trajectory["checkpoints"])
                    if int(checkpoint["token_budget"]) <= int(requested)
                ]
                fixed_index = available[-1] if available else 0
                fixed_rows[f"fixed-{requested}"].append(
                    trajectory_outcome(
                        trajectory,
                        stop_index=fixed_index,
                        method=f"fixed-{requested}",
                    )
                )

    calibration_report = None
    stop_margin = float(config.get("stop_margin", 0.0))
    if calibrate_margin:
        calibration_report = calibrate_stop_margin(
            [row for row in scored_trajectories if row["role"] == "calibration"],
            margins=calibration_config["stop_margins"],
            lambda_cost=float(calibration_config["lambda_cost"]),
            lambda_damage=float(calibration_config["lambda_damage"]),
            utility_tolerance=float(calibration_config.get("utility_tolerance", 0.0)),
            cost_mode=str(calibration_config.get("cost_mode", "fixed_budget_normalized")),
            fixed_budget_tokens=float(calibration_config.get("fixed_budget_tokens", 1024.0)),
        )
        stop_margin = float(calibration_report["selected"]["stop_margin"])
    for row in scored_trajectories:
        if row["role"] != "evaluation":
            continue
        stop_index = choose_stop_index(row["values"], row["action_mask"], stop_margin=stop_margin)
        murac_rows.append(
            trajectory_outcome(
                row["trajectory"],
                stop_index=stop_index,
                method=method_name,
                controller_ms=float(row["controller_ms"]),
            )
        )

    curve_config = config.get("operating_curve", {})
    curve_margins = sorted({float(value) for value in curve_config.get("stop_margins", [])})
    curve_rows: dict[str, list[dict[str, Any]]] = {}
    for margin in curve_margins:
        curve_method = f"{method_name}-margin-{margin:g}"
        curve_rows[curve_method] = []
        for row in scored_trajectories:
            if row["role"] != "evaluation":
                continue
            curve_stop_index = choose_stop_index(
                row["values"], row["action_mask"], stop_margin=margin
            )
            curve_rows[curve_method].append(
                {
                    **trajectory_outcome(
                        row["trajectory"],
                        stop_index=curve_stop_index,
                        method=curve_method,
                        controller_ms=float(row["controller_ms"]),
                    ),
                    "stop_margin": margin,
                }
            )

    all_rows = [*murac_rows, *[row for group in fixed_rows.values() for row in group]]
    output_dir = Path(config["output_dir"])
    atomic_write_text(
        output_dir / "policy_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in all_rows),
    )
    atomic_write_text(
        output_dir / "prediction_rows.jsonl",
        "".join(
            json.dumps({"head": head, **row}, sort_keys=True) + "\n"
            for head, head_rows in prediction_rows.items()
            for row in head_rows
        ),
    )
    atomic_write_text(
        output_dir / "operating_curve_rows.jsonl",
        "".join(
            json.dumps(row, sort_keys=True) + "\n" for rows in curve_rows.values() for row in rows
        ),
    )
    result = {
        "status": "ok",
        "evaluation_split": split,
        "stop_margin": stop_margin,
        "calibration": calibration_report,
        "operating_curve": {
            method: {
                "stop_margin": float(rows[0]["stop_margin"]),
                **summarize_policy_rows(rows),
            }
            for method, rows in curve_rows.items()
        },
        "code_commit": git_commit(),
        "methods": {
            method_name: summarize_policy_rows(murac_rows),
            **{method: summarize_policy_rows(rows) for method, rows in fixed_rows.items()},
        },
        "prediction_heads": {
            head: summarize_binary_predictions(head_rows)
            for head, head_rows in prediction_rows.items()
        },
    }
    atomic_write_json(output_dir / "replay_report.json", result)
    return result

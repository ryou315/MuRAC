"""Finite-grid lost-correct calibration for LearnStop-8."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from murac.evaluation.prediction_metrics import summarize_binary_predictions
from murac.evaluation.replay import summarize_policy_rows, trajectory_outcome
from murac.evaluation.split_selection import select_evaluation_records
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.training.learnstop import learnstop_features, score_learnstop
from murac.training.lynx import joined_lynx_records, lynx_role


def learnstop_stop_index(scores: np.ndarray, *, threshold: float) -> int:
    candidates = np.flatnonzero(scores[:-1] >= threshold)
    return int(candidates[0]) if len(candidates) else len(scores) - 1


def calibrate_lost_correct_risk(
    records: list[dict[str, Any]],
    scores: dict[str, np.ndarray],
    *,
    thresholds: list[float],
    alpha: float,
    delta: float,
) -> dict[str, Any]:
    if not records or not thresholds:
        raise ValueError("risk calibration requires trajectories and thresholds")
    unique_thresholds = sorted({float(value) for value in thresholds})
    correction = math.sqrt(math.log(len(unique_thresholds) / delta) / (2.0 * len(records)))
    candidates = []
    for threshold in unique_thresholds:
        stop_indices = [
            learnstop_stop_index(scores[row["record_id"]], threshold=threshold) for row in records
        ]
        losses = [
            float(
                row["checkpoints"][-1]["stop_correct"]
                and not row["checkpoints"][index]["stop_correct"]
            )
            for row, index in zip(records, stop_indices, strict=True)
        ]
        mean_tokens = float(
            np.mean(
                [
                    row["checkpoints"][index]["token_budget"]
                    for row, index in zip(records, stop_indices, strict=True)
                ]
            )
        )
        candidates.append(
            {
                "threshold": threshold,
                "empirical_lost_correct_risk": float(np.mean(losses)),
                "risk_upper_bound": min(1.0, float(np.mean(losses)) + correction),
                "mean_reasoning_tokens": mean_tokens,
            }
        )
    feasible = [row for row in candidates if row["risk_upper_bound"] <= alpha]
    selected = (
        min(feasible, key=lambda row: (row["mean_reasoning_tokens"], -row["threshold"]))
        if feasible
        else {
            "threshold": None,
            "empirical_lost_correct_risk": 0.0,
            "risk_upper_bound": 0.0,
            "mean_reasoning_tokens": float(
                np.mean([row["checkpoints"][-1]["token_budget"] for row in records])
            ),
            "fallback": True,
        }
    )
    return {
        "alpha": alpha,
        "delta": delta,
        "candidate_count": len(unique_thresholds),
        "finite_grid_correction": correction,
        "selected": selected,
        "candidates": candidates,
    }


def _probe_cost_outcome(
    row: dict[str, Any],
    *,
    stop_index: int,
    method: str,
    probe_token_cap: int,
) -> dict[str, Any]:
    outcome = trajectory_outcome(row["trajectory"], stop_index=stop_index, method=method)
    probe_tokens = (stop_index + 1) * probe_token_cap
    return {
        **outcome,
        "finalization_tokens": probe_tokens,
        "total_tokens": int(outcome["reasoning_tokens"]) + probe_tokens,
        "probe_count": stop_index + 1,
        "probe_token_cap": probe_token_cap,
    }


def evaluate_learnstop(config: dict[str, Any]) -> dict[str, Any]:
    validation_ratio = float(config["validation_ratio"])
    records = joined_lynx_records(config)
    evaluation_split = str(config.get("evaluation_split", "validation"))
    if evaluation_split == "final_test":
        calibration_config = {
            **config,
            "trajectory_records": config["calibration_trajectory_records"],
            "feature_manifest": config["calibration_feature_manifest"],
        }
        calibration_records = joined_lynx_records(calibration_config)
        evaluation = select_evaluation_records(
            records,
            evaluation_split=evaluation_split,
            validation_ratio=validation_ratio,
        )
    else:
        calibration_records = records
        evaluation = [
            row
            for row in records
            if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio) == "evaluation"
        ]
    calibration = [
        row
        for row in calibration_records
        if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio) == "calibration"
    ]
    weights = json.loads(Path(config["weights"]).read_text(encoding="utf-8"))
    maximum_reasoning_tokens = float(
        config.get(
            "maximum_reasoning_tokens",
            weights.get("maximum_reasoning_tokens", 1024.0),
        )
    )
    scores = {
        row["record_id"]: score_learnstop(
            learnstop_features(row, maximum_reasoning_tokens=maximum_reasoning_tokens),
            weights,
        )
        for row in [*calibration, *evaluation]
    }
    risk_config = config["risk_calibration"]
    calibrations = {
        f"{float(alpha):g}": calibrate_lost_correct_risk(
            calibration,
            scores,
            thresholds=risk_config["thresholds"],
            alpha=float(alpha),
            delta=float(risk_config["delta"]),
        )
        for alpha in risk_config["alpha"]
    }
    probe_token_cap = int(config["probe_token_cap"])
    method_rows = {}
    for alpha, calibration_report in calibrations.items():
        method = f"learnstop-a{alpha}"
        selected_threshold = calibration_report["selected"]["threshold"]
        threshold = float(selected_threshold) if selected_threshold is not None else float("inf")
        method_rows[method] = [
            _probe_cost_outcome(
                row,
                stop_index=learnstop_stop_index(scores[row["record_id"]], threshold=threshold),
                method=method,
                probe_token_cap=probe_token_cap,
            )
            for row in evaluation
        ]
    prediction_rows = [
        {
            "item_id": row["item_id"],
            "trajectory_seed": int(row["trajectory"]["seed"]),
            "checkpoint_index": index,
            "target": float(checkpoint["stop_correct"]),
            "score": float(scores[row["record_id"]][index]),
        }
        for row in evaluation
        for index, checkpoint in enumerate(row["checkpoints"])
    ]
    output_dir = Path(config["output_dir"])
    atomic_write_text(
        output_dir / "policy_rows.jsonl",
        "".join(
            json.dumps(row, sort_keys=True) + "\n" for rows in method_rows.values() for row in rows
        ),
    )
    atomic_write_text(
        output_dir / "prediction_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in prediction_rows),
    )
    report = {
        "status": "ok",
        "method": "LearnStop-8 compatible implementation",
        "probe_cost": (
            f"Each visited answer probe is conservatively charged at the configured "
            f"{probe_token_cap}-token cap."
        ),
        "code_commit": git_commit(),
        "evaluation_split": evaluation_split,
        "maximum_reasoning_tokens": maximum_reasoning_tokens,
        "calibration_trajectory_count": len(calibration),
        "evaluation_trajectory_count": len(evaluation),
        "calibrations": calibrations,
        "prediction": summarize_binary_predictions(prediction_rows),
        "methods": {method: summarize_policy_rows(rows) for method, rows in method_rows.items()},
    }
    atomic_write_json(output_dir / "learnstop_report.json", report)
    return report

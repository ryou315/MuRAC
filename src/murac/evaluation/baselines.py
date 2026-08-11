"""Training-split-only baselines for checkpoint allocation pilots."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from murac.evaluation.replay import summarize_policy_rows, trajectory_outcome
from murac.evaluation.split_selection import select_evaluation_records
from murac.labels.training_targets import cost_denominator
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.training.dataset import controller_item_role


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _policy_objective(
    trajectory: dict[str, Any],
    stop_index: int,
    *,
    lambda_cost: float,
    lambda_damage: float,
    cost_mode: str = "fixed_budget_normalized",
    fixed_budget_tokens: float = 1024.0,
) -> float:
    row = trajectory_outcome(trajectory, stop_index=stop_index, method="tuning")
    maximum = cost_denominator(
        trajectory["checkpoints"],
        cost_mode=cost_mode,
        fixed_budget_tokens=fixed_budget_tokens,
    )
    return (
        float(row["correct"])
        - lambda_cost * float(row["total_tokens"]) / maximum
        - lambda_damage * float(row["negative_flip_incident"])
    )


def _tune_threshold(
    trajectories: list[dict[str, Any]],
    scores: dict[str, np.ndarray],
    candidates: np.ndarray,
    *,
    stop_when: Callable[[np.ndarray, float], np.ndarray],
    lambda_cost: float,
    lambda_damage: float,
    cost_mode: str,
    fixed_budget_tokens: float,
) -> float:
    best_threshold = float(candidates[0])
    best_value = -np.inf
    for threshold in candidates:
        values = []
        for trajectory in trajectories:
            record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
            decisions = stop_when(scores[record_id], float(threshold))
            indices = np.flatnonzero(decisions)
            stop_index = int(indices[0]) if len(indices) else len(decisions) - 1
            values.append(
                _policy_objective(
                    trajectory,
                    stop_index,
                    lambda_cost=lambda_cost,
                    lambda_damage=lambda_damage,
                    cost_mode=cost_mode,
                    fixed_budget_tokens=fixed_budget_tokens,
                )
            )
        value = float(np.mean(values))
        if value > best_value:
            best_value = value
            best_threshold = float(threshold)
    return best_threshold


def _rows_from_scores(
    trajectories: list[dict[str, Any]],
    scores: dict[str, np.ndarray],
    *,
    threshold: float,
    stop_when: Callable[[np.ndarray, float], np.ndarray],
    method: str,
) -> list[dict[str, Any]]:
    rows = []
    for trajectory in trajectories:
        record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
        decisions = stop_when(scores[record_id], threshold)
        indices = np.flatnonzero(decisions)
        stop_index = int(indices[0]) if len(indices) else len(decisions) - 1
        rows.append(trajectory_outcome(trajectory, stop_index=stop_index, method=method))
    return rows


def _best_input_budget_label(
    trajectory: dict[str, Any],
    *,
    lambda_cost: float,
    lambda_damage: float,
    cost_mode: str = "fixed_budget_normalized",
    fixed_budget_tokens: float = 1024.0,
) -> int:
    values = [
        _policy_objective(
            trajectory,
            index,
            lambda_cost=lambda_cost,
            lambda_damage=lambda_damage,
            cost_mode=cost_mode,
            fixed_budget_tokens=fixed_budget_tokens,
        )
        for index in range(len(trajectory["checkpoints"]))
    ]
    return int(np.argmax(values))


def evaluate_pilot_baselines(config: dict[str, Any]) -> dict[str, Any]:
    development_trajectories = _read_jsonl(config["trajectory_records"])
    development_features = _read_jsonl(config["feature_manifest"])
    validation_ratio = float(config["validation_ratio"])
    train = [
        row
        for row in development_trajectories
        if controller_item_role(str(row["item_id"]), validation_ratio=validation_ratio)
        == "probe_train"
    ]
    calibration = [
        row
        for row in development_trajectories
        if controller_item_role(str(row["item_id"]), validation_ratio=validation_ratio)
        == "calibration"
    ]
    evaluation_split = str(config.get("evaluation_split", "validation"))
    if evaluation_split == "final_test":
        evaluation = select_evaluation_records(
            _read_jsonl(config["evaluation_trajectory_records"]),
            evaluation_split=evaluation_split,
            validation_ratio=validation_ratio,
        )
        evaluation_features = _read_jsonl(config["evaluation_feature_manifest"])
    else:
        evaluation = [
            row
            for row in development_trajectories
            if controller_item_role(str(row["item_id"]), validation_ratio=validation_ratio)
            == "evaluation"
        ]
        evaluation_features = []
    if not train or not calibration or not evaluation:
        raise RuntimeError("baseline split produced an empty train/calibration/evaluation role")
    lambda_cost = float(config["lambda_cost"])
    lambda_damage = float(config["lambda_damage"])
    cost_mode = str(config.get("cost_mode", "fixed_budget_normalized"))
    fixed_budget_tokens = float(config.get("fixed_budget_tokens", 1024.0))

    feature_rows = [*development_features, *evaluation_features]
    feature_map = {row["record_id"]: row for row in feature_rows}
    if len(feature_map) != len(feature_rows):
        raise ValueError("development and evaluation feature manifests overlap")
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for trajectory in [*development_trajectories, *evaluation]:
        record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
        with np.load(feature_map[record_id]["feature_file"]) as values:
            arrays[record_id] = (
                values["hidden"].astype(np.float32),
                values["scalars"].astype(np.float32),
            )

    scalar_specs = {
        "entropy-threshold": (1, lambda value, threshold: value <= threshold),
        "margin-threshold": (2, lambda value, threshold: value >= threshold),
        "lexical-repetition": (7, lambda value, threshold: value >= threshold),
    }
    method_rows: dict[str, list[dict[str, Any]]] = {}
    tuning: dict[str, Any] = {}
    for method, (feature_index, stop_when) in scalar_specs.items():
        scores = {record_id: value[1][:, feature_index] for record_id, value in arrays.items()}
        calibration_values = np.concatenate(
            [scores[f"{row['item_id']}-seed{row['seed']}"] for row in calibration]
        )
        candidates = np.unique(np.quantile(calibration_values, np.linspace(0.0, 1.0, 31)))
        threshold = _tune_threshold(
            calibration,
            scores,
            candidates,
            stop_when=stop_when,
            lambda_cost=lambda_cost,
            lambda_damage=lambda_damage,
            cost_mode=cost_mode,
            fixed_budget_tokens=fixed_budget_tokens,
        )
        tuning[method] = {"threshold": threshold}
        method_rows[method] = _rows_from_scores(
            evaluation,
            scores,
            threshold=threshold,
            stop_when=stop_when,
            method=method,
        )

    train_probe_x = []
    train_probe_y = []
    for trajectory in train:
        record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
        hidden, _ = arrays[record_id]
        train_probe_x.append(hidden[:, -1, 0, :])
        train_probe_y.extend(float(row["stop_correct"]) for row in trajectory["checkpoints"])
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=int(config["seed"]),
        ),
    )
    probe.fit(np.concatenate(train_probe_x), np.asarray(train_probe_y))
    probe_scores = {
        record_id: probe.predict_proba(value[0][:, -1, 0, :])[:, 1]
        for record_id, value in arrays.items()
    }
    probability_candidates = np.linspace(0.05, 0.95, 37)
    probe_threshold = _tune_threshold(
        calibration,
        probe_scores,
        probability_candidates,
        stop_when=lambda value, threshold: value >= threshold,
        lambda_cost=lambda_cost,
        lambda_damage=lambda_damage,
        cost_mode=cost_mode,
        fixed_budget_tokens=fixed_budget_tokens,
    )
    tuning["current-correctness-probe"] = {"threshold": probe_threshold}
    method_rows["current-correctness-probe"] = _rows_from_scores(
        evaluation,
        probe_scores,
        threshold=probe_threshold,
        stop_when=lambda value, threshold: value >= threshold,
        method="current-correctness-probe",
    )

    input_labels = [
        _best_input_budget_label(
            row,
            lambda_cost=lambda_cost,
            lambda_damage=lambda_damage,
            cost_mode=cost_mode,
            fixed_budget_tokens=fixed_budget_tokens,
        )
        for row in train
    ]
    input_allocator = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True),
        LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=int(config["seed"]),
        ),
    )
    input_allocator.fit([str(row["question"]) for row in train], input_labels)
    input_predictions = input_allocator.predict([str(row["question"]) for row in evaluation])
    method_rows["input-only-allocator"] = [
        trajectory_outcome(
            trajectory,
            stop_index=min(int(prediction), len(trajectory["checkpoints"]) - 1),
            method="input-only-allocator",
        )
        for trajectory, prediction in zip(evaluation, input_predictions, strict=True)
    ]

    output_dir = Path(config["output_dir"])
    all_rows = [row for rows in method_rows.values() for row in rows]
    atomic_write_text(
        output_dir / "baseline_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in all_rows),
    )
    report = {
        "status": "ok",
        "code_commit": git_commit(),
        "train_trajectories": len(train),
        "calibration_trajectories": len(calibration),
        "evaluation_trajectories": len(evaluation),
        "evaluation_split": evaluation_split,
        "cost_mode": cost_mode,
        "fixed_budget_tokens": fixed_budget_tokens,
        "tuning": tuning,
        "methods": {method: summarize_policy_rows(rows) for method, rows in method_rows.items()},
    }
    atomic_write_json(output_dir / "baseline_report.json", report)
    return report

"""Gittins-style stopping rule used by the Re-FORC-compatible baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from murac.evaluation.replay import summarize_policy_rows, trajectory_outcome
from murac.evaluation.split_selection import select_evaluation_records
from murac.model.reforc import ReFORCConfig, ReFORCForecaster
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.training.reforc import empirical_reward_grid


def reforc_stop_index(
    forecast: np.ndarray,
    budgets: np.ndarray,
    *,
    lambda_cost: float,
    fixed_budget_tokens: float = 1024.0,
) -> int:
    if forecast.ndim != 2 or forecast.shape[0] != forecast.shape[1]:
        raise ValueError("forecast must be a square state-by-horizon matrix")
    if budgets.ndim != 1 or len(budgets) != len(forecast):
        raise ValueError("budgets must align with forecast horizons")
    if lambda_cost < 0:
        raise ValueError("lambda_cost must be non-negative")
    maximum = float(fixed_budget_tokens)
    if maximum <= 0.0:
        raise ValueError("fixed_budget_tokens must be positive")
    best_reward = 0.0
    for index in range(len(budgets) - 1):
        current = float(np.clip(forecast[index, index], 0.0, 1.0))
        best_reward = max(best_reward, current)
        indices = np.arange(index + 1, len(budgets))
        probabilities = np.clip(forecast[index, indices], 1e-8, 1.0)
        costs = (budgets[indices] - budgets[index]) / maximum
        gittins = 1.0 - lambda_cost * costs / probabilities
        if float(np.max(gittins)) <= best_reward:
            return index
    return len(budgets) - 1


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_reforc(config: dict[str, Any]) -> dict[str, Any]:
    trajectories = _read_jsonl(config["trajectory_records"])
    features = {row["record_id"]: row for row in _read_jsonl(config["feature_manifest"])}
    reliability: dict[str, list[dict[str, Any]]] = {}
    if config.get("reliability_records"):
        for row in _read_jsonl(config["reliability_records"]):
            record_id = f"{row['item_id']}-seed{row['trajectory_seed']}"
            reliability.setdefault(record_id, []).append(row)
    validation_ratio = float(config["validation_ratio"])
    split = str(config["evaluation_split"])
    trajectories = select_evaluation_records(
        trajectories,
        evaluation_split=split,
        validation_ratio=validation_ratio,
    )
    training_report = json.loads(Path(config["training_report"]).read_text(encoding="utf-8"))
    model = ReFORCForecaster(ReFORCConfig(**training_report["model_config"]))
    device = torch.device(str(config.get("device", "cpu")))
    model.load_state_dict(load_file(config["weights"], device=str(device)))
    model.to(device).eval()
    method_rows: dict[str, list[dict[str, Any]]] = {
        f"reforc-c{value:g}": [] for value in config["lambda_cost"]
    }
    fixed_budget_tokens = float(config.get("fixed_budget_tokens", 1024.0))
    forecast_rows = []
    with torch.inference_mode():
        for trajectory in trajectories:
            record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
            with np.load(features[record_id]["feature_file"]) as arrays:
                hidden = torch.from_numpy(arrays["hidden"].astype(np.float32))
            forecast = model(hidden.unsqueeze(0).to(device))["mean"][0].cpu().numpy()
            time = len(trajectory["checkpoints"])
            forecast = forecast[:time, :time]
            if record_id in reliability:
                targets, target_mask = empirical_reward_grid(
                    trajectory["checkpoints"],
                    reliability[record_id],
                    horizon_count=training_report["model_config"]["horizon_count"],
                )
                for state_index, horizon_index in np.argwhere(target_mask):
                    forecast_rows.append(
                        {
                            "item_id": trajectory["item_id"],
                            "trajectory_seed": int(trajectory["seed"]),
                            "state_index": int(state_index),
                            "horizon_index": int(horizon_index),
                            "target": float(targets[state_index, horizon_index]),
                            "score": float(forecast[state_index, horizon_index]),
                        }
                    )
            budgets = np.asarray([row["token_budget"] for row in trajectory["checkpoints"]])
            for lambda_cost in config["lambda_cost"]:
                method = f"reforc-c{lambda_cost:g}"
                stop_index = reforc_stop_index(
                    forecast,
                    budgets,
                    lambda_cost=float(lambda_cost),
                    fixed_budget_tokens=fixed_budget_tokens,
                )
                method_rows[method].append(
                    trajectory_outcome(
                        trajectory,
                        stop_index=stop_index,
                        method=method,
                    )
                )

    target_values = np.asarray([row["target"] for row in forecast_rows])
    score_values = np.asarray([row["score"] for row in forecast_rows])
    correlation = (
        float(np.corrcoef(target_values, score_values)[0, 1])
        if len(target_values) and np.std(target_values) > 0 and np.std(score_values) > 0
        else None
    )
    output_dir = Path(config["output_dir"])
    all_policy_rows = [row for rows in method_rows.values() for row in rows]
    atomic_write_text(
        output_dir / "policy_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in all_policy_rows),
    )
    atomic_write_text(
        output_dir / "forecast_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in forecast_rows),
    )
    report = {
        "status": "ok",
        "method": training_report["method"],
        "deviation": training_report["deviation"],
        "code_commit": git_commit(),
        "evaluation_split": split,
        "cost_mode": "fixed_budget_normalized",
        "fixed_budget_tokens": fixed_budget_tokens,
        "forecast": (
            {
                "count": len(forecast_rows),
                "mse": float(np.mean((target_values - score_values) ** 2)),
                "mae": float(np.mean(np.abs(target_values - score_values))),
                "pearson": correlation,
            }
            if forecast_rows
            else None
        ),
        "methods": {method: summarize_policy_rows(rows) for method, rows in method_rows.items()},
    }
    atomic_write_json(output_dir / "reforc_report.json", report)
    return report

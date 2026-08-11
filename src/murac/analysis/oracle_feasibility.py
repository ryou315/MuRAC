"""M2 fixed-budget and realized Bellman-oracle feasibility analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from murac.hashing import sha256_file, sha256_json
from murac.labels.oracle import OracleResult, bellman_oracle
from murac.labels.training_targets import cost_denominator
from murac.reproducibility import atomic_write_json
from murac.schemas import ControllerAction
from murac.statistics.cluster_bootstrap import item_cluster_bootstrap


def _checkpoint_at_budget(row: dict[str, Any], requested_budget: int) -> dict[str, Any]:
    checkpoints = row["checkpoints"]
    for checkpoint in checkpoints:
        if int(checkpoint["token_budget"]) >= requested_budget:
            return checkpoint
    return checkpoints[-1]


def _simulate_oracle(row: dict[str, Any], result: OracleResult) -> dict[str, Any]:
    checkpoints = row["checkpoints"]
    index = 0
    negative_flips = 0
    long_actions = 0
    continuation_actions = 0
    while True:
        action = result.steps[index].action
        if action == ControllerAction.STOP:
            selected = checkpoints[index]
            return {
                "item_id": row["item_id"],
                "seed": row["seed"],
                "correct": bool(selected["stop_correct"]),
                "reasoning_tokens": int(selected["token_budget"]),
                "answer_tokens": int(selected["finalization_tokens"]),
                "total_tokens": int(selected["token_budget"])
                + int(selected["finalization_tokens"]),
                "negative_flips": negative_flips,
                "long_actions": long_actions,
                "continuation_actions": continuation_actions,
            }
        next_index = index + (2 if action == ControllerAction.CONTINUE_LONG else 1)
        negative_flips += int(
            bool(checkpoints[index]["stop_correct"])
            and not bool(checkpoints[next_index]["stop_correct"])
        )
        continuation_actions += 1
        long_actions += int(action == ControllerAction.CONTINUE_LONG)
        index = next_index


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def _paired_delta(
    policy: list[dict[str, Any]], reference: list[dict[str, Any]], key: str
) -> list[dict[str, Any]]:
    reference_map = {(row["item_id"], row["seed"]): row for row in reference}
    return [
        {
            "item_id": row["item_id"],
            "value": float(row[key]) - float(reference_map[(row["item_id"], row["seed"])][key]),
            "reference": float(reference_map[(row["item_id"], row["seed"])][key]),
        }
        for row in policy
    ]


def analyze_m2(config: dict[str, Any]) -> dict[str, Any]:
    input_path = Path(config["input_records"])
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise RuntimeError("M2 input contains no records")
    requested_budgets = tuple(int(value) for value in config["checkpoints"])
    bootstrap_resamples = int(config.get("bootstrap_resamples", 2000))

    fixed: list[dict[str, Any]] = []
    fixed_rows: dict[int, list[dict[str, Any]]] = {}
    for budget in requested_budgets:
        outcomes = []
        for row in rows:
            checkpoint = _checkpoint_at_budget(row, budget)
            outcomes.append(
                {
                    "item_id": row["item_id"],
                    "seed": row["seed"],
                    "correct": bool(checkpoint["stop_correct"]),
                    "reasoning_tokens": int(checkpoint["token_budget"]),
                    "answer_tokens": int(checkpoint["finalization_tokens"]),
                    "total_tokens": int(checkpoint["token_budget"])
                    + int(checkpoint["finalization_tokens"]),
                }
            )
        fixed_rows[budget] = outcomes
        fixed.append(
            {
                "budget": budget,
                "accuracy": _mean(outcomes, "correct"),
                "mean_total_tokens": _mean(outcomes, "total_tokens"),
            }
        )

    full_reference = fixed_rows[requested_budgets[-1]]
    policies: list[dict[str, Any]] = []
    for allow_long in (False, True):
        for lambda_cost in (float(value) for value in config["lambda_cost_grid"]):
            outcomes = []
            for row in rows:
                checkpoints = row["checkpoints"]
                maximum = cost_denominator(
                    checkpoints,
                    cost_mode=str(config.get("cost_mode", "fixed_budget_normalized")),
                    fixed_budget_tokens=float(config.get("fixed_budget_tokens", 1024.0)),
                )
                result = bellman_oracle(
                    [bool(point["stop_correct"]) for point in checkpoints],
                    [int(point["token_budget"]) for point in checkpoints],
                    lambda_cost=lambda_cost,
                    lambda_damage=float(config["lambda_damage"]),
                    token_cost_denominator=maximum,
                    controller_overhead=float(config["controller_overhead_tokens"]) / maximum,
                    answer_costs=[
                        float(point["finalization_tokens"]) / maximum for point in checkpoints
                    ],
                    allow_long=allow_long,
                )
                outcomes.append(_simulate_oracle(row, result))
            accuracy_delta = _paired_delta(outcomes, full_reference, "correct")
            token_delta = _paired_delta(outcomes, full_reference, "total_tokens")
            accuracy_ci = item_cluster_bootstrap(
                accuracy_delta,
                lambda sample: _mean(sample, "value"),
                resamples=bootstrap_resamples,
            )
            token_saving_ci = item_cluster_bootstrap(
                token_delta,
                lambda sample: -_mean(sample, "value") / _mean(sample, "reference"),
                resamples=bootstrap_resamples,
            )
            policies.append(
                {
                    "action_space": "stop-short-long" if allow_long else "stop-continue",
                    "lambda_cost": lambda_cost,
                    "accuracy": _mean(outcomes, "correct"),
                    "mean_total_tokens": _mean(outcomes, "total_tokens"),
                    "negative_flips": sum(int(value["negative_flips"]) for value in outcomes),
                    "long_action_rate": (
                        sum(int(value["long_actions"]) for value in outcomes)
                        / sum(int(value["continuation_actions"]) for value in outcomes)
                        if sum(int(value["continuation_actions"]) for value in outcomes)
                        else 0.0
                    ),
                    "accuracy_delta_vs_full_ci95": accuracy_ci,
                    "token_saving_vs_full_ci95": token_saving_ci,
                }
            )

    noninferiority_margin = float(config["accuracy_noninferiority_margin"])
    qualifying = [
        point
        for point in policies
        if point["accuracy_delta_vs_full_ci95"]["lower"] >= -noninferiority_margin
        and point["token_saving_vs_full_ci95"]["lower"] >= 0.15
    ]
    report = {
        "status": "go" if qualifying else "no_go",
        "analysis_type": "realized-trajectory-clairvoyant-diagnostic",
        "cost_mode": str(config.get("cost_mode", "fixed_budget_normalized")),
        "fixed_budget_tokens": float(config.get("fixed_budget_tokens", 1024.0)),
        "input_hash": sha256_file(input_path),
        "config_hash": sha256_json(config),
        "item_count": len({row["item_id"] for row in rows}),
        "trajectory_count": len(rows),
        "fixed_budget_results": fixed,
        "oracle_sweep": policies,
        "qualifying_points": qualifying,
        "warning": (
            "This is a realized-future upper-bound diagnostic, not deployable policy evidence."
        ),
    }
    output_dir = Path(config["output_dir"])
    atomic_write_json(output_dir / "m2_oracle_feasibility.json", report)
    return report

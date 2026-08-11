"""Empirical expected-oracle analysis from repeated full-horizon continuations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from murac.evaluation.replay import summarize_policy_rows, trajectory_outcome
from murac.labels.training_targets import (
    build_empirical_clairvoyant_targets,
    build_empirical_open_loop_targets,
)
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit


def replay_target_policy(policy: np.ndarray) -> tuple[int, list[int]]:
    """Follow STOP=0, SHORT=1, LONG=2 decisions over base-path states."""

    if policy.ndim != 1 or len(policy) == 0:
        raise ValueError("policy must be a non-empty vector")
    index = 0
    actions = []
    while index < len(policy) - 1:
        action = int(policy[index])
        actions.append(action)
        if action == 0:
            return index, actions
        step = 1 if action == 1 else 2 if action == 2 else 0
        if step == 0 or index + step >= len(policy):
            raise ValueError("policy selected an invalid continuation action")
        index += step
    actions.append(0)
    return len(policy) - 1, actions


def analyze_expected_oracle(config: dict[str, Any]) -> dict[str, Any]:
    trajectories = [
        json.loads(line)
        for line in Path(config["trajectory_records"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reliability = [
        json.loads(line)
        for line in Path(config["reliability_records"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reliability_map: dict[str, list[dict[str, Any]]] = {}
    for row in reliability:
        record_id = f"{row['item_id']}-seed{row['trajectory_seed']}"
        reliability_map.setdefault(record_id, []).append(row)
    allow_long = bool(config.get("allow_long", False))
    rows = []
    methods: dict[str, Any] = {}
    optimism_gaps: dict[str, Any] = {}
    for lambda_cost in config["lambda_cost"]:
        for lambda_damage in config["lambda_damage"]:
            setting = f"c{lambda_cost:g}-d{lambda_damage:g}"
            method_rows: dict[str, list[dict[str, Any]]] = {
                f"empirical-open-loop-{setting}": [],
                f"empirical-clairvoyant-upper-{setting}": [],
            }
            long_counts = {name: 0 for name in method_rows}
            decision_counts = {name: 0 for name in method_rows}
            continue_gaps = []
            policy_disagreements = []
            for trajectory in trajectories:
                record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
                if record_id not in reliability_map:
                    raise ValueError(f"missing reliability records for {record_id}")
                arguments = {
                    "lambda_cost": float(lambda_cost),
                    "lambda_damage": float(lambda_damage),
                    "controller_overhead_tokens": float(
                        config.get("controller_overhead_tokens", 0.0)
                    ),
                    "allow_long": allow_long,
                    "cost_mode": str(config.get("cost_mode", "fixed_budget_normalized")),
                    "fixed_budget_tokens": float(config.get("fixed_budget_tokens", 1024.0)),
                }
                open_loop = build_empirical_open_loop_targets(
                    trajectory["checkpoints"], reliability_map[record_id], **arguments
                )
                clairvoyant = build_empirical_clairvoyant_targets(
                    trajectory["checkpoints"], reliability_map[record_id], **arguments
                )
                for name, targets in (
                    (f"empirical-open-loop-{setting}", open_loop),
                    (f"empirical-clairvoyant-upper-{setting}", clairvoyant),
                ):
                    stop_index, actions = replay_target_policy(targets["policy"])
                    long_counts[name] += sum(action == 2 for action in actions)
                    decision_counts[name] += len(actions)
                    method_rows[name].append(
                        trajectory_outcome(
                            trajectory,
                            stop_index=stop_index,
                            method=name,
                        )
                    )
                valid_continue = open_loop["action_mask"][:, 1]
                continue_gaps.extend(
                    (
                        clairvoyant["action_utilities"][valid_continue, 1]
                        - open_loop["action_utilities"][valid_continue, 1]
                    ).tolist()
                )
                policy_disagreements.extend(
                    (open_loop["policy"][:-1] != clairvoyant["policy"][:-1]).tolist()
                )
            for name, values in method_rows.items():
                rows.extend(values)
                methods[name] = {
                    **summarize_policy_rows(values),
                    "long_action_rate": (
                        long_counts[name] / decision_counts[name] if decision_counts[name] else 0.0
                    ),
                }
            gap_values = np.asarray(continue_gaps, dtype=np.float64)
            optimism_gaps[setting] = {
                "continue_value_e_max_minus_max_e_mean": float(gap_values.mean()),
                "continue_value_gap_p95": float(np.quantile(gap_values, 0.95)),
                "continue_value_gap_max": float(gap_values.max()),
                "checkpoint_policy_disagreement_rate": float(np.mean(policy_disagreements)),
            }

    output_dir = Path(config["output_dir"])
    atomic_write_text(
        output_dir / "expected_oracle_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )
    report = {
        "status": "ok",
        "code_commit": git_commit(),
        "trajectory_count": len(trajectories),
        "prefix_count": len(reliability),
        "rollout_count": sum(len(row["rollouts"]) for row in reliability),
        "allow_long": allow_long,
        "target_semantics": {
            "empirical-open-loop": ("pool outcomes by horizon, then optimize one open-loop plan"),
            "empirical-clairvoyant-upper": (
                "optimize each complete realized suffix, then average; diagnostic only"
            ),
        },
        "cost_mode": str(config.get("cost_mode", "fixed_budget_normalized")),
        "fixed_budget_tokens": float(config.get("fixed_budget_tokens", 1024.0)),
        "optimism_gaps": optimism_gaps,
        "methods": methods,
    }
    atomic_write_json(output_dir / "expected_oracle_report.json", report)
    return report

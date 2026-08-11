"""Trajectory targets and explicitly labeled Monte Carlo surrogates."""

from __future__ import annotations

from typing import Any

import numpy as np

from murac.labels.oracle import bellman_oracle
from murac.schemas import ControllerAction

ACTION_INDEX = {
    ControllerAction.STOP: 0,
    ControllerAction.CONTINUE_SHORT: 1,
    ControllerAction.CONTINUE_LONG: 2,
}

COST_MODES = {
    "absolute_tokens",
    "fixed_budget_normalized",
    "trajectory_relative_legacy",
}


def cost_denominator(
    checkpoints: list[dict[str, Any]],
    *,
    cost_mode: str,
    fixed_budget_tokens: float,
) -> float:
    """Return the declared token-cost denominator.

    ``fixed_budget_normalized`` is the primary deployable scale because it is
    configured before a trajectory is observed. ``trajectory_relative_legacy``
    is retained only to reproduce withdrawn/legacy sensitivity results.
    """

    if not checkpoints:
        raise ValueError("checkpoints must not be empty")
    if cost_mode not in COST_MODES:
        raise ValueError(f"cost_mode must be one of {sorted(COST_MODES)}")
    if cost_mode == "absolute_tokens":
        return 1.0
    if cost_mode == "fixed_budget_normalized":
        if not np.isfinite(fixed_budget_tokens) or fixed_budget_tokens <= 0.0:
            raise ValueError("fixed_budget_tokens must be finite and positive")
        return float(fixed_budget_tokens)
    maximum = float(checkpoints[-1]["token_budget"])
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("legacy trajectory-relative denominator must be positive")
    return maximum


def state_conditional_feedback_value(next_state_action_values: np.ndarray) -> float:
    """Diagnostic value when the next action may depend on the observed state.

    Rows represent observable next states and columns represent feasible
    actions. This helper makes the information-order distinction testable; the
    archived reliability records do not contain the next-state features needed
    to use it as the primary training target.
    """

    values = np.asarray(next_state_action_values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("next_state_action_values must be a non-empty matrix")
    if not np.isfinite(values).all():
        raise ValueError("next-state action values must be finite")
    return float(np.max(values, axis=1).mean())


def _empty_targets(time: int, *, allow_long: bool) -> dict[str, np.ndarray]:
    action_count = 3 if allow_long else 2
    return {
        "p_now": np.zeros(time, dtype=np.float32),
        "p_short": np.zeros(time, dtype=np.float32),
        "p_long": np.zeros(time, dtype=np.float32),
        "damage_short": np.zeros(time, dtype=np.float32),
        "damage_long": np.zeros(time, dtype=np.float32),
        "policy": np.zeros(time, dtype=np.int64),
        "action_utilities": np.zeros((time, action_count), dtype=np.float32),
        "checkpoint_mask": np.ones(time, dtype=np.bool_),
        "short_mask": np.zeros(time, dtype=np.bool_),
        "long_mask": np.zeros(time, dtype=np.bool_),
        "action_mask": np.zeros((time, action_count), dtype=np.bool_),
    }


def build_realized_suffix_oracle_targets(
    checkpoints: list[dict[str, Any]],
    *,
    lambda_cost: float,
    lambda_damage: float,
    controller_overhead_tokens: float = 0.0,
    allow_long: bool = False,
    cost_mode: str = "fixed_budget_normalized",
    fixed_budget_tokens: float = 1024.0,
) -> dict[str, np.ndarray]:
    """Build a realized-path suffix-oracle diagnostic, not a primary target."""

    if not checkpoints:
        raise ValueError("checkpoints must not be empty")
    maximum = cost_denominator(
        checkpoints,
        cost_mode=cost_mode,
        fixed_budget_tokens=fixed_budget_tokens,
    )
    result = bellman_oracle(
        [bool(point["stop_correct"]) for point in checkpoints],
        [int(point["token_budget"]) for point in checkpoints],
        lambda_cost=lambda_cost,
        lambda_damage=lambda_damage,
        token_cost_denominator=maximum,
        controller_overhead=controller_overhead_tokens / maximum,
        answer_costs=[float(point["finalization_tokens"]) / maximum for point in checkpoints],
        allow_long=allow_long,
    )
    time = len(checkpoints)
    targets = _empty_targets(time, allow_long=allow_long)
    utilities = targets["action_utilities"]
    action_mask = targets["action_mask"]
    policy = targets["policy"]
    for step in result.steps:
        for action, value in step.action_values.items():
            action_index = ACTION_INDEX[action]
            if action_index < utilities.shape[1]:
                utilities[step.checkpoint_index, action_index] = value
                action_mask[step.checkpoint_index, action_index] = True
        policy[step.checkpoint_index] = ACTION_INDEX[step.action]

    current = np.asarray(
        [bool(point["stop_correct"]) for point in checkpoints],
        dtype=np.float32,
    )
    short = np.zeros(time, dtype=np.float32)
    damage_short = np.zeros(time, dtype=np.float32)
    short_mask = np.zeros(time, dtype=np.bool_)
    long = np.zeros(time, dtype=np.float32)
    damage_long = np.zeros(time, dtype=np.float32)
    long_mask = np.zeros(time, dtype=np.bool_)
    for index in range(time):
        if index + 1 < time:
            short[index] = current[index + 1]
            damage_short[index] = float(current[index] == 1 and current[index + 1] == 0)
            short_mask[index] = True
        if allow_long and index + 2 < time:
            long[index] = current[index + 2]
            damage_long[index] = float(current[index] == 1 and current[index + 2] == 0)
            long_mask[index] = True
    targets.update(
        {
            "p_now": current,
            "p_short": short,
            "p_long": long,
            "damage_short": damage_short,
            "damage_long": damage_long,
            "short_mask": short_mask,
            "long_mask": long_mask,
        }
    )
    return targets


def build_empirical_clairvoyant_targets(
    checkpoints: list[dict[str, Any]],
    reliability_records: list[dict[str, Any]],
    *,
    lambda_cost: float,
    lambda_damage: float,
    controller_overhead_tokens: float = 0.0,
    allow_long: bool = False,
    cost_mode: str = "fixed_budget_normalized",
    fixed_budget_tokens: float = 1024.0,
) -> dict[str, np.ndarray]:
    """Average suffix-oracle backups; this is a clairvoyant upper bound."""

    if not checkpoints:
        raise ValueError("checkpoints must not be empty")
    expected_indices = set(range(len(checkpoints) - 1))
    records = {int(row["checkpoint_index"]): row for row in reliability_records}
    if set(records) != expected_indices:
        raise ValueError("reliability records must cover every actionable checkpoint exactly once")

    time = len(checkpoints)
    maximum = cost_denominator(
        checkpoints,
        cost_mode=cost_mode,
        fixed_budget_tokens=fixed_budget_tokens,
    )
    targets = _empty_targets(time, allow_long=allow_long)
    targets["p_now"] = np.asarray(
        [bool(point["stop_correct"]) for point in checkpoints], dtype=np.float32
    )

    for index in range(time - 1):
        record = records[index]
        rollouts = list(record["rollouts"])
        if len(rollouts) < 2:
            raise ValueError("empirical Monte Carlo targets require at least two rollouts")
        utility_samples: list[np.ndarray] = []
        short_outcomes: list[float] = []
        long_outcomes: list[float] = []
        for rollout in rollouts:
            future = list(rollout.get("future_checkpoints", []))
            if len(future) != time - index - 1:
                raise ValueError("rollout does not contain the complete future horizon")
            path_correct = [
                bool(checkpoints[index]["stop_correct"]),
                *[bool(row["correct"]) for row in future],
            ]
            path_budgets = [
                int(checkpoints[index]["token_budget"]),
                *[int(row["token_budget"]) for row in future],
            ]
            answer_costs = [
                float(checkpoints[index]["finalization_tokens"]) / maximum,
                *[float(row["finalization_tokens"]) / maximum for row in future],
            ]
            result = bellman_oracle(
                path_correct,
                path_budgets,
                lambda_cost=lambda_cost,
                lambda_damage=lambda_damage,
                token_cost_denominator=maximum,
                controller_overhead=controller_overhead_tokens / maximum,
                answer_costs=answer_costs,
                allow_long=allow_long,
            )
            first = result.steps[0]
            sample = np.full(targets["action_utilities"].shape[1], np.nan, dtype=np.float32)
            for action, value in first.action_values.items():
                action_index = ACTION_INDEX[action]
                if action_index < len(sample):
                    sample[action_index] = value
            utility_samples.append(sample)
            short_outcomes.append(float(future[0]["correct"]))
            if len(future) >= 2:
                long_outcomes.append(float(future[1]["correct"]))

        samples = np.stack(utility_samples)
        valid = ~np.isnan(samples).all(axis=0)
        targets["action_utilities"][index, valid] = np.nanmean(samples[:, valid], axis=0)
        targets["action_mask"][index, valid] = True
        decision_values = np.where(
            targets["action_mask"][index],
            targets["action_utilities"][index],
            -np.inf,
        )
        targets["policy"][index] = int(np.argmax(decision_values))
        targets["p_short"][index] = float(np.mean(short_outcomes))
        targets["short_mask"][index] = True
        if targets["p_now"][index] == 1:
            targets["damage_short"][index] = 1.0 - targets["p_short"][index]
        if allow_long and long_outcomes:
            targets["p_long"][index] = float(np.mean(long_outcomes))
            targets["long_mask"][index] = True
            if targets["p_now"][index] == 1:
                targets["damage_long"][index] = 1.0 - targets["p_long"][index]

    terminal = time - 1
    targets["action_mask"][terminal, 0] = True
    terminal_answer_cost = float(checkpoints[terminal]["finalization_tokens"]) / maximum
    targets["action_utilities"][terminal, 0] = (
        targets["p_now"][terminal] - lambda_cost * terminal_answer_cost
    )
    targets["policy"][terminal] = 0
    return targets


def _open_loop_action_values(
    current_checkpoint: dict[str, Any],
    future_paths: list[list[dict[str, Any]]],
    *,
    maximum_budget: float,
    lambda_cost: float,
    lambda_damage: float,
    controller_overhead_tokens: float,
    allow_long: bool,
) -> np.ndarray:
    """Pool rollout outcomes by horizon, then optimize one open-loop plan."""

    if not future_paths or any(len(path) != len(future_paths[0]) for path in future_paths):
        raise ValueError("future paths must be non-empty and share a horizon")
    path_length = len(future_paths[0]) + 1
    action_count = 3 if allow_long else 2
    probabilities = np.zeros(path_length, dtype=np.float64)
    answer_costs = np.zeros(path_length, dtype=np.float64)
    budgets = np.zeros(path_length, dtype=np.float64)
    probabilities[0] = float(current_checkpoint["stop_correct"])
    answer_costs[0] = float(current_checkpoint["finalization_tokens"]) / maximum_budget
    budgets[0] = float(current_checkpoint["token_budget"])
    for offset in range(1, path_length):
        rows = [path[offset - 1] for path in future_paths]
        probabilities[offset] = float(np.mean([float(row["correct"]) for row in rows]))
        answer_costs[offset] = (
            float(np.mean([float(row["finalization_tokens"]) for row in rows])) / maximum_budget
        )
        distinct_budgets = {int(row["token_budget"]) for row in rows}
        if len(distinct_budgets) != 1:
            raise ValueError("rollouts disagree on a future checkpoint budget")
        budgets[offset] = float(distinct_budgets.pop())

    path_correctness = np.asarray(
        [
            [
                float(current_checkpoint["stop_correct"]),
                *[float(row["correct"]) for row in path],
            ]
            for path in future_paths
        ],
        dtype=np.float64,
    )
    values = np.zeros(path_length, dtype=np.float64)
    first_action_values = np.full(action_count, np.nan, dtype=np.float64)
    overhead = controller_overhead_tokens / maximum_budget
    for index in range(path_length - 1, -1, -1):
        candidates = [probabilities[index] - lambda_cost * answer_costs[index]]
        if index + 1 < path_length:
            damage = float(
                np.mean(
                    (path_correctness[:, index] == 1.0) & (path_correctness[:, index + 1] == 0.0)
                )
            )
            candidates.append(
                values[index + 1]
                - lambda_cost * ((budgets[index + 1] - budgets[index]) / maximum_budget + overhead)
                - lambda_damage * damage
            )
        if allow_long and index + 2 < path_length:
            damage = float(
                np.mean(
                    (path_correctness[:, index] == 1.0) & (path_correctness[:, index + 2] == 0.0)
                )
            )
            candidates.append(
                values[index + 2]
                - lambda_cost * ((budgets[index + 2] - budgets[index]) / maximum_budget + overhead)
                - lambda_damage * damage
            )
        values[index] = max(candidates)
        if index == 0:
            first_action_values[: len(candidates)] = candidates
    return first_action_values


def build_empirical_open_loop_targets(
    checkpoints: list[dict[str, Any]],
    reliability_records: list[dict[str, Any]],
    *,
    lambda_cost: float,
    lambda_damage: float,
    controller_overhead_tokens: float = 0.0,
    allow_long: bool = False,
    cost_mode: str = "fixed_budget_normalized",
    fixed_budget_tokens: float = 1024.0,
) -> dict[str, np.ndarray]:
    """Build an empirical open-loop Monte Carlo surrogate at each prefix.

    The backup pools correctness, cost and damage by nominal future horizon and
    then applies ``max`` once to the pooled mixture. It neither conditions the
    future action on sampled next-state features nor uses a complete sampled
    suffix to choose rollout-specific actions. The clairvoyant suffix oracle is
    retained separately as an optimistic diagnostic upper bound.
    """

    if not checkpoints:
        raise ValueError("checkpoints must not be empty")
    expected_indices = set(range(len(checkpoints) - 1))
    records = {int(row["checkpoint_index"]): row for row in reliability_records}
    if set(records) != expected_indices:
        raise ValueError("reliability records must cover every actionable checkpoint exactly once")

    time = len(checkpoints)
    maximum = cost_denominator(
        checkpoints,
        cost_mode=cost_mode,
        fixed_budget_tokens=fixed_budget_tokens,
    )
    targets = _empty_targets(time, allow_long=allow_long)
    targets["p_now"] = np.asarray(
        [bool(point["stop_correct"]) for point in checkpoints], dtype=np.float32
    )
    for index in range(time - 1):
        rollouts = list(records[index]["rollouts"])
        if len(rollouts) < 2:
            raise ValueError("empirical Monte Carlo targets require at least two rollouts")
        future_paths = [list(rollout.get("future_checkpoints", [])) for rollout in rollouts]
        expected_horizon = time - index - 1
        if any(len(path) != expected_horizon for path in future_paths):
            raise ValueError("rollout does not contain the complete future horizon")
        action_values = _open_loop_action_values(
            checkpoints[index],
            future_paths,
            maximum_budget=maximum,
            lambda_cost=lambda_cost,
            lambda_damage=lambda_damage,
            controller_overhead_tokens=controller_overhead_tokens,
            allow_long=allow_long,
        )
        valid = ~np.isnan(action_values)
        targets["action_utilities"][index, valid] = action_values[valid]
        targets["action_mask"][index, valid] = True
        targets["policy"][index] = int(np.nanargmax(action_values))
        short_outcomes = [float(path[0]["correct"]) for path in future_paths]
        targets["p_short"][index] = float(np.mean(short_outcomes))
        targets["short_mask"][index] = True
        if targets["p_now"][index] == 1:
            targets["damage_short"][index] = 1.0 - targets["p_short"][index]
        if allow_long and expected_horizon >= 2:
            long_outcomes = [float(path[1]["correct"]) for path in future_paths]
            targets["p_long"][index] = float(np.mean(long_outcomes))
            targets["long_mask"][index] = True
            if targets["p_now"][index] == 1:
                targets["damage_long"][index] = 1.0 - targets["p_long"][index]

    terminal = time - 1
    targets["action_mask"][terminal, 0] = True
    terminal_answer_cost = float(checkpoints[terminal]["finalization_tokens"]) / maximum
    targets["action_utilities"][terminal, 0] = (
        targets["p_now"][terminal] - lambda_cost * terminal_answer_cost
    )
    targets["policy"][terminal] = 0
    return targets


def build_realized_bellman_targets(
    checkpoints: list[dict[str, Any]],
    *,
    lambda_cost: float,
    lambda_damage: float,
    controller_overhead_tokens: float = 0.0,
    allow_long: bool = False,
    cost_mode: str = "fixed_budget_normalized",
    fixed_budget_tokens: float = 1024.0,
) -> dict[str, np.ndarray]:
    """Deprecated legacy alias for the realized suffix-oracle diagnostic."""
    return build_realized_suffix_oracle_targets(
        checkpoints,
        lambda_cost=lambda_cost,
        lambda_damage=lambda_damage,
        controller_overhead_tokens=controller_overhead_tokens,
        allow_long=allow_long,
        cost_mode=cost_mode,
        fixed_budget_tokens=fixed_budget_tokens,
    )

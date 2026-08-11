"""Finite-horizon diagnostic oracles.

The Bellman oracle is clairvoyant with respect to a realized frozen trajectory.
It is an analysis upper bound, never an online policy or an unbiased estimate of
expected action value under stochastic continuation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose
from typing import Final

from murac.generation.checkpoints import validate_checkpoints
from murac.schemas import ControllerAction

_PRIORITY: Final[tuple[ControllerAction, ...]] = (
    ControllerAction.STOP,
    ControllerAction.CONTINUE_SHORT,
    ControllerAction.CONTINUE_LONG,
)


@dataclass(frozen=True)
class OracleStep:
    checkpoint_index: int
    token_budget: int
    action: ControllerAction
    value: float
    action_values: dict[ControllerAction, float]


@dataclass(frozen=True)
class OracleResult:
    value: float
    steps: tuple[OracleStep, ...]


def _argmax_with_priority(values: dict[ControllerAction, float]) -> ControllerAction:
    best_value = max(values.values())
    for action in _PRIORITY:
        if action in values and isclose(values[action], best_value, rel_tol=1e-12, abs_tol=1e-12):
            return action
    raise AssertionError("unreachable")


def bellman_oracle(
    correctness: list[bool] | tuple[bool, ...],
    checkpoints: list[int] | tuple[int, ...],
    *,
    lambda_cost: float,
    lambda_damage: float,
    token_cost_denominator: float,
    controller_overhead: float = 0.0,
    answer_costs: list[float] | tuple[float, ...] | None = None,
    allow_long: bool = True,
) -> OracleResult:
    budgets = validate_checkpoints(checkpoints)
    outcomes = tuple(bool(value) for value in correctness)
    if len(outcomes) != len(budgets):
        raise ValueError("correctness and checkpoints must have equal length")
    if lambda_cost < 0 or lambda_damage < 0 or controller_overhead < 0:
        raise ValueError("costs and penalties must be non-negative")
    if token_cost_denominator <= 0:
        raise ValueError("token_cost_denominator must be positive")
    terminal_costs = tuple(answer_costs or (0.0,) * len(budgets))
    if len(terminal_costs) != len(budgets) or any(cost < 0 for cost in terminal_costs):
        raise ValueError("answer_costs must be non-negative and match checkpoints")

    cost_scale = float(token_cost_denominator)
    values = [0.0] * len(budgets)
    steps: list[OracleStep | None] = [None] * len(budgets)

    for index in range(len(budgets) - 1, -1, -1):
        action_values: dict[ControllerAction, float] = {
            ControllerAction.STOP: float(outcomes[index]) - lambda_cost * terminal_costs[index]
        }
        if index + 1 < len(budgets):
            damage = float(outcomes[index] and not outcomes[index + 1])
            token_cost = (budgets[index + 1] - budgets[index]) / cost_scale
            action_values[ControllerAction.CONTINUE_SHORT] = (
                values[index + 1]
                - lambda_cost * (token_cost + controller_overhead)
                - lambda_damage * damage
            )
        if allow_long and index + 2 < len(budgets):
            damage = float(outcomes[index] and not outcomes[index + 2])
            token_cost = (budgets[index + 2] - budgets[index]) / cost_scale
            action_values[ControllerAction.CONTINUE_LONG] = (
                values[index + 2]
                - lambda_cost * (token_cost + controller_overhead)
                - lambda_damage * damage
            )
        action = _argmax_with_priority(action_values)
        values[index] = action_values[action]
        steps[index] = OracleStep(index, budgets[index], action, values[index], action_values)

    return OracleResult(values[0], tuple(step for step in steps if step is not None))

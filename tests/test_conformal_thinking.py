import numpy as np
import pytest

from murac.evaluation.conformal_thinking import (
    bounded_mean_upper,
    calibrate_lower_slope,
    calibrate_upper_threshold,
    clopper_pearson_upper,
    conformal_thinking_stop,
    dynamic_lower_threshold,
)


def _records() -> list[dict]:
    return [
        {
            "record_id": "a",
            "checkpoints": [
                {"token_budget": 1, "stop_correct": False},
                {"token_budget": 2, "stop_correct": True},
                {"token_budget": 4, "stop_correct": True},
            ],
        },
        {
            "record_id": "b",
            "checkpoints": [
                {"token_budget": 1, "stop_correct": True},
                {"token_budget": 2, "stop_correct": True},
                {"token_budget": 4, "stop_correct": True},
            ],
        },
    ]


def test_risk_bounds_and_dynamic_threshold() -> None:
    assert clopper_pearson_upper(0, 100, delta=0.05) < 0.03
    assert bounded_mean_upper(np.zeros(1000), delta=0.05) < 0.04
    early = dynamic_lower_threshold(1, maximum_budget=4, slope=2, shift=0.5, lower=0.1, upper=0.4)
    late = dynamic_lower_threshold(4, maximum_budget=4, slope=2, shift=0.5, lower=0.1, upper=0.4)
    assert 0.1 < early < late < 0.4


def test_two_sided_stop_prioritizes_upper_and_forces_final() -> None:
    budgets = np.asarray([1, 2, 4])
    upper = conformal_thinking_stop(
        np.asarray([0.95, 0.01, 0.01]),
        budgets,
        upper_threshold=0.9,
        lower_slope=0,
        lower_shift=0.5,
        lower_bound=0.1,
        upper_bound=0.2,
        maximum_budget=4,
    )
    assert (upper.stop_index, upper.reason) == (0, "upper")
    final = conformal_thinking_stop(
        np.asarray([0.5, 0.5, 0.5]),
        budgets,
        upper_threshold=0.9,
        lower_slope=0,
        lower_shift=0.5,
        lower_bound=0.1,
        upper_bound=0.2,
        maximum_budget=4,
    )
    assert (final.stop_index, final.reason) == (2, "forced_final")


def test_calibration_selects_feasible_candidates() -> None:
    records = _records()
    scores = {
        "a": np.asarray([0.8, 0.95, 0.99]),
        "b": np.asarray([0.95, 0.95, 0.99]),
    }
    upper = calibrate_upper_threshold(
        records,
        scores,
        candidates=[0.7, 0.9],
        epsilon=1.0,
        delta=0.05,
    )
    assert upper["selected"]["threshold"] == pytest.approx(0.7)
    lower = calibrate_lower_slope(
        records,
        {"a": np.asarray([0.01, 0.2, 0.9]), "b": scores["b"]},
        upper_threshold=0.9,
        candidates=[0.0, 1.0],
        shift=0.5,
        lower_bound=0.0,
        upper_bound=0.1,
        epsilon=1.0,
        delta=0.05,
        maximum_budget=4,
    )
    assert lower["selected"]["slope"] in {0.0, 1.0}


def test_infeasible_risk_budget_uses_deterministic_fallbacks() -> None:
    records = _records()
    scores = {"a": np.asarray([0.9, 0.9, 0.9]), "b": np.asarray([0.9, 0.9, 0.9])}
    upper = calibrate_upper_threshold(
        records,
        scores,
        candidates=[0.1],
        epsilon=0.0,
        delta=0.05,
    )
    assert upper["selected"]["fallback"] is True
    lower = calibrate_lower_slope(
        records,
        scores,
        upper_threshold=1.01,
        candidates=[0.0],
        shift=0.5,
        lower_bound=0.9,
        upper_bound=0.9,
        epsilon=0.0,
        delta=0.05,
        maximum_budget=4,
    )
    assert lower["selected"]["enabled"] is False

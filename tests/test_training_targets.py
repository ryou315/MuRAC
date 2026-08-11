import numpy as np
import pytest

from murac.labels.training_targets import (
    build_empirical_clairvoyant_targets,
    build_empirical_open_loop_targets,
    build_realized_suffix_oracle_targets,
    cost_denominator,
    state_conditional_feedback_value,
)


def _checkpoint(budget: int, correct: bool) -> dict[str, object]:
    return {
        "token_budget": budget,
        "stop_correct": correct,
        "finalization_tokens": 4,
    }


def test_realized_suffix_oracle_uses_future_value_to_go() -> None:
    targets = build_realized_suffix_oracle_targets(
        [_checkpoint(128, False), _checkpoint(256, False), _checkpoint(512, True)],
        lambda_cost=0.0,
        lambda_damage=0.0,
        allow_long=False,
    )
    assert targets["policy"].tolist() == [1, 1, 0]
    assert targets["action_mask"].tolist() == [
        [True, True],
        [True, True],
        [True, False],
    ]
    assert targets["action_utilities"][0].tolist() == [0.0, 1.0]


def test_damage_target_marks_correct_to_wrong_only() -> None:
    targets = build_realized_suffix_oracle_targets(
        [_checkpoint(128, True), _checkpoint(256, False)],
        lambda_cost=0.0,
        lambda_damage=1.0,
    )
    assert targets["damage_short"].tolist() == [1.0, 0.0]
    assert targets["short_mask"].tolist() == [True, False]


def _future(index: int, budget: int, correct: bool) -> dict[str, object]:
    return {
        "checkpoint_index": index,
        "token_budget": budget,
        "correct": correct,
        "finalization_tokens": 4,
    }


def test_empirical_clairvoyant_targets_average_full_horizon_suffix_oracles() -> None:
    checkpoints = [
        _checkpoint(128, False),
        _checkpoint(256, False),
        _checkpoint(512, True),
    ]
    reliability = [
        {
            "checkpoint_index": 0,
            "rollouts": [
                {"future_checkpoints": [_future(1, 256, False), _future(2, 512, True)]},
                {"future_checkpoints": [_future(1, 256, True), _future(2, 512, True)]},
            ],
        },
        {
            "checkpoint_index": 1,
            "rollouts": [
                {"future_checkpoints": [_future(2, 512, True)]},
                {"future_checkpoints": [_future(2, 512, False)]},
            ],
        },
    ]
    targets = build_empirical_open_loop_targets(
        checkpoints,
        reliability,
        lambda_cost=0.0,
        lambda_damage=0.0,
    )
    assert targets["p_short"].tolist() == [0.5, 0.5, 0.0]
    assert targets["action_utilities"][0].tolist() == [0.0, 1.0]
    assert targets["action_utilities"][1].tolist() == [0.0, 0.5]
    assert targets["policy"].tolist() == [1, 1, 0]


def test_empirical_targets_require_complete_prefix_coverage() -> None:
    with pytest.raises(ValueError, match="every actionable checkpoint"):
        build_empirical_open_loop_targets(
            [_checkpoint(128, False), _checkpoint(256, True)],
            [],
            lambda_cost=0.0,
            lambda_damage=0.0,
        )


def test_open_loop_backup_does_not_average_clairvoyant_maxima() -> None:
    checkpoints = [
        _checkpoint(128, False),
        _checkpoint(256, False),
        _checkpoint(512, False),
    ]
    alternating = [
        {
            "checkpoint_index": 0,
            "rollouts": [
                {"future_checkpoints": [_future(1, 256, True), _future(2, 512, False)]},
                {"future_checkpoints": [_future(1, 256, False), _future(2, 512, True)]},
            ],
        },
        {
            "checkpoint_index": 1,
            "rollouts": [
                {"future_checkpoints": [_future(2, 512, False)]},
                {"future_checkpoints": [_future(2, 512, True)]},
            ],
        },
    ]
    open_loop = build_empirical_open_loop_targets(
        checkpoints, alternating, lambda_cost=0.0, lambda_damage=0.0
    )
    upper = build_empirical_clairvoyant_targets(
        checkpoints, alternating, lambda_cost=0.0, lambda_damage=0.0
    )
    assert open_loop["action_utilities"][0, 1] == pytest.approx(0.5)
    assert upper["action_utilities"][0, 1] == pytest.approx(1.0)


def test_fixed_cost_scale_does_not_depend_on_future_trajectory_length() -> None:
    short_trajectory = [_checkpoint(128, False), _checkpoint(256, True)]
    long_trajectory = [
        _checkpoint(128, False),
        _checkpoint(256, True),
        _checkpoint(512, False),
    ]
    assert cost_denominator(
        short_trajectory,
        cost_mode="fixed_budget_normalized",
        fixed_budget_tokens=1024,
    ) == pytest.approx(1024.0)
    assert cost_denominator(
        long_trajectory,
        cost_mode="fixed_budget_normalized",
        fixed_budget_tokens=1024,
    ) == pytest.approx(1024.0)


def test_trajectory_relative_cost_requires_explicit_legacy_mode() -> None:
    checkpoints = [_checkpoint(128, False), _checkpoint(256, True)]
    assert cost_denominator(
        checkpoints,
        cost_mode="trajectory_relative_legacy",
        fixed_budget_tokens=1024,
    ) == pytest.approx(256.0)
    with pytest.raises(ValueError, match="cost_mode"):
        cost_denominator(
            checkpoints,
            cost_mode="trajectory_relative",
            fixed_budget_tokens=1024,
        )


def test_state_conditional_feedback_differs_from_open_loop_pooling() -> None:
    next_state_values = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    pooled_open_loop = float(np.max(next_state_values.mean(axis=0)))
    feedback = state_conditional_feedback_value(next_state_values)
    assert pooled_open_loop == pytest.approx(0.5)
    assert feedback == pytest.approx(1.0)

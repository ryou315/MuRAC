from murac.labels.oracle import bellman_oracle
from murac.schemas import ControllerAction


def test_last_checkpoint_must_stop() -> None:
    result = bellman_oracle(
        [False, True],
        [128, 256],
        lambda_cost=0.0,
        lambda_damage=0.0,
        token_cost_denominator=1024.0,
    )
    assert result.steps[-1].action == ControllerAction.STOP


def test_bellman_value_uses_future_value_to_go() -> None:
    result = bellman_oracle(
        [False, False, True],
        [128, 256, 512],
        lambda_cost=0.0,
        lambda_damage=0.0,
        token_cost_denominator=1024.0,
    )
    assert result.steps[1].action == ControllerAction.CONTINUE_SHORT
    assert result.steps[0].action == ControllerAction.CONTINUE_SHORT
    assert result.value == 1.0


def test_damage_penalty_can_prefer_stop() -> None:
    result = bellman_oracle(
        [True, False, False],
        [128, 256, 512],
        lambda_cost=0.0,
        lambda_damage=1.0,
        token_cost_denominator=1024.0,
    )
    assert result.steps[0].action == ControllerAction.STOP


def test_ties_prefer_lower_compute_action() -> None:
    result = bellman_oracle(
        [True, True, True],
        [128, 256, 512],
        lambda_cost=0.0,
        lambda_damage=0.0,
        token_cost_denominator=1024.0,
    )
    assert all(step.action == ControllerAction.STOP for step in result.steps)


def test_binary_oracle_masks_long_action() -> None:
    result = bellman_oracle(
        [False, False, True],
        [128, 256, 512],
        lambda_cost=0.0,
        lambda_damage=0.0,
        token_cost_denominator=1024.0,
        allow_long=False,
    )
    assert all(step.action != ControllerAction.CONTINUE_LONG for step in result.steps)


def test_token_cost_uses_declared_denominator() -> None:
    result = bellman_oracle(
        [False, True],
        [128, 256],
        lambda_cost=1.0,
        lambda_damage=0.0,
        token_cost_denominator=1024.0,
    )
    assert result.steps[0].action_values[ControllerAction.CONTINUE_SHORT] == 0.875

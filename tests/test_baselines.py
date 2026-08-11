from murac.evaluation.baselines import _best_input_budget_label, _policy_objective


def _trajectory() -> dict[str, object]:
    return {
        "item_id": "item",
        "seed": 0,
        "checkpoints": [
            {"token_budget": 128, "finalization_tokens": 4, "stop_correct": False},
            {"token_budget": 256, "finalization_tokens": 4, "stop_correct": True},
            {"token_budget": 512, "finalization_tokens": 4, "stop_correct": False},
        ],
    }


def test_input_budget_label_uses_lowest_cost_tie() -> None:
    assert _best_input_budget_label(_trajectory(), lambda_cost=0.0, lambda_damage=0.0) == 1


def test_policy_objective_penalizes_negative_flip() -> None:
    trajectory = _trajectory()
    without = _policy_objective(
        trajectory,
        2,
        lambda_cost=0.0,
        lambda_damage=0.0,
    )
    with_penalty = _policy_objective(
        trajectory,
        2,
        lambda_cost=0.0,
        lambda_damage=1.0,
    )
    assert with_penalty == without - 1.0

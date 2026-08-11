from murac.evaluation.confirmation_rescore import (
    immutable_generation_hash,
    rescore_confirmation_trajectory,
)


def test_confirmation_rescore_repairs_gold_without_changing_generation() -> None:
    row = {
        "task": "math",
        "item_id": "math-confirmation-example",
        "seed": 0,
        "gold_answer": "Work through the problem. Therefore $\\boxed{27}$.",
        "trajectory_token_ids": [1, 2, 3],
        "trajectory_text": "reasoning",
        "checkpoints": [
            {
                "token_budget": 128,
                "prefix_hash": "a",
                "stop_text": "\\boxed{1}",
                "stop_answer": "1",
                "stop_correct": False,
                "scoring_error": None,
                "short_correct": False,
                "long_correct": None,
                "damage_short": False,
                "damage_long": None,
                "repair_short": False,
                "repair_long": None,
            },
            {
                "token_budget": 1024,
                "prefix_hash": "b",
                "stop_text": "\\boxed{27}",
                "stop_answer": "27",
                "stop_correct": False,
                "scoring_error": None,
                "short_correct": None,
                "long_correct": None,
                "damage_short": None,
                "damage_long": None,
                "repair_short": None,
                "repair_long": None,
            },
        ],
    }
    before = immutable_generation_hash(row)
    corrected, audit = rescore_confirmation_trajectory(row)
    assert immutable_generation_hash(corrected) == before
    assert corrected["gold_answer"] == "27"
    assert corrected["checkpoints"][0]["repair_short"] is True
    assert corrected["checkpoints"][1]["stop_correct"] is True
    assert audit["old_correct_checkpoint_count"] == 0
    assert audit["new_correct_checkpoint_count"] == 1

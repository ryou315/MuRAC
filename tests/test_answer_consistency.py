import pytest

from murac.evaluation.answer_consistency import (
    answer_consistency_outcome,
    choose_consistent_answer_stop,
)


@pytest.mark.parametrize(
    ("answers", "threshold", "expected"),
    [
        (["1", "1", "1", "2"], 3, 2),
        (["1", "2", "2", "2"], 3, 3),
        (["1", None, "1", "1"], 3, 3),
        ([" 1 ", "1", "1"], 3, 2),
    ],
)
def test_consistency_stop_uses_consecutive_predicted_answers(
    answers: list[str | None], threshold: int, expected: int
) -> None:
    assert choose_consistent_answer_stop(answers, threshold=threshold) == expected


def test_consistency_stop_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        choose_consistent_answer_stop([], threshold=3)


def test_answer_consistency_charges_every_answer_probe() -> None:
    trajectory = {
        "item_id": "item-1",
        "seed": 0,
        "checkpoints": [
            {
                "token_budget": 4,
                "finalization_tokens": 2,
                "stop_correct": False,
            },
            {
                "token_budget": 8,
                "finalization_tokens": 3,
                "stop_correct": True,
            },
            {
                "token_budget": 12,
                "finalization_tokens": 5,
                "stop_correct": True,
            },
        ],
    }
    outcome = answer_consistency_outcome(
        trajectory,
        stop_index=1,
        method="answer-consistency-near-native",
    )
    assert outcome["reasoning_tokens"] == 8
    assert outcome["finalization_tokens"] == 5
    assert outcome["total_tokens"] == 13
    assert outcome["answer_probe_count"] == 2

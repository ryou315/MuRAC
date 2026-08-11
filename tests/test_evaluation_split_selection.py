import pytest

from murac.evaluation.split_selection import select_evaluation_records


def test_final_test_selection_returns_every_frozen_record() -> None:
    rows = [
        {"item_id": "a", "derived_split": "final_test"},
        {"item_id": "b", "derived_split": "final_test"},
    ]
    assert select_evaluation_records(
        rows,
        evaluation_split="final_test",
        validation_ratio=0.2,
    ) == rows


def test_final_test_selection_rejects_development_records() -> None:
    with pytest.raises(ValueError, match="non-final"):
        select_evaluation_records(
            [{"item_id": "a", "derived_split": "train"}],
            evaluation_split="final_test",
            validation_ratio=0.2,
        )


def test_final_test_selection_unwraps_joined_probe_records() -> None:
    rows = [
        {
            "item_id": "a",
            "trajectory": {"item_id": "a", "derived_split": "final_test"},
        }
    ]
    assert select_evaluation_records(
        rows,
        evaluation_split="final_test",
        validation_ratio=0.2,
    ) == rows

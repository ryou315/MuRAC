import json
from pathlib import Path

import pytest

from murac.data.registry import DatasetItem
from murac.generation.m1_collect import (
    _checkpoint_budgets,
    _locked_confirmation_items,
    _summarize,
)
from murac.hashing import sha256_file, sha256_text
from murac.schemas import SplitName


def test_checkpoint_budgets_adds_natural_end() -> None:
    assert _checkpoint_budgets(90, (64, 128, 256)) == (64, 90)
    assert _checkpoint_budgets(128, (64, 128, 256)) == (64, 128)


def test_m1_summary_counts_flips() -> None:
    rows = [
        {
            "checkpoints": [
                {
                    "stop_answer": "1",
                    "stop_correct": True,
                    "short_correct": False,
                    "damage_short": True,
                    "repair_short": False,
                },
                {
                    "stop_answer": "2",
                    "stop_correct": False,
                    "short_correct": None,
                    "damage_short": None,
                    "repair_short": None,
                },
            ]
        }
    ]
    result = _summarize(rows, config_hash="abc")
    assert result["negative_flip_count_short"] == 1
    assert result["positive_flip_count_short"] == 0
    assert result["answer_extraction_rate"] == 1.0


def test_locked_confirmation_verifies_file_and_question_hash(tmp_path: Path) -> None:
    item = DatasetItem(
        item_id="math-confirmation-1",
        dataset="example",
        dataset_revision="revision",
        question="Question",
        gold_answer="Answer",
        derived_split=SplitName.FINAL_TEST,
        metadata={},
    )
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "status": "locked",
                "items": [
                    {
                        "item_id": item.item_id,
                        "question_sha256": sha256_text(item.question),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    selected = _locked_confirmation_items(
        [item],
        lock_path=lock_path,
        expected_sha256=sha256_file(lock_path),
        expected_count=1,
    )
    assert selected == [item]

    with pytest.raises(RuntimeError, match="hash does not match"):
        _locked_confirmation_items(
            [item],
            lock_path=lock_path,
            expected_sha256="wrong",
            expected_count=1,
        )

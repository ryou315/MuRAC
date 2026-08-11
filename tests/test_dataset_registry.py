import pytest

from murac.data.registry import (
    adapt_aime,
    adapt_gpqa,
    adapt_gsm8k,
    adapt_math,
    adapt_math500,
    adapt_math_test_confirmation,
    load_final_evaluation_items,
    load_training_items,
    parse_gsm8k_gold,
)
from murac.schemas import SplitName


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("work\n#### 42", "42"), ("#### 1,250", "1250"), ("#### -3.5", "-3.5")],
)
def test_parse_gsm8k_gold(raw: str, expected: str) -> None:
    assert parse_gsm8k_gold(raw) == expected


def test_parse_gsm8k_gold_requires_marker() -> None:
    with pytest.raises(ValueError, match="####"):
        parse_gsm8k_gold("42")


def test_adapt_gsm8k_is_stable() -> None:
    row = {"question": "What is 20 + 22?", "answer": "Reasoning\n#### 42"}
    first = adapt_gsm8k(row)
    second = adapt_gsm8k(row)
    assert first == second
    assert first.item_id.startswith("gsm8k-")
    assert first.gold_answer == "42"
    assert first.derived_split in set(SplitName)


def test_adapt_math500_is_frozen_final_test() -> None:
    row = {
        "problem": "Compute $6\\cdot 7$.",
        "answer": "42",
        "solution": "$\\boxed{42}$",
        "subject": "Prealgebra",
        "level": 1,
        "unique_id": "test/prealgebra/example.json",
    }
    item = adapt_math500(row)
    assert item.item_id.startswith("math500-")
    assert item.gold_answer == "42"
    assert item.derived_split == SplitName.FINAL_TEST
    assert item.metadata["source_unique_id"] == row["unique_id"]


def test_adapt_math_confirmation_is_frozen_final_test() -> None:
    row = {
        "problem": "Compute $6\\cdot 7$.",
        "solution": "$\\boxed{42}$",
        "type": "Prealgebra",
        "level": "Level 1",
    }
    item = adapt_math_test_confirmation(row)
    assert item.item_id.startswith("math-confirmation-")
    assert item.gold_answer == "42"
    assert item.derived_split == SplitName.FINAL_TEST


def test_adapt_math_confirmation_requires_boxed_gold() -> None:
    row = {
        "problem": "Compute $6\\cdot 7$.",
        "solution": "The answer is 42.",
        "type": "Prealgebra",
        "level": "Level 1",
    }
    with pytest.raises(ValueError, match="boxed answer"):
        adapt_math_test_confirmation(row)


def test_adapt_aime_preserves_year_and_stable_id() -> None:
    row = {
        "id": 91,
        "problem": "What is $40+2$?",
        "solution": "$\\boxed{42}$",
        "answer": "42",
        "url": "https://example.invalid/aime",
        "year": 2025,
    }
    item = adapt_aime(row)
    assert item.item_id == "aime-2025-091"
    assert item.gold_answer == "42"
    assert item.derived_split == SplitName.FINAL_TEST
    assert item.metadata["year"] == 2025


def test_adapt_gpqa_has_deterministic_blinded_option_order() -> None:
    row = {
        "Question": "Which option is correct?",
        "Correct Answer": "Correct fact",
        "Incorrect Answer 1": "Distractor one",
        "Incorrect Answer 2": "Distractor two",
        "Incorrect Answer 3": "Distractor three",
        "High-level domain": "Physics",
        "Subdomain": "Mechanics",
    }
    first = adapt_gpqa(row)
    second = adapt_gpqa(row)
    assert first == second
    assert first.derived_split == SplitName.FINAL_TEST
    assert first.gold_answer in {"A", "B", "C", "D"}
    lines = first.question.splitlines()
    gold_line = next(line for line in lines if line.startswith(f"({first.gold_answer})"))
    assert gold_line.endswith(row["Correct Answer"])
    assert first.metadata["high_level_domain"] == "Physics"


def test_adapt_gpqa_preserves_duplicate_distractors() -> None:
    row = {
        "Question": "Question",
        "Correct Answer": "Correct",
        "Incorrect Answer 1": "Repeated distractor",
        "Incorrect Answer 2": "Other distractor",
        "Incorrect Answer 3": "Repeated distractor",
    }
    item = adapt_gpqa(row)
    assert item.question.count("Repeated distractor") == 2
    assert item.metadata["duplicate_distractor_count"] == 1
    gold_line = next(
        line for line in item.question.splitlines() if line.startswith(f"({item.gold_answer})")
    )
    assert gold_line.endswith("Correct")


def test_adapt_gpqa_rejects_correct_answer_duplicated_as_distractor() -> None:
    row = {
        "Question": "Question",
        "Correct Answer": "Same",
        "Incorrect Answer 1": "Same",
        "Incorrect Answer 2": "Other two",
        "Incorrect Answer 3": "Other three",
    }
    with pytest.raises(ValueError, match="correct answer must be distinct"):
        adapt_gpqa(row)


def test_training_loader_rejects_final_test_dataset() -> None:
    with pytest.raises(ValueError, match="frozen for final evaluation"):
        load_training_items("math500", derived_split=SplitName.TRAIN, limit=1)


def test_math_training_loader_skips_only_nonextractable_gold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = {
        "problem": "Compute $6\\cdot 7$.",
        "solution": "$\\boxed{42}$",
        "type": "Prealgebra",
        "level": "Level 1",
    }
    invalid = {**valid, "problem": "Invalid gold", "solution": "The answer is 42."}
    monkeypatch.setattr("murac.data.registry._load_source_rows", lambda spec: [invalid, valid])
    expected = adapt_math(valid)
    items = load_training_items(
        "math", derived_split=expected.derived_split, limit=None
    )
    assert items == [expected]


def test_final_loader_filters_before_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "id": index,
            "problem": f"Problem {index}",
            "solution": "solution",
            "answer": str(index),
            "url": f"https://example.invalid/{index}",
            "year": year,
        }
        for index, year in enumerate((2023, 2024, 2025, 2025))
    ]
    monkeypatch.setattr("murac.data.registry._load_source_rows", lambda spec: rows)
    items = load_final_evaluation_items(
        "aime_2022_2025",
        metadata_filters={"year": (2024, 2025)},
        limit=2,
    )
    assert len(items) == 2
    assert all(item.metadata["year"] in {2024, 2025} for item in items)

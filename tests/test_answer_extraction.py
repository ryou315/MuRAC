import pytest

from murac.evaluation.answer_extractors import (
    extract_aime_answer,
    extract_gpqa_answer,
    extract_math_answer,
)
from murac.evaluation.math_equivalence import math_equivalent


@pytest.mark.parametrize("value", range(100))
def test_aime_extraction_covers_at_least_100_cases(value: int) -> None:
    assert extract_aime_answer(f"Reasoning... Final answer: {value}") == f"{value:03d}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"Thus, \boxed{42}.", "42"),
        (r"First \boxed{1}; corrected: \boxed{\frac{3}{4}}", r"\frac{3}{4}"),
        ("Answer is 7.", "7"),
        ("", None),
    ],
)
def test_math_answer_extraction(text: str, expected: str | None) -> None:
    assert extract_math_answer(text) == expected


@pytest.mark.parametrize("choice", list("ABCD"))
def test_gpqa_explicit_choice(choice: str) -> None:
    assert extract_gpqa_answer(f"Final answer: option {choice}") == choice


def test_gpqa_does_not_take_intermediate_choice() -> None:
    text = "Option A seems plausible, but after checking, final answer: C"
    assert extract_gpqa_answer(text) == "C"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (r"\frac{1}{2}", "0.5"),
        ("50%", "1/2"),
        ("2+2", "4"),
        (r"\sqrt{9}", "3"),
    ],
)
def test_symbolic_equivalence(left: str, right: str) -> None:
    assert math_equivalent(left, right)


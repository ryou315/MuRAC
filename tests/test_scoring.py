import pytest

from murac.evaluation.scoring import score_answer, score_gpqa, score_math


def test_score_math_returns_structured_success() -> None:
    result = score_math(r"The final answer is \boxed{\frac{1}{2}}.", "0.5")
    assert result.correct
    assert result.extracted_answer == r"\frac{1}{2}"


def test_score_math_does_not_use_substring_match() -> None:
    result = score_math(r"The final answer is \boxed{142}.", "42")
    assert not result.correct


def test_strict_score_rejects_unboxed_fallback() -> None:
    result = score_math("The final answer is 42.", "42", require_boxed=True)
    assert result.extracted_answer is None
    assert result.error == "no_answer_extracted"


def test_score_gpqa_requires_explicit_final_choice() -> None:
    result = score_gpqa("I considered option B.\nFinal answer: D", "D")
    assert result.correct
    assert result.extracted_answer == "D"


def test_score_gpqa_accepts_exact_constrained_choice() -> None:
    result = score_gpqa("C", "C")
    assert result.correct
    assert result.extracted_answer == "C"


def test_score_gpqa_rejects_invalid_gold() -> None:
    with pytest.raises(ValueError, match="gold answer"):
        score_gpqa("Answer: A", "E")


def test_scoring_dispatch_rejects_boxed_gpqa() -> None:
    with pytest.raises(ValueError, match="boxed-answer"):
        score_answer("Answer: A", "A", task="gpqa", require_boxed=True)

"""Task-specific deterministic scoring contracts."""

from __future__ import annotations

from dataclasses import dataclass

from murac.evaluation.answer_extractors import (
    extract_boxed_math_answer,
    extract_gpqa_answer,
    extract_math_answer,
)
from murac.evaluation.math_equivalence import math_equivalent


@dataclass(frozen=True)
class ScoreResult:
    extracted_answer: str | None
    correct: bool
    error: str | None = None


def score_math(text: str, gold_answer: str, *, require_boxed: bool = False) -> ScoreResult:
    prediction = (
        extract_boxed_math_answer(text) if require_boxed else extract_math_answer(text)
    )
    if prediction is None:
        return ScoreResult(extracted_answer=None, correct=False, error="no_answer_extracted")
    return ScoreResult(
        extracted_answer=prediction,
        correct=math_equivalent(prediction, gold_answer),
    )


def score_gpqa(text: str, gold_answer: str) -> ScoreResult:
    if gold_answer not in {"A", "B", "C", "D"}:
        raise ValueError("GPQA gold answer must be one of A, B, C or D")
    prediction = extract_gpqa_answer(text)
    if prediction is None:
        return ScoreResult(extracted_answer=None, correct=False, error="no_answer_extracted")
    return ScoreResult(extracted_answer=prediction, correct=prediction == gold_answer)


def score_answer(
    text: str,
    gold_answer: str,
    *,
    task: str,
    require_boxed: bool = False,
) -> ScoreResult:
    if task == "math":
        return score_math(text, gold_answer, require_boxed=require_boxed)
    if task == "gpqa":
        if require_boxed:
            raise ValueError("boxed-answer scoring is not valid for GPQA")
        return score_gpqa(text, gold_answer)
    raise ValueError(f"unknown scoring task: {task!r}")

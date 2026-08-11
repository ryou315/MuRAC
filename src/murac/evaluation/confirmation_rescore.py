"""Deterministic recovery of confirmation labels from MATH solution strings."""

from __future__ import annotations

import copy
from typing import Any

from murac.evaluation.answer_extractors import extract_boxed_math_answer
from murac.evaluation.scoring import score_answer
from murac.hashing import sha256_json, sha256_text

_MUTABLE_CHECKPOINT_FIELDS = {
    "stop_answer",
    "stop_correct",
    "scoring_error",
    "short_correct",
    "long_correct",
    "damage_short",
    "damage_long",
    "repair_short",
    "repair_long",
}


def confirmation_gold_from_solution(solution: str) -> str:
    """Return the final balanced boxed MATH answer or reject the source row."""

    answer = extract_boxed_math_answer(solution)
    if answer is None:
        raise ValueError("confirmation gold solution lacks a balanced boxed answer")
    return answer


def immutable_generation_hash(row: dict[str, Any]) -> str:
    """Hash every trajectory field except deterministic scoring annotations."""

    value = copy.deepcopy(row)
    value.pop("gold_answer", None)
    for checkpoint in value.get("checkpoints", []):
        for field in _MUTABLE_CHECKPOINT_FIELDS:
            checkpoint.pop(field, None)
    return sha256_json(value)


def _annotate_transitions(checkpoints: list[dict[str, Any]]) -> None:
    for index, row in enumerate(checkpoints):
        short = checkpoints[index + 1]["stop_correct"] if index + 1 < len(checkpoints) else None
        long = checkpoints[index + 2]["stop_correct"] if index + 2 < len(checkpoints) else None
        row["short_correct"] = short
        row["long_correct"] = long
        row["damage_short"] = bool(row["stop_correct"] and not short) if short is not None else None
        row["damage_long"] = bool(row["stop_correct"] and not long) if long is not None else None
        row["repair_short"] = bool(not row["stop_correct"] and short) if short is not None else None
        row["repair_long"] = bool(not row["stop_correct"] and long) if long is not None else None


def rescore_confirmation_trajectory(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Correct a raw-solution gold label without changing generated content."""

    if row.get("task") != "math":
        raise ValueError("confirmation rescoring is defined only for MATH")
    before_hash = immutable_generation_hash(row)
    corrected = copy.deepcopy(row)
    original_solution = str(corrected["gold_answer"])
    corrected_gold = confirmation_gold_from_solution(original_solution)
    old_correct_count = sum(bool(value.get("stop_correct")) for value in corrected["checkpoints"])
    corrected["gold_answer"] = corrected_gold
    for checkpoint in corrected["checkpoints"]:
        score = score_answer(
            str(checkpoint["stop_text"]),
            corrected_gold,
            task="math",
            require_boxed=True,
        )
        checkpoint["stop_answer"] = score.extracted_answer
        checkpoint["stop_correct"] = score.correct
        checkpoint["scoring_error"] = score.error
    _annotate_transitions(corrected["checkpoints"])
    after_hash = immutable_generation_hash(corrected)
    if after_hash != before_hash:
        raise RuntimeError("confirmation rescoring changed generated trajectory content")
    return corrected, {
        "item_id": str(corrected["item_id"]),
        "seed": int(corrected["seed"]),
        "source_solution_sha256": sha256_text(original_solution),
        "corrected_gold_sha256": sha256_text(corrected_gold),
        "old_correct_checkpoint_count": old_correct_count,
        "new_correct_checkpoint_count": sum(
            bool(value["stop_correct"]) for value in corrected["checkpoints"]
        ),
        "immutable_generation_hash": before_hash,
    }

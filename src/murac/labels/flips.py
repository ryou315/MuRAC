"""Positive and negative correctness-transition labels."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FlipLabels:
    damage: bool
    repair: bool


def flip_labels(now_correct: bool, future_correct: bool) -> FlipLabels:
    return FlipLabels(
        damage=bool(now_correct and not future_correct),
        repair=bool(not now_correct and future_correct),
    )


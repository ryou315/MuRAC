"""Checkpoint validation and token-prefix slicing."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any


def validate_checkpoints(checkpoints: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(value) for value in checkpoints)
    if not values:
        raise ValueError("at least one checkpoint is required")
    if any(value <= 0 for value in values):
        raise ValueError("checkpoints must be positive")
    if any(left >= right for left, right in pairwise(values)):
        raise ValueError("checkpoints must be strictly increasing")
    return values


def checkpoint_prefixes(
    token_ids: Sequence[int], checkpoints: Sequence[int]
) -> dict[int, tuple[int, ...]]:
    validated = validate_checkpoints(checkpoints)
    return {budget: tuple(token_ids[: min(budget, len(token_ids))]) for budget in validated}


def available_action_offsets(index: int, checkpoint_count: int) -> tuple[int, ...]:
    if not 0 <= index < checkpoint_count:
        raise IndexError("checkpoint index out of range")
    offsets = [0]
    if index + 1 < checkpoint_count:
        offsets.append(1)
    if index + 2 < checkpoint_count:
        offsets.append(2)
    return tuple(offsets)


def semantic_boundary_type(text: str) -> str | None:
    """Classify a reasoning-step boundary visible at the end of a prefix."""

    if re.search(r"\n\s*\n\s*$", text):
        return "paragraph"
    if re.search(r"\n\s*$", text):
        return "line"
    stripped = text.rstrip()
    if stripped and stripped[-1] in ".!?;:":
        return "sentence"
    return None


def semantic_checkpoint_specs(
    token_ids: Sequence[int],
    requested: Sequence[int],
    *,
    decode: Callable[[Sequence[int]], str],
    maximum_delay: int,
) -> tuple[dict[str, Any], ...]:
    """Select the first semantic boundary after each minimum token budget.

    If no boundary appears within ``maximum_delay`` tokens, the schedule falls
    back to the delayed hard boundary. The natural end is always included.
    """

    targets = validate_checkpoints(requested)
    if maximum_delay < 0:
        raise ValueError("maximum_delay must be non-negative")
    token_count = len(token_ids)
    if token_count == 0:
        return ()
    specs: list[dict[str, Any]] = []
    previous = 0
    for target in targets:
        if target >= token_count:
            break
        start = max(target, previous + 1)
        stop = min(token_count, target + maximum_delay)
        selected = None
        boundary = None
        for budget in range(start, stop + 1):
            candidate = semantic_boundary_type(decode(token_ids[:budget]))
            if candidate is not None:
                selected = budget
                boundary = candidate
                break
        if selected is None:
            selected = stop
            boundary = "natural_or_budget_end" if selected == token_count else "hard_fallback"
        if selected <= previous:
            continue
        specs.append(
            {
                "token_budget": selected,
                "requested_budget": target,
                "boundary_type": boundary,
                "boundary_fallback": boundary == "hard_fallback",
            }
        )
        previous = selected
    if not specs or int(specs[-1]["token_budget"]) != token_count:
        specs.append(
            {
                "token_budget": token_count,
                "requested_budget": token_count,
                "boundary_type": "natural_or_budget_end",
                "boundary_fallback": False,
            }
        )
    return tuple(specs)


def sentence_checkpoint_specs(
    token_ids: Sequence[int],
    *,
    decode: Callable[[Sequence[int]], str],
    minimum_tokens_between_boundaries: int = 1,
    stop_marker: str = "</think>",
) -> tuple[dict[str, Any], ...]:
    """Select causal sentence-like endpoints from one frozen reasoning trace.

    Visible ``.``, ``!`` and ``?`` endings provide a dependency-free
    approximation to a sentence tokenizer. Consecutive token prefixes exposing
    the same punctuation endpoint count only once.
    """

    if minimum_tokens_between_boundaries <= 0:
        raise ValueError("minimum_tokens_between_boundaries must be positive")
    values = tuple(int(value) for value in token_ids)
    if not values:
        return ()
    specs: list[dict[str, Any]] = []
    previous_visible = False
    reasoning_end = len(values)
    for budget in range(1, len(values) + 1):
        text = decode(values[:budget])
        if stop_marker and stop_marker in text:
            reasoning_text = text.split(stop_marker, 1)[0].rstrip()
            matching = [
                candidate
                for candidate in range(1, budget)
                if decode(values[:candidate]).rstrip() == reasoning_text
            ]
            # Choose the earliest equivalent prefix so whitespace immediately
            # before the stop marker is not counted as a reasoning checkpoint.
            reasoning_end = matching[0] if matching else max(1, budget - 1)
            break
        visible = bool(text.rstrip()) and text.rstrip()[-1] in ".!?"
        enough_space = not specs or budget - int(specs[-1]["token_budget"]) >= int(
            minimum_tokens_between_boundaries
        )
        if visible and not previous_visible and enough_space:
            specs.append(
                {
                    "token_budget": budget,
                    "requested_budget": budget,
                    "boundary_type": "sentence-like",
                    "boundary_fallback": False,
                }
            )
        previous_visible = visible
    if specs and int(specs[-1]["token_budget"]) > reasoning_end:
        specs.pop()
    if not specs or int(specs[-1]["token_budget"]) != reasoning_end:
        specs.append(
            {
                "token_budget": reasoning_end,
                "requested_budget": reasoning_end,
                "boundary_type": "natural_or_budget_end",
                "boundary_fallback": False,
            }
        )
    return tuple(specs)

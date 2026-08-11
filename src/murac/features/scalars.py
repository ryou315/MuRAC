"""Model-independent scalar features and layer-selection rules."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

TRANSITION_WORDS = frozenset(
    {
        "therefore",
        "thus",
        "hence",
        "however",
        "because",
        "so",
        "finally",
        "alternatively",
        "then",
    }
)


def relative_layer_indices(layer_count: int) -> tuple[int, int, int, int]:
    if layer_count < 4:
        raise ValueError("layer_count must be at least four")
    return tuple(
        min(layer_count - 1, max(0, math.ceil(layer_count * fraction) - 1))
        for fraction in (0.25, 0.5, 0.75, 1.0)
    )  # type: ignore[return-value]


def repeated_ngram_ratio(token_ids: Sequence[int], n: int) -> float:
    if n <= 0:
        raise ValueError("n must be positive")
    total = len(token_ids) - n + 1
    if total <= 0:
        return 0.0
    ngrams = [tuple(token_ids[index : index + n]) for index in range(total)]
    return (total - len(set(ngrams))) / total


def text_structure_features(text: str, token_count: int) -> dict[str, float]:
    denominator = max(1, token_count)
    words = re.findall(r"[A-Za-z]+", text.lower())
    transition_count = sum(word in TRANSITION_WORDS for word in words)
    return {
        "newline_frequency": text.count("\n") / denominator,
        "transition_word_frequency": transition_count / denominator,
    }

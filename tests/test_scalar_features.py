import pytest

from murac.features.scalars import (
    relative_layer_indices,
    repeated_ngram_ratio,
    text_structure_features,
)


def test_relative_layer_indices_match_protocol_example() -> None:
    assert relative_layer_indices(32) == (7, 15, 23, 31)
    assert relative_layer_indices(36) == (8, 17, 26, 35)


def test_repeated_ngram_ratio() -> None:
    assert repeated_ngram_ratio([1, 2, 3, 1, 2, 3], 3) == pytest.approx(0.25)
    assert repeated_ngram_ratio([1, 2], 3) == 0.0


def test_text_structure_features_are_token_normalized() -> None:
    result = text_structure_features("Therefore\nthen", token_count=4)
    assert result["newline_frequency"] == 0.25
    assert result["transition_word_frequency"] == 0.5

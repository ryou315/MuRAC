import pytest

from murac.generation.checkpoints import (
    available_action_offsets,
    checkpoint_prefixes,
    semantic_checkpoint_specs,
    sentence_checkpoint_specs,
    validate_checkpoints,
)


def test_checkpoint_slicing_uses_generated_tokens_only() -> None:
    assert checkpoint_prefixes(range(10), [2, 5, 20]) == {
        2: (0, 1),
        5: (0, 1, 2, 3, 4),
        20: tuple(range(10)),
    }


@pytest.mark.parametrize("bad", [[], [0], [1, 1], [2, 1], [-1, 1]])
def test_invalid_checkpoints_fail(bad: list[int]) -> None:
    with pytest.raises(ValueError):
        validate_checkpoints(bad)


def test_action_mask() -> None:
    assert available_action_offsets(0, 4) == (0, 1, 2)
    assert available_action_offsets(2, 4) == (0, 1)
    assert available_action_offsets(3, 4) == (0,)


def test_semantic_checkpoints_wait_for_visible_boundaries() -> None:
    tokens = tuple("abcdefgh.ijklmnop\nqrstuvwxyz")
    specs = semantic_checkpoint_specs(
        tokens,
        (4, 12, 24),
        decode=lambda values: "".join(values),
        maximum_delay=6,
    )
    assert [row["token_budget"] for row in specs] == [9, 18, 28]
    assert [row["boundary_type"] for row in specs] == [
        "sentence",
        "line",
        "natural_or_budget_end",
    ]


def test_sentence_checkpoints_deduplicate_visible_endpoint_and_stop_at_think_end() -> None:
    text = "One.  Two? </think>ignored"
    tokens = tuple(range(len(text)))
    specs = sentence_checkpoint_specs(
        tokens,
        decode=lambda values: "".join(text[value] for value in values),
        minimum_tokens_between_boundaries=2,
    )
    assert [row["token_budget"] for row in specs] == [4, 10]
    assert [row["boundary_type"] for row in specs] == [
        "sentence-like",
        "sentence-like",
    ]

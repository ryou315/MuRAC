import pytest

from murac.data.splits import assert_group_disjoint, stable_split
from murac.schemas import SplitName


def test_split_is_stable() -> None:
    first = stable_split("item-42", namespace="gsm8k-v1")
    assert first == stable_split("item-42", namespace="gsm8k-v1")


def test_group_disjoint_rejects_leakage() -> None:
    with pytest.raises(ValueError, match="both"):
        assert_group_disjoint(
            [("same", SplitName.TRAIN), ("same", SplitName.VALIDATION)]
        )


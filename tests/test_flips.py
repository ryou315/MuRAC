import pytest

from murac.labels.flips import flip_labels


@pytest.mark.parametrize(
    ("now", "future", "damage", "repair"),
    [
        (False, False, False, False),
        (False, True, False, True),
        (True, False, True, False),
        (True, True, False, False),
    ],
)
def test_flip_truth_table(now: bool, future: bool, damage: bool, repair: bool) -> None:
    result = flip_labels(now, future)
    assert result.damage is damage
    assert result.repair is repair


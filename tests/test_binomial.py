import pytest

from murac.statistics.binomial import wilson_interval


def test_wilson_interval_contains_observed_proportion() -> None:
    lower, upper = wilson_interval(8, 10)
    assert lower < 0.8 < upper
    assert 0 <= lower <= upper <= 1


def test_wilson_interval_validates_counts() -> None:
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)

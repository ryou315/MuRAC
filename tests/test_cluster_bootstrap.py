import pytest

from murac.statistics.cluster_bootstrap import item_any_event_exact_interval


def test_item_any_event_interval_keeps_nested_seeds_in_one_unit() -> None:
    rows = [
        {"item_id": "a", "event": False},
        {"item_id": "a", "event": True},
        {"item_id": "b", "event": False},
        {"item_id": "b", "event": False},
    ]
    interval = item_any_event_exact_interval(rows, "event")
    assert interval["event_items"] == 1
    assert interval["item_count"] == 2
    assert interval["estimate"] == pytest.approx(0.5)


def test_all_zero_exact_interval_has_positive_upper_bound() -> None:
    rows = [{"item_id": str(index), "event": False} for index in range(60)]
    interval = item_any_event_exact_interval(rows, "event")
    assert interval["estimate"] == 0.0
    assert 0.0 < interval["upper"] < 0.1

from murac.statistics.paired import (
    exact_mcnemar_pvalue,
    holm_adjust,
    paired_item_bootstrap_difference,
)


def _rows(values):
    return [
        {"item_id": item, "trajectory_seed": seed, "metric": value}
        for item, seed, value in values
    ]


def test_paired_bootstrap_keeps_seeds_nested_within_item() -> None:
    left = _rows([("a", 0, 2), ("a", 1, 4), ("b", 0, 6), ("b", 1, 8)])
    right = _rows([("a", 0, 1), ("a", 1, 1), ("b", 0, 1), ("b", 1, 1)])
    result = paired_item_bootstrap_difference(
        left, right, "metric", resamples=100, seed=1
    )
    assert result["estimate"] == 4.0


def test_exact_mcnemar_and_holm() -> None:
    assert exact_mcnemar_pvalue([True, True], [False, False]) == 0.5
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.2})
    assert adjusted == {"a": 0.03, "b": 0.08, "c": 0.2}

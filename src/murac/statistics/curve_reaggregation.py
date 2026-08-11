"""Independent, vectorized reaggregation for learned-policy curve points."""

from __future__ import annotations

import math
from collections import defaultdict
from functools import cache
from typing import Any

import numpy as np

CURVE_METRICS = {
    "accuracy": "correct",
    "reasoning_tokens": "reasoning_tokens",
    "total_tokens": "total_tokens",
    "negative_flip_incident_rate": "negative_flip_incident",
    "positive_flip_capture_rate": "positive_flip_capture",
    "premature_stop_error_rate": "premature_stop_error",
    "prevented_full_budget_damage_rate": "prevented_full_budget_damage",
}

EVENT_METRICS = {
    "negative_flip_incident": "negative_flip_incident_rate",
    "positive_flip_capture": "positive_flip_capture_rate",
    "premature_stop_error": "premature_stop_error_rate",
    "prevented_full_budget_damage": "prevented_full_budget_damage_rate",
}


def _binomial_upper_tail(trials: int, successes: int, probability: float) -> float:
    if successes <= 0:
        return 1.0
    if successes > trials:
        return 0.0
    if probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return 1.0
    logs = [
        math.lgamma(trials + 1)
        - math.lgamma(k + 1)
        - math.lgamma(trials - k + 1)
        + k * math.log(probability)
        + (trials - k) * math.log1p(-probability)
        for k in range(successes, trials + 1)
    ]
    maximum = max(logs)
    return min(1.0, math.exp(maximum) * sum(math.exp(value - maximum) for value in logs))


@cache
def _beta_integer_quantile(probability: float, alpha: int, beta: int) -> float:
    """Beta quantile for positive integer shapes, without a SciPy dependency."""

    if probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return 1.0
    low, high = 0.0, 1.0
    trials = alpha + beta - 1
    for _ in range(80):
        middle = (low + high) / 2.0
        cdf = _binomial_upper_tail(trials, alpha, middle)
        if cdf < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def item_any_event_exact_interval(
    rows: list[dict[str, Any]], event_key: str, *, confidence: float = 0.95
) -> dict[str, float | int | str]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(bool(row[event_key]))
    if not grouped:
        raise ValueError("rows must contain at least one item")
    events = sum(any(values) for values in grouped.values())
    count = len(grouped)
    tail = (1.0 - confidence) / 2.0
    lower = 0.0 if events == 0 else _beta_integer_quantile(tail, events, count - events + 1)
    upper = (
        1.0
        if events == count
        else _beta_integer_quantile(1.0 - tail, events + 1, count - events)
    )
    return {
        "estimate": events / count,
        "lower": lower,
        "upper": upper,
        "event_items": events,
        "item_count": count,
        "unit": "item_any_event_across_nested_seeds",
        "method": "two-sided Clopper-Pearson",
    }


def summarize_curve_method_rows(
    rows: list[dict[str, Any]],
    *,
    resamples: int = 2000,
    seed: int = 20260804,
) -> dict[str, Any]:
    """Rebuild all public curve metrics with items as bootstrap clusters.

    Decoder seeds remain nested within an item.  The implementation computes
    all seven metrics from the same deterministic resample index matrix, which
    is equivalent to calling the scalar item-cluster bootstrap once per metric
    with the same seed but avoids repeatedly materializing row dictionaries.
    """

    if not rows:
        raise ValueError("curve rows must not be empty")
    if resamples <= 0:
        raise ValueError("resamples must be positive")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seed_sets: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        item_id = str(row["item_id"])
        trajectory_seed = int(row["trajectory_seed"])
        if trajectory_seed in seed_sets[item_id]:
            raise ValueError(f"duplicate trajectory seed {trajectory_seed} for item {item_id}")
        seed_sets[item_id].add(trajectory_seed)
        grouped[item_id].append(row)

    item_ids = sorted(grouped)
    metric_names = tuple(CURVE_METRICS)
    item_sums = np.empty((len(item_ids), len(metric_names)), dtype=np.float64)
    item_counts = np.empty(len(item_ids), dtype=np.int64)
    for item_index, item_id in enumerate(item_ids):
        item_rows = grouped[item_id]
        item_counts[item_index] = len(item_rows)
        for metric_index, metric_name in enumerate(metric_names):
            row_key = CURVE_METRICS[metric_name]
            values = np.asarray([float(row[row_key]) for row in item_rows], dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite {row_key} for item {item_id}")
            item_sums[item_index, metric_index] = values.sum()

    estimates = item_sums.sum(axis=0) / item_counts.sum()
    rng = np.random.default_rng(seed)
    sampled_indexes = rng.choice(
        len(item_ids),
        size=(resamples, len(item_ids)),
        replace=True,
    )
    sampled_counts = item_counts[sampled_indexes].sum(axis=1)
    sampled_sums = item_sums[sampled_indexes].sum(axis=1)
    sampled_means = sampled_sums / sampled_counts[:, None]
    bounds = np.quantile(sampled_means, [0.025, 0.975], axis=0)

    summary: dict[str, Any] = {
        "trajectory_count": len(rows),
        "item_count": len(item_ids),
        "decoder_seed_count": len({seed for values in seed_sets.values() for seed in values}),
    }
    for metric_index, metric_name in enumerate(metric_names):
        summary[metric_name] = {
            "estimate": float(estimates[metric_index]),
            "lower": float(bounds[0, metric_index]),
            "upper": float(bounds[1, metric_index]),
        }
    summary["sparse_event_item_sensitivity"] = {
        event_name: item_any_event_exact_interval(rows, event_name)
        for event_name in EVENT_METRICS
    }
    return summary

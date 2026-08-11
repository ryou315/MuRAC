"""Item-clustered bootstrap primitives; seeds remain nested within each item."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import beta


def item_cluster_bootstrap(
    rows: list[dict[str, Any]],
    statistic: Callable[[list[dict[str, Any]]], float],
    *,
    resamples: int = 2000,
    seed: int = 20260804,
) -> dict[str, float]:
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(row)
    item_ids = sorted(grouped)
    if not item_ids:
        raise ValueError("rows must contain at least one item")
    estimate = float(statistic(rows))
    rng = np.random.default_rng(seed)
    sampled_values = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sampled_ids = rng.choice(item_ids, size=len(item_ids), replace=True)
        sample = [record for item_id in sampled_ids for record in grouped[str(item_id)]]
        sampled_values[index] = statistic(sample)
    lower, upper = np.quantile(sampled_values, [0.025, 0.975])
    return {"estimate": estimate, "lower": float(lower), "upper": float(upper)}


def item_any_event_exact_interval(
    rows: list[dict[str, Any]],
    event_key: str,
    *,
    confidence: float = 0.95,
) -> dict[str, float | int | str]:
    """Exact interval for whether an item has any event across nested seeds.

    This sensitivity summary uses the item, rather than a trajectory seed, as
    the independent Bernoulli unit. It is particularly useful when every
    observed trajectory has zero events, where a percentile bootstrap becomes
    degenerate and should not be read as proving a zero population rate.
    """

    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(bool(row[event_key]))
    if not grouped:
        raise ValueError("rows must contain at least one item")
    events = sum(any(values) for values in grouped.values())
    count = len(grouped)
    alpha = 1.0 - confidence
    lower = 0.0 if events == 0 else float(beta.ppf(alpha / 2.0, events, count - events + 1))
    upper = (
        1.0 if events == count else float(beta.ppf(1.0 - alpha / 2.0, events + 1, count - events))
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

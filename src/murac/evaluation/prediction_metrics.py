"""Calibration and discrimination metrics for checkpoint prediction heads."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from murac.statistics.cluster_bootstrap import item_cluster_bootstrap


def expected_calibration_error(
    targets: np.ndarray, scores: np.ndarray, *, bins: int = 10
) -> float:
    if bins <= 1 or len(targets) != len(scores) or len(targets) == 0:
        raise ValueError("ECE requires equal non-empty arrays and at least two bins")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(targets)
    value = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (scores >= lower) & (
            scores <= upper if index == bins - 1 else scores < upper
        )
        if mask.any():
            value += float(mask.mean()) * abs(
                float(scores[mask].mean()) - float(targets[mask].mean())
            )
    return value if total else float("nan")


def _cluster_metric_interval(
    rows: list[dict[str, Any]],
    statistic: Callable[[list[dict[str, Any]]], float],
    *,
    resamples: int = 2000,
    seed: int = 20260804,
) -> dict[str, float | bool | None | str]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(row)
    item_ids = sorted(grouped)
    estimate = float(statistic(rows))
    if not np.isfinite(estimate):
        return {
            "estimate": None,
            "lower": None,
            "upper": None,
            "metric_defined": False,
            "undefined_reason": "single_class_labels",
        }
    rng = np.random.default_rng(seed)
    values = []
    attempts = 0
    while len(values) < resamples and attempts < resamples * 10:
        attempts += 1
        sampled = rng.choice(item_ids, size=len(item_ids), replace=True)
        sample = [record for item_id in sampled for record in grouped[str(item_id)]]
        value = float(statistic(sample))
        if np.isfinite(value):
            values.append(value)
    if len(values) < max(100, resamples // 2):
        return {
            "estimate": estimate,
            "lower": None,
            "upper": None,
            "metric_defined": True,
            "interval_defined": False,
            "undefined_reason": "insufficient_finite_bootstrap_resamples",
        }
    lower, upper = np.quantile(values, [0.025, 0.975])
    return {
        "estimate": estimate,
        "lower": float(lower),
        "upper": float(upper),
        "metric_defined": True,
        "interval_defined": True,
        "undefined_reason": None,
    }


def summarize_binary_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("prediction rows must not be empty")

    def arrays(sample: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray([float(row["target"]) for row in sample]),
            np.asarray([float(row["score"]) for row in sample]),
        )

    def prevalence(sample: list[dict[str, Any]]) -> float:
        return float(arrays(sample)[0].mean())

    def brier(sample: list[dict[str, Any]]) -> float:
        targets, scores = arrays(sample)
        return float(np.mean((targets - scores) ** 2))

    def ece(sample: list[dict[str, Any]]) -> float:
        targets, scores = arrays(sample)
        return expected_calibration_error(targets, scores)

    def auroc(sample: list[dict[str, Any]]) -> float:
        targets, scores = arrays(sample)
        return (
            float(roc_auc_score(targets, scores))
            if len(np.unique(targets)) == 2
            else float("nan")
        )

    def auprc(sample: list[dict[str, Any]]) -> float:
        targets, scores = arrays(sample)
        return (
            float(average_precision_score(targets, scores))
            if len(np.unique(targets)) == 2
            else float("nan")
        )

    return {
        "count": len(rows),
        "item_count": len({row["item_id"] for row in rows}),
        "prevalence": item_cluster_bootstrap(rows, prevalence),
        "brier": item_cluster_bootstrap(rows, brier),
        "ece_10_bin": item_cluster_bootstrap(rows, ece),
        "auroc": _cluster_metric_interval(rows, auroc),
        "auprc": _cluster_metric_interval(rows, auprc),
    }


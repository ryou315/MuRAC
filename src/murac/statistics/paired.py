"""Item-level paired comparisons and frozen-family multiplicity correction."""

from __future__ import annotations

from collections import defaultdict
from math import comb
from typing import Any

import numpy as np
from scipy.stats import wilcoxon


def _paired_item_values(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    metric: str,
) -> dict[str, float]:
    def grouped(rows: list[dict[str, Any]]) -> dict[str, dict[int, float]]:
        result: dict[str, dict[int, float]] = defaultdict(dict)
        for row in rows:
            item_id = str(row["item_id"])
            seed = int(row["trajectory_seed"])
            if seed in result[item_id]:
                raise ValueError("method rows duplicate an item/seed pair")
            result[item_id][seed] = float(row[metric])
        return result

    left_grouped = grouped(left)
    right_grouped = grouped(right)
    if set(left_grouped) != set(right_grouped):
        raise ValueError("paired methods do not contain the same items")
    differences = {}
    for item_id in left_grouped:
        if set(left_grouped[item_id]) != set(right_grouped[item_id]):
            raise ValueError("paired methods do not contain the same nested seeds")
        differences[item_id] = float(
            np.mean(
                [
                    left_grouped[item_id][seed] - right_grouped[item_id][seed]
                    for seed in left_grouped[item_id]
                ]
            )
        )
    return differences


def paired_item_bootstrap_difference(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    metric: str,
    *,
    resamples: int = 10000,
    seed: int = 20260804,
) -> dict[str, float]:
    differences = _paired_item_values(left, right, metric)
    values = np.asarray([differences[item_id] for item_id in sorted(differences)])
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {
        "estimate": float(values.mean()),
        "lower": float(lower),
        "upper": float(upper),
    }


def exact_mcnemar_pvalue(left_correct: list[bool], right_correct: list[bool]) -> float:
    if len(left_correct) != len(right_correct) or not left_correct:
        raise ValueError("McNemar inputs must be equal and non-empty")
    pairs = list(zip(left_correct, right_correct, strict=True))
    left_only = sum(left and not right for left, right in pairs)
    right_only = sum(right and not left for left, right in pairs)
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = sum(comb(discordant, value) for value in range(min(left_only, right_only) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def paired_wilcoxon_pvalue(
    left: list[dict[str, Any]], right: list[dict[str, Any]], metric: str
) -> float:
    differences = np.asarray(list(_paired_item_values(left, right, metric).values()))
    if np.allclose(differences, 0.0):
        return 1.0
    return float(wilcoxon(differences, zero_method="pratt", alternative="two-sided").pvalue)


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    if not pvalues or any(not 0.0 <= value <= 1.0 for value in pvalues.values()):
        raise ValueError("Holm correction requires named p-values in [0, 1]")
    ordered = sorted(pvalues, key=lambda name: (pvalues[name], name))
    adjusted = {}
    running = 0.0
    count = len(ordered)
    for index, name in enumerate(ordered):
        value = min(1.0, (count - index) * pvalues[name])
        running = max(running, value)
        adjusted[name] = running
    return adjusted

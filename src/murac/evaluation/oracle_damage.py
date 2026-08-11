"""Retrospective adjacent-damage diagnostics for frozen MuRAC scores.

The oracle in this module is deliberately narrower than the suffix oracle in
``murac.labels.oracle``.  It changes only the score of an already-valid
adjacent CONTINUE action and never constructs a deployable policy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def adjacent_harmful_targets(correctness: Sequence[bool]) -> np.ndarray:
    """Return the paper's exact current-correct/next-incorrect target."""

    values = np.asarray(correctness, dtype=np.bool_)
    if values.ndim != 1 or not len(values):
        raise ValueError("correctness must be a non-empty one-dimensional sequence")
    targets = np.zeros(len(values), dtype=np.float64)
    if len(values) > 1:
        targets[:-1] = values[:-1] & ~values[1:]
    return targets


def _validated_scores(
    action_values: np.ndarray,
    action_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(action_values, dtype=np.float64)
    mask = np.asarray(action_mask, dtype=np.bool_)
    if values.ndim != 2 or values.shape != mask.shape:
        raise ValueError("action values and action mask must share a two-dimensional shape")
    if values.shape[1] != 2:
        raise ValueError("the V6 adjacent oracle requires exactly STOP and CONTINUE actions")
    if not np.all(mask[:, 0]):
        raise ValueError("STOP must be valid at every checkpoint")
    if mask[-1, 1] or np.any(~mask[:-1, 1]):
        raise ValueError("CONTINUE must be valid exactly before the terminal checkpoint")
    if not np.isfinite(values[mask]).all():
        raise ValueError("all valid action values must be finite")
    return values, mask


def oracle_adjusted_action_values(
    action_values: np.ndarray,
    action_mask: np.ndarray,
    correctness: Sequence[bool],
    *,
    lambda_damage: float,
) -> np.ndarray:
    """Subtract the realized adjacent harmful label from valid CONTINUE scores."""

    values, mask = _validated_scores(action_values, action_mask)
    if lambda_damage < 0.0 or not np.isfinite(lambda_damage):
        raise ValueError("lambda_damage must be finite and non-negative")
    targets = adjacent_harmful_targets(correctness)
    if len(targets) != len(values):
        raise ValueError("correctness and action values must share a checkpoint count")
    adjusted = values.copy()
    adjusted[mask[:, 1], 1] -= float(lambda_damage) * targets[mask[:, 1]]
    return adjusted


def learned_plugin_action_values(
    action_values: np.ndarray,
    action_mask: np.ndarray,
    damage_probabilities: Sequence[float],
    *,
    lambda_damage: float,
) -> np.ndarray:
    """Integrate a learned adjacent-damage probability into disabled scores."""

    values, mask = _validated_scores(action_values, action_mask)
    probabilities = np.asarray(damage_probabilities, dtype=np.float64)
    if probabilities.shape != (len(values),):
        raise ValueError("damage probabilities must provide one value per checkpoint")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("damage probabilities must be finite values in [0, 1]")
    if lambda_damage < 0.0 or not np.isfinite(lambda_damage):
        raise ValueError("lambda_damage must be finite and non-negative")
    adjusted = values.copy()
    adjusted[mask[:, 1], 1] -= float(lambda_damage) * probabilities[mask[:, 1]]
    return adjusted


def stop_continue_gaps(
    action_values: np.ndarray,
    action_mask: np.ndarray,
) -> np.ndarray:
    """Return STOP minus CONTINUE, with NaN where continuation is unavailable."""

    values, mask = _validated_scores(action_values, action_mask)
    gaps = np.full(len(values), np.nan, dtype=np.float64)
    gaps[mask[:, 1]] = values[mask[:, 1], 0] - values[mask[:, 1], 1]
    return gaps


def exact_margin_candidates(gaps: np.ndarray) -> np.ndarray:
    """Enumerate every deterministic margin regime without interpolation."""

    values = np.asarray(gaps, dtype=np.float64)
    finite = np.unique(values[np.isfinite(values)])
    if not len(finite):
        raise ValueError("at least one finite actionable score gap is required")
    candidates = np.concatenate((finite, np.nextafter(finite, np.inf)))
    return np.unique(candidates)


def stop_indices_from_gaps(
    gaps: np.ndarray,
    lengths: Sequence[int],
    *,
    margin: float,
) -> np.ndarray:
    """Vectorized frozen stopping rule over a padded trajectory-gap matrix."""

    values = np.asarray(gaps, dtype=np.float64)
    sizes = np.asarray(lengths, dtype=np.int64)
    if values.ndim != 2 or sizes.shape != (values.shape[0],):
        raise ValueError("gaps must be a matrix with one length per trajectory")
    if not np.isfinite(margin):
        raise ValueError("margin must be finite")
    if np.any(sizes < 1) or np.any(sizes > values.shape[1]):
        raise ValueError("trajectory lengths are outside the padded matrix")
    checkpoint = np.arange(values.shape[1])[None, :]
    actionable = checkpoint < (sizes[:, None] - 1)
    decisions = actionable & np.isfinite(values) & (values >= float(margin))
    any_stop = decisions.any(axis=1)
    first_stop = np.argmax(decisions, axis=1)
    return np.where(any_stop, first_stop, sizes - 1).astype(np.int64)

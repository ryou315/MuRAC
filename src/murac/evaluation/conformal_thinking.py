"""Risk-controlled upper/lower exits inspired by Conformal Thinking.

This module deliberately reuses the frozen LYNX correctness probe so the
comparison changes only the stopping rule.  Calibration is performed at the
trajectory level: an exact binomial upper bound controls incorrect confident
exits, while a distribution-free Hoeffding bound controls farsighted low-score
exits whose remaining suffix still contains correct answers.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.stats import beta

from murac.evaluation.prediction_metrics import summarize_binary_predictions
from murac.evaluation.replay import summarize_policy_rows, trajectory_outcome
from murac.evaluation.split_selection import select_evaluation_records
from murac.model.lynx import LYNXConfig, LYNXProbe
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.training.lynx import joined_lynx_records, lynx_role


@dataclass(frozen=True)
class ExitDecision:
    stop_index: int
    reason: str


def clopper_pearson_upper(errors: int, count: int, *, delta: float) -> float:
    """One-sided exact upper confidence bound for a Bernoulli error rate."""

    if count <= 0 or not 0 <= errors <= count:
        raise ValueError("errors and count must satisfy 0 <= errors <= count")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie strictly between zero and one")
    if errors == count:
        return 1.0
    return float(beta.ppf(1.0 - delta, errors + 1, count - errors))


def bounded_mean_upper(losses: np.ndarray, *, delta: float) -> float:
    """Hoeffding upper bound for independent losses in the unit interval."""

    if losses.ndim != 1 or len(losses) == 0:
        raise ValueError("losses must be a non-empty vector")
    if np.any((losses < 0.0) | (losses > 1.0)):
        raise ValueError("losses must lie in the unit interval")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must lie strictly between zero and one")
    correction = math.sqrt(math.log(1.0 / delta) / (2.0 * len(losses)))
    return min(1.0, float(np.mean(losses)) + correction)


def dynamic_lower_threshold(
    token_budget: float,
    *,
    maximum_budget: float,
    slope: float,
    shift: float,
    lower: float,
    upper: float,
) -> float:
    """Scaled sigmoid lower-exit threshold ``sigma(c*(w-sB), l, u)``."""

    if maximum_budget <= 0.0:
        raise ValueError("maximum_budget must be positive")
    if slope < 0.0 or not 0.0 <= shift <= 1.0:
        raise ValueError("slope must be non-negative and shift must be in [0, 1]")
    if not 0.0 <= lower <= upper <= 1.0:
        raise ValueError("lower and upper must satisfy 0 <= lower <= upper <= 1")
    value = slope * (float(token_budget) - shift * maximum_budget)
    sigmoid = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, value))))
    return lower + (upper - lower) * sigmoid


def conformal_thinking_stop(
    scores: np.ndarray,
    token_budgets: np.ndarray,
    *,
    upper_threshold: float,
    lower_slope: float,
    lower_shift: float,
    lower_bound: float,
    upper_bound: float,
    maximum_budget: float,
    lower_enabled: bool = True,
) -> ExitDecision:
    """Apply the upper-confidence exit before the dynamic lower exit."""

    if scores.ndim != 1 or token_budgets.shape != scores.shape or len(scores) == 0:
        raise ValueError("scores and token_budgets must be non-empty vectors")
    maximum_budget = float(maximum_budget)
    if maximum_budget <= 0.0:
        raise ValueError("maximum_budget must be positive")
    for index in range(len(scores) - 1):
        if float(scores[index]) >= upper_threshold:
            return ExitDecision(index, "upper")
        if lower_enabled:
            threshold = dynamic_lower_threshold(
                float(token_budgets[index]),
                maximum_budget=maximum_budget,
                slope=lower_slope,
                shift=lower_shift,
                lower=lower_bound,
                upper=upper_bound,
            )
            if float(scores[index]) <= threshold:
                return ExitDecision(index, "lower")
    return ExitDecision(len(scores) - 1, "forced_final")


def _upper_only_stop(scores: np.ndarray, threshold: float) -> ExitDecision:
    candidates = np.flatnonzero(scores[:-1] >= threshold)
    if len(candidates):
        return ExitDecision(int(candidates[0]), "upper")
    return ExitDecision(len(scores) - 1, "forced_final")


def _mean_selected_tokens(records: list[dict[str, Any]], decisions: list[ExitDecision]) -> float:
    return float(
        np.mean(
            [
                row["checkpoints"][decision.stop_index]["token_budget"]
                for row, decision in zip(records, decisions, strict=True)
            ]
        )
    )


def calibrate_upper_threshold(
    records: list[dict[str, Any]],
    scores: dict[str, np.ndarray],
    *,
    candidates: list[float],
    epsilon: float,
    delta: float,
) -> dict[str, Any]:
    """Choose the most token-efficient upper rule satisfying its risk bound."""

    if not records or not candidates:
        raise ValueError("upper calibration requires records and candidates")
    diagnostics = []
    for threshold in sorted({float(value) for value in candidates}):
        decisions = [_upper_only_stop(scores[row["record_id"]], threshold) for row in records]
        losses = [
            int(
                decision.reason == "upper"
                and not row["checkpoints"][decision.stop_index]["stop_correct"]
            )
            for row, decision in zip(records, decisions, strict=True)
        ]
        diagnostic = {
            "threshold": threshold,
            "error_count": int(sum(losses)),
            "trajectory_count": len(losses),
            "empirical_risk": float(np.mean(losses)),
            "risk_upper_bound": clopper_pearson_upper(int(sum(losses)), len(losses), delta=delta),
            "mean_reasoning_tokens": _mean_selected_tokens(records, decisions),
        }
        diagnostics.append(diagnostic)
    feasible = [row for row in diagnostics if row["risk_upper_bound"] <= epsilon]
    if not feasible:
        return {
            "selected": {
                "threshold": 1.01,
                "error_count": 0,
                "trajectory_count": len(records),
                "empirical_risk": 0.0,
                "risk_upper_bound": 0.0,
                "mean_reasoning_tokens": float(
                    np.mean([row["checkpoints"][-1]["token_budget"] for row in records])
                ),
                "fallback": True,
            },
            "candidates": diagnostics,
        }
    selected = min(
        feasible,
        key=lambda row: (row["mean_reasoning_tokens"], -row["threshold"]),
    )
    return {"selected": selected, "candidates": diagnostics}


def _lower_loss(row: dict[str, Any], decision: ExitDecision) -> float:
    if decision.reason != "lower":
        return 0.0
    suffix = row["checkpoints"][decision.stop_index :]
    return float(np.mean([float(checkpoint["stop_correct"]) for checkpoint in suffix]))


def calibrate_lower_slope(
    records: list[dict[str, Any]],
    scores: dict[str, np.ndarray],
    *,
    upper_threshold: float,
    candidates: list[float],
    shift: float,
    lower_bound: float,
    upper_bound: float,
    epsilon: float,
    delta: float,
    maximum_budget: float = 1024.0,
) -> dict[str, Any]:
    """Choose the most token-efficient dynamic lower rule under bounded risk."""

    if not records or not candidates:
        raise ValueError("lower calibration requires records and candidates")
    diagnostics = []
    for slope in sorted({float(value) for value in candidates}):
        decisions = []
        for row in records:
            budgets = np.asarray(
                [checkpoint["token_budget"] for checkpoint in row["checkpoints"]],
                dtype=np.float64,
            )
            decisions.append(
                conformal_thinking_stop(
                    scores[row["record_id"]],
                    budgets,
                    upper_threshold=upper_threshold,
                    lower_slope=slope,
                    lower_shift=shift,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                    maximum_budget=maximum_budget,
                )
            )
        losses = np.asarray(
            [_lower_loss(row, decision) for row, decision in zip(records, decisions, strict=True)],
            dtype=np.float64,
        )
        diagnostics.append(
            {
                "slope": slope,
                "lower_exit_count": sum(decision.reason == "lower" for decision in decisions),
                "trajectory_count": len(decisions),
                "empirical_risk": float(np.mean(losses)),
                "risk_upper_bound": bounded_mean_upper(losses, delta=delta),
                "mean_reasoning_tokens": _mean_selected_tokens(records, decisions),
            }
        )
    feasible = [row for row in diagnostics if row["risk_upper_bound"] <= epsilon]
    if not feasible:
        decisions = [_upper_only_stop(scores[row["record_id"]], upper_threshold) for row in records]
        return {
            "selected": {
                "slope": 0.0,
                "enabled": False,
                "lower_exit_count": 0,
                "trajectory_count": len(records),
                "empirical_risk": 0.0,
                "risk_upper_bound": 0.0,
                "mean_reasoning_tokens": _mean_selected_tokens(records, decisions),
                "fallback": True,
            },
            "candidates": diagnostics,
        }
    selected = min(
        feasible,
        key=lambda row: (row["mean_reasoning_tokens"], row["slope"]),
    )
    selected = {**selected, "enabled": True}
    return {"selected": selected, "candidates": diagnostics}


def _score_records(
    records: list[dict[str, Any]],
    *,
    training_report: dict[str, Any],
    weights: str,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model = LYNXProbe(LYNXConfig(**training_report["model_config"]))
    model.load_state_dict(load_file(weights, device=str(device)))
    model.to(device).eval()
    scores = {}
    with torch.inference_mode():
        for row in records:
            with np.load(row["feature_file"]) as arrays:
                hidden = torch.from_numpy(arrays["hidden"].astype(np.float32))
            logits = model(hidden.unsqueeze(0).to(device))[0]
            scores[row["record_id"]] = torch.sigmoid(logits).cpu().numpy()
    return scores


def evaluate_conformal_thinking(config: dict[str, Any]) -> dict[str, Any]:
    """Calibrate and evaluate the fixed-checkpoint Conformal Thinking adaptation."""

    validation_ratio = float(config["validation_ratio"])
    records = joined_lynx_records(config)
    evaluation_split = str(config.get("evaluation_split", "validation"))
    if evaluation_split == "final_test":
        calibration_config = {
            **config,
            "trajectory_records": config["calibration_trajectory_records"],
            "feature_manifest": config["calibration_feature_manifest"],
        }
        calibration_records = joined_lynx_records(calibration_config)
        evaluation = select_evaluation_records(
            records,
            evaluation_split=evaluation_split,
            validation_ratio=validation_ratio,
        )
    else:
        calibration_records = records
        evaluation = [
            row
            for row in records
            if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio) == "evaluation"
        ]
    calibration = [
        row
        for row in calibration_records
        if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio) == "calibration"
    ]
    training_report = json.loads(Path(config["training_report"]).read_text(encoding="utf-8"))
    device = torch.device(str(config.get("device", "cpu")))
    scores = _score_records(
        [*calibration, *evaluation],
        training_report=training_report,
        weights=str(config["weights"]),
        device=device,
    )

    calibration_config = config["calibration"]
    delta = float(calibration_config["delta"])
    shift = float(calibration_config["lower_shift"])
    lower_bound = float(calibration_config["lower_bound"])
    upper_bound = float(calibration_config["upper_bound"])
    maximum_budget = float(config.get("maximum_reasoning_tokens", 1024.0))
    method_rows: dict[str, list[dict[str, Any]]] = {}
    calibrations: dict[str, Any] = {}
    exit_counts: dict[str, dict[str, int]] = {}
    for risk in calibration_config["risk_levels"]:
        name = str(risk["name"])
        upper = calibrate_upper_threshold(
            calibration,
            scores,
            candidates=calibration_config["upper_thresholds"],
            epsilon=float(risk["epsilon_upper"]),
            delta=delta / 2.0,
        )
        lower = calibrate_lower_slope(
            calibration,
            scores,
            upper_threshold=float(upper["selected"]["threshold"]),
            candidates=calibration_config["lower_slopes"],
            shift=shift,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            epsilon=float(risk["epsilon_lower"]),
            delta=delta / 2.0,
            maximum_budget=maximum_budget,
        )
        method = f"conformal-thinking-{name}"
        rows = []
        reasons = {"upper": 0, "lower": 0, "forced_final": 0}
        for row in evaluation:
            budgets = np.asarray(
                [checkpoint["token_budget"] for checkpoint in row["checkpoints"]],
                dtype=np.float64,
            )
            decision = conformal_thinking_stop(
                scores[row["record_id"]],
                budgets,
                upper_threshold=float(upper["selected"]["threshold"]),
                lower_slope=float(lower["selected"]["slope"]),
                lower_shift=shift,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                maximum_budget=maximum_budget,
                lower_enabled=bool(lower["selected"].get("enabled", True)),
            )
            reasons[decision.reason] += 1
            outcome = trajectory_outcome(
                row["trajectory"], stop_index=decision.stop_index, method=method
            )
            rows.append({**outcome, "exit_reason": decision.reason})
        method_rows[method] = rows
        exit_counts[method] = reasons
        calibrations[method] = {
            "epsilon_upper": float(risk["epsilon_upper"]),
            "epsilon_lower": float(risk["epsilon_lower"]),
            "familywise_delta": delta,
            "upper": upper,
            "lower": lower,
        }

    prediction_rows = [
        {
            "item_id": row["item_id"],
            "trajectory_seed": int(row["trajectory"]["seed"]),
            "checkpoint_index": index,
            "target": float(checkpoint["stop_correct"]),
            "score": float(scores[row["record_id"]][index]),
        }
        for row in evaluation
        for index, checkpoint in enumerate(row["checkpoints"])
    ]
    output_dir = Path(config["output_dir"])
    all_rows = [row for rows in method_rows.values() for row in rows]
    atomic_write_text(
        output_dir / "policy_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in all_rows),
    )
    atomic_write_text(
        output_dir / "prediction_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in prediction_rows),
    )
    result = {
        "status": "ok",
        "method": "Conformal Thinking-compatible fixed-checkpoint adaptation",
        "deviation": (
            "Uses the shared fixed token checkpoints and a frozen LYNX hidden-state "
            "probe instead of the original chunk-boundary confidence, expected-answer-"
            "type, and probe signal ensemble. The upper loss uses an exact binomial "
            "bound; the fractional lower loss uses a Hoeffding bound."
        ),
        "validity_scope": (
            "Risk certificates apply to the frozen calibration procedure under "
            "trajectory-level exchangeability; they are not token-level guarantees."
        ),
        "code_commit": git_commit(),
        "evaluation_split": evaluation_split,
        "maximum_reasoning_tokens": maximum_budget,
        "calibration_trajectory_count": len(calibration),
        "evaluation_trajectory_count": len(evaluation),
        "calibrations": calibrations,
        "exit_counts": exit_counts,
        "prediction": summarize_binary_predictions(prediction_rows),
        "methods": {method: summarize_policy_rows(rows) for method, rows in method_rows.items()},
    }
    atomic_write_json(output_dir / "conformal_thinking_report.json", result)
    return result

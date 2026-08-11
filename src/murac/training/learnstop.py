"""LearnStop-8 logistic baseline over prefix-observable features."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from murac.features.extract import SCALAR_FEATURE_NAMES
from murac.reproducibility import atomic_write_json, git_commit, seed_everything
from murac.training.lynx import joined_lynx_records, lynx_role

LEARNSTOP_FEATURE_NAMES = (
    "normalized_budget",
    "normalized_checkpoint_index",
    "mean_answer_log_probability",
    "answer_token_entropy",
    "matches_previous_answer",
    "normalized_answer_run_length",
    "prefix_vote_share",
    "backtracking_marker_density",
)


def learnstop_features(
    row: dict[str, Any], *, maximum_reasoning_tokens: float = 1024.0
) -> np.ndarray:
    """Construct the eight causal deployment features from probed prefixes."""

    checkpoints = row["checkpoints"]
    with np.load(row["feature_file"]) as arrays:
        scalars = arrays["scalars"].astype(np.float64)
    if len(scalars) != len(checkpoints):
        raise ValueError("LearnStop feature and answer checkpoints are misaligned")
    transition_index = SCALAR_FEATURE_NAMES.index("transition_word_frequency")
    maximum_budget = float(maximum_reasoning_tokens)
    if maximum_budget <= 0.0:
        raise ValueError("maximum_reasoning_tokens must be positive")
    values = []
    previous = None
    run_length = 0
    counts: dict[str, int] = {}
    for index, checkpoint in enumerate(checkpoints):
        answer = str(checkpoint.get("stop_answer") or "<missing>")
        log_probability = checkpoint.get("answer_mean_log_probability")
        entropy = checkpoint.get("answer_mean_token_entropy")
        if log_probability is None or entropy is None:
            raise ValueError("LearnStop requires answer-token statistics from a refinalized M1 run")
        matches_previous = float(previous is not None and answer == previous)
        run_length = run_length + 1 if answer == previous else 1
        counts[answer] = counts.get(answer, 0) + 1
        values.append(
            [
                float(checkpoint["token_budget"]) / maximum_budget,
                index / max(1, len(checkpoints) - 1),
                float(log_probability),
                float(entropy),
                matches_previous,
                run_length / len(checkpoints),
                counts[answer] / (index + 1),
                float(scalars[index, transition_index]),
            ]
        )
        previous = answer
    return np.asarray(values, dtype=np.float64)


def _flatten(
    records: list[dict[str, Any]], *, maximum_reasoning_tokens: float
) -> tuple[np.ndarray, np.ndarray]:
    features = np.concatenate(
        [
            learnstop_features(row, maximum_reasoning_tokens=maximum_reasoning_tokens)
            for row in records
        ],
        axis=0,
    )
    targets = np.asarray(
        [float(checkpoint["stop_correct"]) for row in records for checkpoint in row["checkpoints"]],
        dtype=np.float64,
    )
    return features, targets


def _standardize(
    train: np.ndarray, validation: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (train - mean) / scale, (validation - mean) / scale, mean, scale


def train_learnstop(config: dict[str, Any]) -> dict[str, Any]:
    training = config["training"]
    seed = int(training["seed"])
    seed_everything(seed)
    validation_ratio = float(training["validation_ratio"])
    maximum_reasoning_tokens = float(config.get("maximum_reasoning_tokens", 1024.0))
    records = joined_lynx_records(config)
    train_records = [
        row
        for row in records
        if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio) == "probe_train"
    ]
    validation_records = [
        row
        for row in records
        if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio) == "probe_validation"
    ]
    train_x, train_y = _flatten(train_records, maximum_reasoning_tokens=maximum_reasoning_tokens)
    validation_x, validation_y = _flatten(
        validation_records, maximum_reasoning_tokens=maximum_reasoning_tokens
    )
    train_x, validation_x, _, _ = _standardize(train_x, validation_x)
    candidates = []
    best = None
    for regularization in [float(value) for value in training["regularization_c"]]:
        model = LogisticRegression(
            C=regularization,
            class_weight="balanced",
            max_iter=int(training["max_iter"]),
            random_state=seed,
            solver="lbfgs",
        )
        model.fit(train_x, train_y)
        probabilities = model.predict_proba(validation_x)[:, 1]
        loss = float(log_loss(validation_y, probabilities, labels=[0.0, 1.0]))
        candidate = {"regularization_c": regularization, "validation_log_loss": loss}
        candidates.append(candidate)
        if best is None or (loss, regularization) < (
            best["validation_log_loss"],
            best["regularization_c"],
        ):
            best = candidate
    if best is None:
        raise RuntimeError("LearnStop regularization grid is empty")
    final_x_raw, final_y = _flatten(
        [*train_records, *validation_records],
        maximum_reasoning_tokens=maximum_reasoning_tokens,
    )
    final_mean = final_x_raw.mean(axis=0)
    final_scale = final_x_raw.std(axis=0)
    final_scale[final_scale < 1e-8] = 1.0
    model = LogisticRegression(
        C=float(best["regularization_c"]),
        class_weight="balanced",
        max_iter=int(training["max_iter"]),
        random_state=seed,
        solver="lbfgs",
    )
    model.fit((final_x_raw - final_mean) / final_scale, final_y)
    output_dir = Path(config["output_dir"])
    weights = {
        "feature_names": LEARNSTOP_FEATURE_NAMES,
        "maximum_reasoning_tokens": maximum_reasoning_tokens,
        "mean": final_mean.tolist(),
        "scale": final_scale.tolist(),
        "coefficient": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "regularization_c": float(best["regularization_c"]),
    }
    atomic_write_json(output_dir / "learnstop_weights.json", weights)
    report = {
        "status": "ok",
        "method": "LearnStop-8 compatible implementation",
        "deviation": (
            "Uses the shared boxed-answer finalization intervention and the shared "
            "backtracking-marker lexicon; classifier, eight feature definitions, "
            "grouped item splits and risk calibration follow LearnStop."
        ),
        "feature_names": LEARNSTOP_FEATURE_NAMES,
        "maximum_reasoning_tokens": maximum_reasoning_tokens,
        "probe_train_trajectories": len(train_records),
        "probe_validation_trajectories": len(validation_records),
        "selected_regularization_c": float(best["regularization_c"]),
        "regularization_candidates": candidates,
        "code_commit": git_commit(),
    }
    atomic_write_json(output_dir / "training_report.json", report)
    return report


def score_learnstop(features: np.ndarray, weights: dict[str, Any]) -> np.ndarray:
    normalized = (features - np.asarray(weights["mean"], dtype=np.float64)) / np.asarray(
        weights["scale"], dtype=np.float64
    )
    logits = normalized @ np.asarray(weights["coefficient"], dtype=np.float64) + float(
        weights["intercept"]
    )
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))

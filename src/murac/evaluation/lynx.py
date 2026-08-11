"""Split-conformal thresholding for the LYNX-compatible probe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from murac.evaluation.prediction_metrics import summarize_binary_predictions
from murac.evaluation.replay import summarize_policy_rows, trajectory_outcome
from murac.evaluation.split_selection import select_evaluation_records
from murac.model.lynx import LYNXConfig, LYNXProbe
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.training.lynx import joined_lynx_records, lynx_role


def conformal_exit_threshold(
    positive_scores: np.ndarray, *, confidence: float
) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if positive_scores.ndim != 1 or len(positive_scores) == 0:
        raise ValueError("positive calibration scores must be a non-empty vector")
    nonconformity = 1.0 - np.clip(positive_scores, 0.0, 1.0)
    rank = int(np.ceil((len(nonconformity) + 1) * confidence))
    rank = min(max(rank, 1), len(nonconformity))
    quantile = float(np.partition(nonconformity, rank - 1)[rank - 1])
    return 1.0 - quantile


def lynx_stop_index(scores: np.ndarray, *, threshold: float) -> int:
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("scores must be a non-empty vector")
    candidates = np.flatnonzero(scores >= threshold)
    return int(candidates[0]) if len(candidates) else len(scores) - 1


def evaluate_lynx(config: dict[str, Any]) -> dict[str, Any]:
    validation_ratio = float(config["validation_ratio"])
    records = joined_lynx_records(config)
    evaluation_split = str(config.get("evaluation_split", "validation"))
    if evaluation_split == "final_test":
        calibration_config = {
            **config,
            "trajectory_records": config["calibration_trajectory_records"],
            "feature_manifest": config["calibration_feature_manifest"],
        }
        calibration = [
            row
            for row in joined_lynx_records(calibration_config)
            if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio)
            == "calibration"
        ]
        evaluation = select_evaluation_records(
            records,
            evaluation_split=evaluation_split,
            validation_ratio=validation_ratio,
        )
    else:
        calibration = [
            row
            for row in records
            if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio)
            == "calibration"
        ]
        evaluation = [
            row
            for row in records
            if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio)
            == "evaluation"
        ]
    report = json.loads(Path(config["training_report"]).read_text(encoding="utf-8"))
    device = torch.device(str(config.get("device", "cpu")))
    model = LYNXProbe(LYNXConfig(**report["model_config"]))
    model.load_state_dict(load_file(config["weights"], device=str(device)))
    model.to(device).eval()

    scores: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for row in [*calibration, *evaluation]:
            with np.load(row["feature_file"]) as arrays:
                hidden = torch.from_numpy(arrays["hidden"].astype(np.float32))
            logits = model(hidden.unsqueeze(0).to(device))[0]
            scores[row["record_id"]] = torch.sigmoid(logits).cpu().numpy()
    positive_scores = np.asarray(
        [
            scores[row["record_id"]][index]
            for row in calibration
            for index, checkpoint in enumerate(row["checkpoints"])
            if checkpoint["stop_correct"]
        ]
    )
    if len(positive_scores) == 0:
        raise RuntimeError("LYNX calibration split contains no positive exits")
    thresholds = {
        f"{float(confidence):g}": conformal_exit_threshold(
            positive_scores, confidence=float(confidence)
        )
        for confidence in config["confidence"]
    }
    method_rows: dict[str, list[dict[str, Any]]] = {
        f"lynx-c{confidence}": [] for confidence in thresholds
    }
    prediction_rows = []
    for row in evaluation:
        trajectory = row["trajectory"]
        values = scores[row["record_id"]]
        for index, checkpoint in enumerate(row["checkpoints"]):
            prediction_rows.append(
                {
                    "item_id": row["item_id"],
                    "trajectory_seed": int(trajectory["seed"]),
                    "checkpoint_index": index,
                    "target": float(checkpoint["stop_correct"]),
                    "score": float(values[index]),
                }
            )
        for confidence, threshold in thresholds.items():
            method = f"lynx-c{confidence}"
            method_rows[method].append(
                trajectory_outcome(
                    trajectory,
                    stop_index=lynx_stop_index(values, threshold=threshold),
                    method=method,
                )
            )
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
        "method": report["method"],
        "deviation": report["deviation"],
        "code_commit": git_commit(),
        "evaluation_split": evaluation_split,
        "calibration_positive_count": len(positive_scores),
        "thresholds": thresholds,
        "prediction": summarize_binary_predictions(prediction_rows),
        "methods": {
            method: summarize_policy_rows(rows) for method, rows in method_rows.items()
        },
    }
    atomic_write_json(output_dir / "lynx_report.json", result)
    return result

"""Hindsight checkpoint labels and stopping for TERMINATOR adaptation."""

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
from murac.model.terminator import TerminatorConfig, TerminatorProbe
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.training.lynx import joined_lynx_records


def terminator_targets(checkpoints: list[dict[str, Any]]) -> np.ndarray:
    if not checkpoints:
        raise ValueError("checkpoints must not be empty")
    final_answer = checkpoints[-1].get("stop_answer")
    first = len(checkpoints) - 1
    if final_answer is not None:
        for index, checkpoint in enumerate(checkpoints):
            if checkpoint.get("stop_answer") == final_answer:
                first = index
                break
    targets = np.zeros(len(checkpoints), dtype=np.float32)
    targets[first:] = 1.0
    return targets


def terminator_stop_index(
    scores: np.ndarray, *, threshold: float = 0.7, window: int = 1
) -> int:
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("scores must be a non-empty vector")
    if window <= 0:
        raise ValueError("window must be positive")
    decisions = scores >= threshold
    for index in range(window - 1, len(scores)):
        if int(decisions[index - window + 1 : index + 1].sum()) > window / 2:
            return index
    return len(scores) - 1


def evaluate_terminator(config: dict[str, Any]) -> dict[str, Any]:
    validation_ratio = float(config["validation_ratio"])
    records = select_evaluation_records(
        joined_lynx_records(config),
        evaluation_split=str(config["evaluation_split"]),
        validation_ratio=validation_ratio,
    )
    report = json.loads(Path(config["training_report"]).read_text(encoding="utf-8"))
    device = torch.device(str(config.get("device", "cpu")))
    model = TerminatorProbe(TerminatorConfig(**report["model_config"]))
    model.load_state_dict(load_file(config["weights"], device=str(device)))
    model.to(device).eval()
    method_rows: dict[str, list[dict[str, Any]]] = {
        f"terminator-t{threshold:g}-w{window}": []
        for threshold in config["threshold"]
        for window in config["window"]
    }
    prediction_rows = []
    with torch.inference_mode():
        for row in records:
            with np.load(row["feature_file"]) as arrays:
                hidden = torch.from_numpy(arrays["hidden"].astype(np.float32))
            scores = torch.sigmoid(model(hidden.unsqueeze(0).to(device))[0]).cpu().numpy()
            targets = terminator_targets(row["checkpoints"])
            for index, (target, score) in enumerate(
                zip(targets, scores, strict=True)
            ):
                prediction_rows.append(
                    {
                        "item_id": row["item_id"],
                        "trajectory_seed": int(row["trajectory"]["seed"]),
                        "checkpoint_index": index,
                        "target": float(target),
                        "score": float(score),
                    }
                )
            for threshold in config["threshold"]:
                for window in config["window"]:
                    method = f"terminator-t{threshold:g}-w{window}"
                    method_rows[method].append(
                        trajectory_outcome(
                            row["trajectory"],
                            stop_index=terminator_stop_index(
                                scores,
                                threshold=float(threshold),
                                window=int(window),
                            ),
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
        "prediction": summarize_binary_predictions(prediction_rows),
        "methods": {
            method: summarize_policy_rows(rows) for method, rows in method_rows.items()
        },
    }
    atomic_write_json(output_dir / "terminator_report.json", result)
    return result

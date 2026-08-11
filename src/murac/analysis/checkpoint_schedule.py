"""Paired fixed-token versus semantic-boundary checkpoint audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from murac.evaluation.replay import summarize_policy_rows, trajectory_outcome
from murac.reproducibility import atomic_write_json, git_commit
from murac.statistics.paired import paired_item_bootstrap_difference


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def compare_checkpoint_schedules(config: dict[str, Any]) -> dict[str, Any]:
    fixed = {
        (str(row["item_id"]), int(row["seed"])): row
        for row in _read_jsonl(config["fixed_trajectory_records"])
    }
    semantic = {
        (str(row["item_id"]), int(row["seed"])): row
        for row in _read_jsonl(config["semantic_trajectory_records"])
    }
    if set(fixed) != set(semantic):
        raise ValueError("checkpoint schedules do not contain identical trajectories")
    checkpoint_counts = {
        (len(fixed[key]["checkpoints"]), len(semantic[key]["checkpoints"]))
        for key in fixed
    }
    if any(left != right for left, right in checkpoint_counts):
        raise ValueError("paired schedules have different checkpoint counts")
    maximum_checkpoints = max(left for left, _ in checkpoint_counts)
    checkpoints = {}
    for index in range(maximum_checkpoints):
        fixed_rows = []
        semantic_rows = []
        delays = []
        fallback = []
        for key in sorted(fixed):
            fixed_trajectory = fixed[key]
            semantic_trajectory = semantic[key]
            if index >= len(fixed_trajectory["checkpoints"]):
                continue
            fixed_rows.append(
                trajectory_outcome(
                    fixed_trajectory,
                    stop_index=index,
                    method=f"fixed-index-{index}",
                )
            )
            semantic_rows.append(
                trajectory_outcome(
                    semantic_trajectory,
                    stop_index=index,
                    method=f"semantic-index-{index}",
                )
            )
            fixed_checkpoint = fixed_trajectory["checkpoints"][index]
            semantic_checkpoint = semantic_trajectory["checkpoints"][index]
            delays.append(
                int(semantic_checkpoint["token_budget"])
                - int(fixed_checkpoint["token_budget"])
            )
            fallback.append(bool(semantic_checkpoint.get("boundary_fallback", False)))
        checkpoints[str(index)] = {
            "trajectory_count": len(fixed_rows),
            "mean_semantic_delay_tokens": float(np.mean(delays)),
            "semantic_delay_p95": float(np.quantile(delays, 0.95)),
            "semantic_fallback_rate": float(np.mean(fallback)),
            "fixed": summarize_policy_rows(fixed_rows),
            "semantic": summarize_policy_rows(semantic_rows),
            "semantic_minus_fixed": {
                metric: paired_item_bootstrap_difference(
                    semantic_rows, fixed_rows, metric
                )
                for metric in ("correct", "total_tokens", "negative_flip_incident")
            },
        }
    report = {
        "status": "ok",
        "design": (
            "Paired exact base trajectories and finalization protocol; only checkpoint "
            "placement differs. Semantic boundaries are selected causally after a "
            "minimum token budget."
        ),
        "code_commit": git_commit(),
        "trajectory_count": len(fixed),
        "checkpoints": checkpoints,
    }
    atomic_write_json(Path(config["output_file"]), report)
    return report

"""Trajectory decomposition for diagnosing adaptive-stopping regimes."""

from __future__ import annotations

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

from murac.reproducibility import atomic_write_json, git_commit
from murac.statistics.cluster_bootstrap import item_cluster_bootstrap

TRAJECTORY_TYPES = (
    "early_solved",
    "beneficial_thinking",
    "harmful_overthinking",
    "unsolved",
    "oscillating",
)


def classify_correctness_trajectory(correctness: list[bool]) -> str:
    if not correctness:
        raise ValueError("correctness trajectory must not be empty")
    flips = sum(left != right for left, right in pairwise(correctness))
    if correctness[0] and correctness[-1]:
        return "early_solved"
    if any(correctness) and not correctness[-1]:
        return "harmful_overthinking"
    if not any(correctness):
        return "unsolved"
    if not correctness[0] and correctness[-1] and flips <= 1:
        return "beneficial_thinking"
    return "oscillating"


def analyze_trajectory_structure(config: dict[str, Any]) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in Path(config["trajectory_records"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    classified = []
    for row in rows:
        correctness = [bool(value["stop_correct"]) for value in row["checkpoints"]]
        trajectory_type = classify_correctness_trajectory(correctness)
        classified.append(
            {
                "item_id": str(row["item_id"]),
                "trajectory_seed": int(row["seed"]),
                "trajectory_type": trajectory_type,
                "flip_count": sum(
                    left != right
                    for left, right in pairwise(correctness)
                ),
                "correctness": correctness,
            }
        )
    counts = Counter(row["trajectory_type"] for row in classified)

    def rate_interval(name: str) -> dict[str, float]:
        samples = [
            {
                "item_id": row["item_id"],
                "value": float(row["trajectory_type"] == name),
            }
            for row in classified
        ]

        def statistic(values: list[dict[str, Any]]) -> float:
            return sum(float(value["value"]) for value in values) / len(values)

        return item_cluster_bootstrap(samples, statistic)

    report = {
        "status": "ok",
        "code_commit": git_commit(),
        "trajectory_count": len(classified),
        "item_count": len({row["item_id"] for row in classified}),
        "definitions": {
            "early_solved": "first and final checkpoints are correct",
            "beneficial_thinking": "first wrong, final correct, at most one flip",
            "harmful_overthinking": "some checkpoint correct, final wrong",
            "unsolved": "no checkpoint is correct",
            "oscillating": "first wrong, final correct, more than one flip",
        },
        "counts": {name: counts[name] for name in TRAJECTORY_TYPES},
        "rates": {name: rate_interval(name) for name in TRAJECTORY_TYPES},
        "mean_flip_count": sum(row["flip_count"] for row in classified)
        / len(classified),
    }
    output_dir = Path(config["output_dir"])
    atomic_write_json(output_dir / "trajectory_structure_report.json", report)
    return report

"""Describe final-test Pareto geometry without changing frozen selections."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def is_true(value: str) -> bool:
    return value.strip().lower() == "true"


def nondominated(rows: list[dict[str, Any]]) -> set[int]:
    frontier: set[int] = set()
    for index, candidate in enumerate(rows):
        dominated = any(
            other_index != index
            and other["accuracy_value"] >= candidate["accuracy_value"]
            and other["tokens_value"] <= candidate["tokens_value"]
            and (
                other["accuracy_value"] > candidate["accuracy_value"]
                or other["tokens_value"] < candidate["tokens_value"]
            )
            for other_index, other in enumerate(rows)
        )
        if not dominated:
            frontier.add(index)
    return frontier


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    frontier = nondominated(rows)
    selected = [index for index, row in enumerate(rows) if is_true(row["selected"])]
    if len(selected) != 6:
        raise ValueError(f"expected six frozen selections, found {len(selected)}")
    accuracies = [row["accuracy_value"] for row in rows]
    tokens = [row["tokens_value"] for row in rows]
    return {
        "point_count": len(rows),
        "frontier_point_count": len(frontier),
        "accuracy_min": min(accuracies),
        "accuracy_max": max(accuracies),
        "accuracy_range_points": 100.0 * (max(accuracies) - min(accuracies)),
        "tokens_min": min(tokens),
        "tokens_max": max(tokens),
        "selected_count": len(selected),
        "selected_on_descriptive_final_test_frontier": sum(
            index in frontier for index in selected
        ),
        "selected_points": [
            {
                "method_family": rows[index]["method_family"],
                "method_id": rows[index]["method_id"],
                "accuracy": rows[index]["accuracy_value"],
                "mean_total_tokens": rows[index]["tokens_value"],
                "on_descriptive_final_test_frontier": index in frontier,
            }
            for index in selected
        ],
        "frontier_points": [
            {
                "method_family": rows[index]["method_family"],
                "method_id": rows[index]["method_id"],
                "selected": is_true(rows[index]["selected"]),
                "accuracy": rows[index]["accuracy_value"],
                "mean_total_tokens": rows[index]["tokens_value"],
            }
            for index in sorted(
                frontier,
                key=lambda item: (
                    rows[item]["tokens_value"],
                    -rows[item]["accuracy_value"],
                    rows[item]["method_id"],
                ),
            )
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 204:
        raise ValueError(f"expected 204 aggregate curve points, found {len(rows)}")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        normalized: dict[str, Any] = dict(row)
        normalized["accuracy_value"] = float(row["accuracy"])
        normalized["tokens_value"] = float(row["mean_total_tokens"])
        groups[(row["model_id"], row["dataset_id"])].append(normalized)
    if len(groups) != 6:
        raise ValueError(f"expected six model-dataset panels, found {len(groups)}")

    summaries: dict[str, Any] = {}
    for (model_id, dataset_id), group_rows in sorted(groups.items()):
        summaries[f"{model_id}/{dataset_id}"] = summarize_group(group_rows)
    report = {
        "status": "pass",
        "analysis_role": (
            "Post-hoc descriptive geometry of all archived final-test grid points; "
            "not a selection or retuning procedure"
        ),
        "selection_changed": False,
        "aggregate_point_count": len(rows),
        "panel_count": len(summaries),
        "panels": summaries,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

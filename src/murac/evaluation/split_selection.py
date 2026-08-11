"""Shared leakage-safe selection for development and frozen external evaluation."""

from __future__ import annotations

from typing import Any

from murac.training.dataset import controller_item_split


def select_evaluation_records(
    records: list[dict[str, Any]],
    *,
    evaluation_split: str,
    validation_ratio: float,
) -> list[dict[str, Any]]:
    """Select a hashed development split or validate and return a frozen final set."""

    if not records:
        raise ValueError("evaluation records must not be empty")
    if evaluation_split == "final_test":
        invalid = []
        for row in records:
            trajectory = row.get("trajectory", row)
            if str(trajectory.get("derived_split")) != "final_test":
                invalid.append(str(trajectory.get("item_id", "<missing>")))
        if invalid:
            raise ValueError(
                "final_test evaluation received non-final records: "
                f"{invalid[:3]}"
            )
        return records
    if evaluation_split not in {"train", "validation"}:
        raise ValueError("evaluation_split must be train, validation or final_test")
    return [
        row
        for row in records
        if controller_item_split(
            str(row.get("item_id") or row["trajectory"]["item_id"]),
            validation_ratio=validation_ratio,
        )
        == evaluation_split
    ]

"""Build a machine-readable AIME sparse-event exact-sensitivity report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

METRICS = (
    "accuracy",
    "negative_flip",
    "positive_flip",
    "premature_stop",
    "prevented_damage",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-source", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def parse_float(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite {key}: {row[key]!r}")
    return value


def build_records(source: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    aime = [row for row in rows if row["task"] == "AIME 2024--2025"]
    if len(aime) != 16:
        raise RuntimeError(f"expected 16 frozen AIME method rows, found {len(aime)}")

    records: list[dict[str, Any]] = []
    for row in aime:
        for metric in METRICS:
            prefix = f"{metric}_exact"
            event_count = int(row[f"{prefix}_event_count"])
            item_count = int(row[f"{prefix}_item_count"])
            lower = parse_float(row, f"{prefix}_lower")
            upper = parse_float(row, f"{prefix}_upper")
            confidence = parse_float(row, f"{prefix}_confidence_level")
            all_zero = event_count == 0
            records.append(
                {
                    "model": row["model"],
                    "dataset": row["task"],
                    "method_id": row["method"],
                    "method_display_name": row["display_method"],
                    "metric": metric,
                    "estimate_type": "item_any_event_exact_sensitivity",
                    "denominator_unit": row[f"{prefix}_denominator_unit"],
                    "item_count": item_count,
                    "trajectory_count": int(row["trajectories"]),
                    "observed_item_event_count": event_count,
                    "zero_event_count": event_count,
                    "all_zero_event_cell": all_zero,
                    "exact_method": row[f"{prefix}_method"],
                    "confidence_level": confidence,
                    "lower": lower,
                    "upper": upper,
                    "descriptive_only": False,
                    "trajectory_rate_estimate": parse_float(row, f"{metric}_estimate"),
                    "trajectory_rate_item_clustered_ci95_low": parse_float(
                        row, f"{metric}_lower"
                    ),
                    "trajectory_rate_item_clustered_ci95_high": parse_float(
                        row, f"{metric}_upper"
                    ),
                    "trajectory_interval_descriptive_only": True,
                    "population_bound_interpretation": (
                        "No event was observed among 60 independent items; the "
                        "two-sided 95% exact upper bound is nonzero and applies to "
                        "the probability of any event in either nested seed."
                        if all_zero
                        else "The exact interval applies to the item-level probability "
                        "of any event in either nested seed."
                    ),
                    "metric_defined": True,
                }
            )

    expected_zero_upper = 1.0 - (0.025 ** (1.0 / 60.0))
    zero_rows = [
        record
        for record in records
        if record["all_zero_event_cell"] and record["item_count"] == 60
    ]
    if not zero_rows:
        raise RuntimeError("no 0/60 AIME cells found for manual exact-bound check")
    for record in zero_rows:
        if not math.isclose(record["upper"], expected_zero_upper, abs_tol=1e-12):
            raise RuntimeError(
                f"0/60 exact upper mismatch for {record['method_id']} {record['metric']}"
            )

    report = {
        "status": "pass",
        "schema_version": "aime-sparse-exact-v1",
        "source_file": source.as_posix(),
        "source_sha256": sha256(source),
        "record_count": len(records),
        "frozen_method_count": len(aime),
        "metric_count": len(METRICS),
        "manual_check": {
            "case": "0 events in 60 independent items",
            "method": "two-sided Clopper--Pearson",
            "formula": "1 - (0.025)^(1/60)",
            "expected_upper": expected_zero_upper,
            "verified_record_count": len(zero_rows),
            "tolerance": 1e-12,
        },
        "estimand_note": (
            "Decoder seeds are nested repeated measurements. Exact sensitivity "
            "uses 60 items and the event any occurrence in either seed; trajectory "
            "percentile-bootstrap intervals are retained as descriptive summaries."
        ),
        "zero_event_count_definition": (
            "Required audit field storing the observed item-any-event count; it "
            "equals zero exactly when all_zero_event_cell is true."
        ),
        "records": records,
    }
    return records, report


def main() -> None:
    args = parse_args()
    records, report = build_records(args.table_source)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "records": report["record_count"],
                "manual_upper": report["manual_check"]["expected_upper"],
            },
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

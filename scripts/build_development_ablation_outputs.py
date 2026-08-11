"""Build source data and a supplementary table for all development ablations."""

from __future__ import annotations

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from murac.reproducibility import atomic_write_json, atomic_write_text
from murac.statistics.paired import paired_item_bootstrap_difference

BASE = Path("artifacts/corrective-v3/ablation-matrix-qwen3-8b")
ARCHITECTURE = Path("artifacts/architecture-ablation-v1")
ORDER = [
    ("full", "Full"),
    ("damage-head-off", "Damage head off"),
    ("damage-penalty-off", "Damage penalty off"),
    ("damage-both-off", "Head and penalty off"),
    ("no-history", "No GRU history"),
    ("scalars-only", "Scalars only"),
    ("hidden-only", "Hidden states only"),
    ("no-ranking", "No ranking loss"),
    ("no-calibration", "No calibration loss"),
    ("direct-policy", "Direct policy"),
    ("last-layer-only", "Last layer only"),
]


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected an object in {path}")
    return value


def _method_rows(path: Path) -> list[dict[str, Any]]:
    return [
        row
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
        if row["method"] == "murac-action-value"
    ]


def _one_decimal(value: float) -> str:
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def main() -> None:
    audit = _read(ARCHITECTURE / "architecture_ablation_audit.json")
    if audit.get("status") != "pass":
        raise ValueError("architecture ablation audit must pass before publication output")
    base = _read(BASE / "ablation_matrix_report.json")["variants"]
    last = _read(ARCHITECTURE / "ablation_matrix_report.json")["variants"]
    variants = {**base, **last}
    if set(variants) != {name for name, _ in ORDER}:
        raise ValueError("development ablation variant coverage mismatch")

    rows = []
    for name, label in ORDER:
        summary = variants[name]["evaluation"]
        rows.append(
            {
                "variant": label,
                "variant_id": name,
                "accuracy": summary["accuracy"]["estimate"],
                "total_tokens": summary["total_tokens"]["estimate"],
                "negative_flip_incident": summary["negative_flip_incident_rate"][
                    "estimate"
                ],
                "premature_stop_error": summary["premature_stop_error_rate"]["estimate"],
                "trajectory_count": summary["trajectory_count"],
                "item_count": summary["item_count"],
            }
        )
    source = Path("paper/source_data/table_development_ablation.csv")
    source.parent.mkdir(parents=True, exist_ok=True)
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    full_rows = _method_rows(BASE / "full/evaluation/policy_rows.jsonl")
    last_rows = _method_rows(
        ARCHITECTURE / "last-layer-only/evaluation/policy_rows.jsonl"
    )
    comparison = {
        "status": "descriptive-known-results-development-comparison",
        "left": "last-layer-only",
        "right": "full",
        "architecture_commit": audit["expected_commit"],
        "metrics": {
            metric: paired_item_bootstrap_difference(
                last_rows,
                full_rows,
                metric,
                resamples=10000,
                seed=20260805,
            )
            for metric in (
                "correct",
                "total_tokens",
                "negative_flip_incident",
                "premature_stop_error",
            )
        },
    }
    atomic_write_json(
        Path("paper/source_data/development_last_layer_comparison.json"), comparison
    )

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Known-results Qwen development diagnostics (40 items, two seeds).",
        r"Each row reuses the same split and training budget; operating points may differ.}",
        r"\label{tab:s-development-ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Variant & Accuracy (\%) & Generated-output tokens & Negative flip (\%) & "
        r"Premature error (\%) \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['variant']} & {_one_decimal(100 * row['accuracy'])} & "
            f"{_one_decimal(row['total_tokens'])} & "
            f"{_one_decimal(100 * row['negative_flip_incident'])} & "
            f"{_one_decimal(100 * row['premature_stop_error'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    atomic_write_text(Path("paper/tables/table_development_ablation.tex"), "\n".join(lines))
    print({"status": "ok", "rows": len(rows)})


if __name__ == "__main__":
    main()

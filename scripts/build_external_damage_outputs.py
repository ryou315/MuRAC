"""Build publication outputs for the audited external damage intervention."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from murac.reproducibility import atomic_write_json, atomic_write_text

ROOT = Path("artifacts/external-damage-v1")
MODELS = {
    "qwen3-8b": "Qwen3-8B",
    "deepseek-r1-distill-llama-8b": "DeepSeek-R1",
}
VARIANTS = [
    ("damage-full", "Full"),
    ("damage-head-off", "Head off"),
    ("damage-penalty-off", "Penalty off"),
    ("damage-both-off", "Both off"),
]


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected an object in {path}")
    return value


def main() -> None:
    audit = _read(ROOT / "external_damage_audit.json")
    if audit.get("status") != "pass":
        raise ValueError("external damage audit must pass before publication output")
    rows: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {
        "evaluation_commit": audit["expected_evaluation_commit"],
        "models": {},
    }
    for model, label in MODELS.items():
        for variant, variant_label in VARIANTS:
            report = _read(ROOT / model / variant / "replay_report.json")
            summary = report["methods"][variant]
            rows.append(
                {
                    "model": label,
                    "model_id": model,
                    "variant": variant_label,
                    "variant_id": variant,
                    "stop_margin": report["stop_margin"],
                    "accuracy": summary["accuracy"]["estimate"],
                    "total_tokens": summary["total_tokens"]["estimate"],
                    "negative_flip_incident": summary["negative_flip_incident_rate"][
                        "estimate"
                    ],
                    "premature_stop_error": summary["premature_stop_error_rate"][
                        "estimate"
                    ],
                    "prevented_full_budget_damage": summary[
                        "prevented_full_budget_damage_rate"
                    ]["estimate"],
                }
            )
        comparisons["models"][model] = _read(ROOT / model / "comparison.json")

    source = Path("paper/source_data/table_external_damage.csv")
    source.parent.mkdir(parents=True, exist_ok=True)
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    atomic_write_json(
        Path("paper/source_data/external_damage_comparisons.json"), comparisons
    )

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Separately frozen, known-results MATH-500 damage-head "
        r"$\times$ damage-penalty intervention at development-selected "
        r"operating points.}",
        r"\label{tab:s-external-damage}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Model & Variant & Margin & Accuracy (\%) & Generated-output tokens & "
        r"Negative flip (\%) & Premature error (\%) \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['model']} & {row['variant']} & {row['stop_margin']:.2f} & "
            f"{100 * row['accuracy']:.1f} & {row['total_tokens']:.1f} & "
            f"{100 * row['negative_flip_incident']:.1f} & "
            f"{100 * row['premature_stop_error']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"])
    atomic_write_text(
        Path("paper/tables/table_external_damage.tex"), "\n".join(lines) + "\n"
    )
    print(json.dumps({"status": "ok", "rows": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()

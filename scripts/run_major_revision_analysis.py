"""Assemble final artifacts and run the prespecified paired comparisons."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from murac.reproducibility import atomic_write_json, git_commit
from murac.statistics.comparison import compare_policy_family

DATASETS = ("math500", "aime-2024-2025", "gpqa-diamond")
MODELS = {
    "qwen3-8b": "terminator-t0.5-w1",
    "deepseek-r1-distill-llama-8b": "terminator-t0.9-w2",
}
BASELINE_FAMILIES = {
    "reforc": "reforc-c0.8",
    "lynx": "lynx-c0.8",
    "terminator": None,
    "conformal-thinking": "conformal-thinking-balanced",
    "learnstop": "learnstop-a0.15",
    "scalar-and-input": "lexical-repetition",
}
METRICS = (
    "correct",
    "total_tokens",
    "negative_flip_incident",
    "premature_stop_error",
)


def _copy(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _report_path(root: Path) -> Path:
    candidates = sorted(root.glob("*_report.json"))
    if len(candidates) != 1:
        raise RuntimeError(f"expected one report under {root}, found {candidates}")
    return candidates[0]


def _require_ok(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "ok":
        raise RuntimeError(f"non-ok artifact: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    for name in ("qwen", "deepseek"):
        _require_ok(args.final_root / f"final-replay-manifest-{name}.json")
        _require_ok(args.baseline_root / f"baseline-rerun-manifest-{name}.json")

    manifest: dict[str, Any] = {
        "status": "ok",
        "code_commit": git_commit(),
        "comparison_metrics": list(METRICS),
        "multiplicity": "Holm within each model-dataset-metric family",
        "cells": [],
        "damage": [],
    }
    for model, terminator_method in MODELS.items():
        selected_baselines = [
            "reforc-c0.8",
            "lynx-c0.8",
            terminator_method,
            "conformal-thinking-balanced",
            "learnstop-a0.15",
            "fixed-512",
            "lexical-repetition",
        ]
        for dataset in DATASETS:
            relative = f"{dataset}-{model}"
            output = args.output_root / relative
            primary = args.final_root / "evaluation" / relative / "murac-open-loop-v4"
            _require_ok(primary / "replay_report.json")
            policy_files = [primary / "policy_rows.jsonl"]
            _copy(
                primary / "policy_rows.jsonl",
                output / "murac-open-loop-v4" / "policy_rows.jsonl",
            )
            _copy(
                primary / "operating_curve_rows.jsonl",
                output / "murac-open-loop-v4" / "operating_curve_rows.jsonl",
            )
            _copy(
                primary / "replay_report.json",
                output / "murac-open-loop-v4" / "replay_report.json",
            )
            for family, fixed_method in BASELINE_FAMILIES.items():
                source = args.baseline_root / "evaluation" / relative / family
                _require_ok(_report_path(source))
                rows_name = (
                    "baseline_rows.jsonl" if family == "scalar-and-input" else "policy_rows.jsonl"
                )
                policy_files.append(source / rows_name)
                _copy(source / rows_name, output / family / rows_name)
                _copy(_report_path(source), output / family / _report_path(source).name)
                if fixed_method is None and family != "terminator":
                    raise AssertionError(family)

            comparison = compare_policy_family(
                {
                    "policy_files": [str(path) for path in policy_files],
                    "reference_method": "murac-open-loop-v4",
                    "baseline_methods": selected_baselines,
                    "metrics": list(METRICS),
                    "bootstrap_resamples": 10_000,
                    "bootstrap_seed": 20260804,
                    "output_file": str(output / "primary_comparison.json"),
                }
            )
            manifest["cells"].append(
                {
                    "dataset": dataset,
                    "model": model,
                    "reference": comparison["reference_method"],
                    "baselines": comparison["baseline_methods"],
                    "output_dir": str(output),
                }
            )

        damage_root = args.final_root / "damage-common-grid" / model
        reference_rows = (
            args.final_root
            / "evaluation"
            / f"math500-{model}"
            / "murac-open-loop-v4"
            / "policy_rows.jsonl"
        )
        variants = ("damage-head-off", "damage-penalty-off", "damage-both-off")
        comparison = compare_policy_family(
            {
                "policy_files": [
                    str(reference_rows),
                    *[str(damage_root / variant / "policy_rows.jsonl") for variant in variants],
                ],
                "reference_method": "murac-open-loop-v4",
                "baseline_methods": list(variants),
                "metrics": list(METRICS),
                "bootstrap_resamples": 10_000,
                "bootstrap_seed": 20260804,
                "output_file": str(args.output_root / f"damage-comparison-{model}.json"),
            }
        )
        manifest["damage"].append(
            {
                "model": model,
                "reference": comparison["reference_method"],
                "variants": comparison["baseline_methods"],
            }
        )

    atomic_write_json(args.output_root / "major_revision_analysis_manifest.json", manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

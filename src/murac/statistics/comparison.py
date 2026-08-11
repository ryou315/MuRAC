"""Frozen-family paired comparisons for policy replay outputs."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from murac.reproducibility import atomic_write_json, git_commit
from murac.statistics.paired import (
    exact_mcnemar_pvalue,
    holm_adjust,
    paired_item_bootstrap_difference,
    paired_wilcoxon_pvalue,
)


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_policy_methods(paths: list[str | Path]) -> dict[str, list[dict[str, Any]]]:
    methods: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    for path in paths:
        for row in _read_jsonl(path):
            method = str(row["method"])
            key = (method, str(row["item_id"]), int(row["trajectory_seed"]))
            if key in seen:
                raise ValueError(f"duplicate policy outcome for {key}")
            seen.add(key)
            methods[method].append(row)
    return dict(methods)


def _aligned_correctness(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> tuple[list[bool], list[bool]]:
    def keyed(rows: list[dict[str, Any]]) -> dict[tuple[str, int], bool]:
        return {
            (str(row["item_id"]), int(row["trajectory_seed"])): bool(row["correct"])
            for row in rows
        }

    left_values = keyed(left)
    right_values = keyed(right)
    if set(left_values) != set(right_values):
        raise ValueError("paired methods do not contain identical item/seed outcomes")
    keys = sorted(left_values)
    return (
        [left_values[key] for key in keys],
        [right_values[key] for key in keys],
    )


def compare_policy_family(config: dict[str, Any]) -> dict[str, Any]:
    """Compare one reference policy with a prespecified family of baselines."""

    methods = load_policy_methods(config["policy_files"])
    reference_name = str(config["reference_method"])
    baseline_names = [str(value) for value in config["baseline_methods"]]
    missing = [name for name in [reference_name, *baseline_names] if name not in methods]
    if missing:
        raise ValueError(f"policy methods are missing from inputs: {missing}")
    metrics = [str(value) for value in config["metrics"]]
    resamples = int(config.get("bootstrap_resamples", 10000))
    seed = int(config.get("bootstrap_seed", 20260804))
    reference = methods[reference_name]
    comparisons: dict[str, dict[str, Any]] = {}
    pvalue_families: dict[str, dict[str, float]] = {
        metric: {} for metric in metrics
    }
    mcnemar_values: dict[str, float] = {}
    for baseline_name in baseline_names:
        baseline = methods[baseline_name]
        metric_results = {}
        for metric in metrics:
            interval = paired_item_bootstrap_difference(
                reference,
                baseline,
                metric,
                resamples=resamples,
                seed=seed,
            )
            pvalue = paired_wilcoxon_pvalue(reference, baseline, metric)
            metric_results[metric] = {
                "reference_minus_baseline": interval,
                "item_level_wilcoxon_pvalue": pvalue,
            }
            pvalue_families[metric][baseline_name] = pvalue
        reference_correct, baseline_correct = _aligned_correctness(reference, baseline)
        mcnemar = exact_mcnemar_pvalue(reference_correct, baseline_correct)
        mcnemar_values[baseline_name] = mcnemar
        comparisons[baseline_name] = {
            "metrics": metric_results,
            "trajectory_level_exact_mcnemar_pvalue": mcnemar,
        }

    adjusted = {
        metric: holm_adjust(values) for metric, values in pvalue_families.items()
    }
    adjusted_mcnemar = holm_adjust(mcnemar_values)
    for baseline_name in baseline_names:
        comparisons[baseline_name]["trajectory_level_exact_mcnemar_holm"] = (
            adjusted_mcnemar[baseline_name]
        )
        for metric in metrics:
            comparisons[baseline_name]["metrics"][metric][
                "item_level_wilcoxon_holm"
            ] = adjusted[metric][baseline_name]

    result = {
        "status": "ok",
        "reference_method": reference_name,
        "baseline_methods": baseline_names,
        "difference_direction": "reference minus baseline",
        "primary_inference": (
            "Item-level paired bootstrap confidence intervals and item-aggregated "
            "Wilcoxon tests preserve seeds nested within items."
        ),
        "sensitivity_inference": (
            "Exact McNemar tests treat matched trajectory seeds as units and are "
            "reported only as a sensitivity analysis because seeds share items."
        ),
        "multiplicity": "Holm correction within each frozen metric family",
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "code_commit": git_commit(),
        "comparisons": comparisons,
    }
    atomic_write_json(Path(config["output_file"]), result)
    return result

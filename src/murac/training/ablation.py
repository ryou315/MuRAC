"""Prespecified controller ablation matrix runner."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from murac.evaluation.replay import evaluate_replay
from murac.reproducibility import atomic_write_json, git_commit
from murac.training.train import train_controller


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(
        os.path.expandvars(Path(path).read_text(encoding="utf-8"))
    )
    if not isinstance(value, dict):
        raise TypeError("ablation base configuration must be a mapping")
    return value


def run_controller_ablation_matrix(config: dict[str, Any]) -> dict[str, Any]:
    """Train and replay every frozen variant on one item-disjoint split."""

    base_training = _read_yaml(config["base_training_config"])
    base_evaluation = _read_yaml(config["base_evaluation_config"])
    output_dir = Path(config["output_dir"])
    results = {}
    names = [str(row["name"]) for row in config["variants"]]
    if len(names) != len(set(names)):
        raise ValueError("ablation variant names must be unique")
    for variant in config["variants"]:
        name = str(variant["name"])
        variant_dir = output_dir / name
        training_config = deep_merge(
            base_training, dict(variant.get("training_overrides", {}))
        )
        training_config["run_id"] = f"{base_training['run_id']}-{name}"
        training_config["output_dir"] = str(variant_dir / "training")
        atomic_write_json(variant_dir / "resolved_training_config.json", training_config)
        training_report = train_controller(training_config)

        evaluation_config = deep_merge(
            base_evaluation, dict(variant.get("evaluation_overrides", {}))
        )
        evaluation_config["run_id"] = f"{base_evaluation['run_id']}-{name}"
        evaluation_config["training_report"] = str(
            variant_dir / "training" / "training_report.json"
        )
        evaluation_config["controller_weights"] = str(
            variant_dir / "training" / "controller.safetensors"
        )
        evaluation_config["output_dir"] = str(variant_dir / "evaluation")
        atomic_write_json(
            variant_dir / "resolved_evaluation_config.json", evaluation_config
        )
        evaluation_report = evaluate_replay(evaluation_config)
        policy_source = str(evaluation_config.get("policy_source", "action_value"))
        method_name = (
            "murac-action-value"
            if policy_source == "action_value"
            else "murac-direct-policy"
        )
        results[name] = {
            "purpose": str(variant["purpose"]),
            "training": {
                "best_epoch": training_report["best_epoch"],
                "best_validation_loss": training_report["best_validation_loss"],
                "damage_positive_count": training_report["damage_positive_count"],
            },
            "evaluation": evaluation_report["methods"][method_name],
            "policy_source": policy_source,
        }
    report = {
        "status": "ok",
        "matrix_semantics": (
            "All variants reuse one frozen item split, trajectories, reliability labels, "
            "features, seed and epoch budget; only declared overrides differ."
        ),
        "code_commit": git_commit(),
        "variants": results,
    }
    atomic_write_json(output_dir / "ablation_matrix_report.json", report)
    return report

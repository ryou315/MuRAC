"""Rerun all shared-framework baselines affected by the major revision."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from murac.evaluation.baselines import evaluate_pilot_baselines
from murac.evaluation.conformal_thinking import evaluate_conformal_thinking
from murac.evaluation.learnstop import evaluate_learnstop
from murac.evaluation.lynx import evaluate_lynx
from murac.evaluation.reforc import evaluate_reforc
from murac.evaluation.terminator import evaluate_terminator
from murac.reproducibility import atomic_write_json
from murac.training.learnstop import train_learnstop

MODEL_SPECS = {
    "qwen": {
        "slug": "qwen3-8b",
        "config_suffix": "qwen",
        "device": "cuda:2",
    },
    "deepseek": {
        "slug": "deepseek-r1-distill-llama-8b",
        "config_suffix": "deepseek_llama",
        "device": "cuda:3",
    },
}

DATASET_CONFIG_NAMES = {
    "math500": "math500",
    "aime-2024-2025": "aime",
    "gpqa-diamond": "gpqa",
}

EVALUATORS: dict[str, tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = {
    "reforc": ("m4_reforc_final", evaluate_reforc),
    "lynx": ("m4_lynx_final", evaluate_lynx),
    "terminator": ("m4_terminator_final", evaluate_terminator),
    "conformal-thinking": (
        "m4_conformal_thinking_final",
        evaluate_conformal_thinking,
    ),
    "learnstop": ("m4_learnstop_final", evaluate_learnstop),
    "scalar-and-input": ("m4_baselines_final", evaluate_pilot_baselines),
}


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"configuration root must be a mapping: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODEL_SPECS), required=True)
    args = parser.parse_args()
    model = MODEL_SPECS[args.model]
    output_root = Path(os.environ["MURAC_OUTPUT_ROOT"])
    config_root = Path("configs/experiment/corrective_v3")

    learnstop_train_path = config_root / (
        f"m4_learnstop_train_minimal_{model['config_suffix']}_causal_v3.yaml"
    )
    learnstop_train = read_yaml(learnstop_train_path)
    learnstop_dir = output_root / "training" / str(model["slug"]) / "learnstop"
    learnstop_train.update(
        {
            "maximum_reasoning_tokens": 1024.0,
            "output_dir": str(learnstop_dir),
            "run_id": f"murac-major-revision-v4-learnstop-{model['slug']}",
        }
    )
    atomic_write_json(learnstop_dir / "resolved_config.json", learnstop_train)
    learnstop_report = train_learnstop(learnstop_train)

    manifest = {
        "status": "ok",
        "model": args.model,
        "learnstop_training_commit": learnstop_report["code_commit"],
        "runs": [],
    }
    for dataset, dataset_config_name in DATASET_CONFIG_NAMES.items():
        for method, (prefix, evaluator) in EVALUATORS.items():
            path = config_root / (
                f"{prefix}_{dataset_config_name}_{model['config_suffix']}_causal_v3.yaml"
            )
            config = read_yaml(path)
            output_dir = output_root / "evaluation" / f"{dataset}-{model['slug']}" / method
            config.update(
                {
                    "output_dir": str(output_dir),
                    "run_id": (f"murac-major-revision-v4-{method}-{dataset}-{model['slug']}"),
                    "device": str(model["device"]),
                    "fixed_budget_tokens": 1024.0,
                    "maximum_reasoning_tokens": 1024.0,
                    "cost_mode": "fixed_budget_normalized",
                }
            )
            if method == "learnstop":
                config["training_report"] = str(learnstop_dir / "training_report.json")
                config["weights"] = str(learnstop_dir / "learnstop_weights.json")
            atomic_write_json(output_dir / "resolved_config.json", config)
            report = evaluator(config)
            manifest["runs"].append(
                {
                    "dataset": dataset,
                    "method": method,
                    "output_dir": str(output_dir),
                    "code_commit": report["code_commit"],
                }
            )
    atomic_write_json(
        output_root / f"baseline-rerun-manifest-{args.model}.json",
        manifest,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

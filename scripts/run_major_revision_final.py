"""Run the frozen major-revision MuRAC and damage-grid final replays."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from murac.evaluation.replay import evaluate_replay
from murac.reproducibility import atomic_write_json

MARGINS = [
    -1.0,
    -0.5,
    -0.3,
    -0.2,
    -0.1,
    -0.05,
    0.0,
    0.02,
    0.05,
    0.1,
    0.2,
    0.3,
    0.5,
    0.75,
    1.0,
]

MODEL_SPECS = {
    "qwen": {
        "slug": "qwen3-8b",
        "development": "development-qwen",
        "margin": 0.0,
        "device": "cuda:0",
    },
    "deepseek": {
        "slug": "deepseek-r1-distill-llama-8b",
        "development": "development-deepseek",
        "margin": 0.5,
        "device": "cuda:1",
    },
}

DATASETS = ("math500", "aime-2024-2025", "gpqa-diamond")
DAMAGE_VARIANTS = ("damage-head-off", "damage-penalty-off", "damage-both-off")


def replay_config(
    *,
    model: dict[str, Any],
    dataset: str,
    variant: str,
    development_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    model_slug = str(model["slug"])
    development = development_root / str(model["development"]) / "damage-matrix"
    training = development / variant / "training"
    is_full = variant == "damage-full"
    method = "murac-open-loop-v4" if is_full else variant
    output_dir = (
        output_root / "evaluation" / f"{dataset}-{model_slug}" / method
        if is_full
        else output_root / "damage-common-grid" / model_slug / variant
    )
    return {
        "run_id": f"murac-major-revision-v4-{dataset}-{model_slug}-{method}",
        "trajectory_records": f"artifacts/final/{dataset}-{model_slug}/merged/m1_records.jsonl",
        "feature_manifest": (
            f"artifacts/corrective-v3/features/{dataset}-{model_slug}/feature_manifest.jsonl"
        ),
        "training_report": str(training / "training_report.json"),
        "controller_weights": str(training / "controller.safetensors"),
        "evaluation_split": "final_test",
        "validation_ratio": 0.2,
        "stop_margin": float(model["margin"]),
        "method_name": method,
        "calibration": {"enabled": False},
        "operating_curve": {"stop_margins": MARGINS},
        "fixed_budgets": [128, 256, 512, 1024] if is_full else [],
        "device": str(model["device"]),
        "output_dir": str(output_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODEL_SPECS), required=True)
    args = parser.parse_args()
    development_root = Path(os.environ["MURAC_DEVELOPMENT_ROOT"])
    output_root = Path(os.environ["MURAC_OUTPUT_ROOT"])
    model = MODEL_SPECS[args.model]
    configs = [
        replay_config(
            model=model,
            dataset=dataset,
            variant="damage-full",
            development_root=development_root,
            output_root=output_root,
        )
        for dataset in DATASETS
    ]
    configs.extend(
        replay_config(
            model=model,
            dataset="math500",
            variant=variant,
            development_root=development_root,
            output_root=output_root,
        )
        for variant in DAMAGE_VARIANTS
    )
    run_manifest = []
    for config in configs:
        output_dir = Path(config["output_dir"])
        atomic_write_json(output_dir / "resolved_config.json", config)
        report = evaluate_replay(config)
        run_manifest.append(
            {
                "run_id": config["run_id"],
                "output_dir": str(output_dir),
                "code_commit": report["code_commit"],
                "stop_margin": report["stop_margin"],
                "operating_curve_points": len(report["operating_curve"]),
            }
        )
    atomic_write_json(
        output_root / f"final-replay-manifest-{args.model}.json",
        {"status": "ok", "model": args.model, "runs": run_manifest},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Train or evaluate one frozen V6 horizon-adapted controller unit."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from murac.evaluation.replay import evaluate_replay
from murac.reproducibility import atomic_write_json, git_commit
from murac.training.train import train_controller

VARIANTS = {"murac-full", "murac-damage-disabled"}


def read_manifest(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("horizon manifest must be a mapping")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unit_root(output_root: Path, model: str, horizon: int, variant: str, seed: int) -> Path:
    return output_root / "controllers" / model / f"horizon-{horizon}" / variant / f"seed-{seed}"


def _validate_unit(
    manifest: dict[str, Any], model: str, horizon: int, variant: str, seed: int
) -> None:
    if model not in manifest["models"]:
        raise ValueError(f"model is not frozen: {model}")
    if horizon not in [int(value) for value in manifest["horizons"]]:
        raise ValueError(f"horizon is not frozen: {horizon}")
    if variant not in VARIANTS:
        raise ValueError(f"variant is not frozen: {variant}")
    if seed not in [int(value) for value in manifest["controller_training_seeds"]]:
        raise ValueError(f"training seed is not frozen: {seed}")


def _training_config(
    manifest: dict[str, Any],
    *,
    model: str,
    horizon: int,
    variant: str,
    seed: int,
    device: str,
    output_root: Path,
) -> dict[str, Any]:
    view = output_root / "views/development" / model / f"horizon-{horizon}"
    utility = copy.deepcopy(manifest["utility"])
    loss_weights = copy.deepcopy(manifest["loss_weights"])
    if variant == "murac-damage-disabled":
        utility["lambda_damage"] = 0.0
        loss_weights["damage"] = 0.0
    root = unit_root(output_root, model, horizon, variant, seed)
    return {
        "run_id": (f"{manifest['experiment_id']}-{model}-horizon-{horizon}-{variant}-seed-{seed}"),
        "trajectory_records": str(view / "trajectories/m1_records.jsonl"),
        "feature_manifest": str(view / "features/feature_manifest.jsonl"),
        "targets": {
            "mode": "empirical",
            "empirical_backup": "open_loop_surrogate",
            "reliability_records": str(view / "reliability/reliability_records.jsonl"),
        },
        "utility": utility,
        "controller": copy.deepcopy(manifest["controller"]),
        "loss_weights": loss_weights,
        "training": {
            **copy.deepcopy(manifest["training"]),
            "seed": seed,
            "device": device,
        },
        "output_dir": str(root / "training"),
    }


def _evaluation_config(
    manifest: dict[str, Any],
    *,
    model: str,
    horizon: int,
    variant: str,
    seed: int,
    device: str,
    output_root: Path,
) -> dict[str, Any]:
    root = unit_root(output_root, model, horizon, variant, seed)
    view = output_root / "views/final" / model / f"horizon-{horizon}"
    margin_report_path = (
        output_root / "margins" / model / f"horizon-{horizon}/common_margin_report.json"
    )
    margin_report = json.loads(margin_report_path.read_text(encoding="utf-8"))
    if margin_report.get("status") != "ok" or margin_report.get("test_outcomes_accessed"):
        raise RuntimeError("common margin is not a valid development-only selection")
    stop_margin = float(margin_report["selected"]["stop_margin"])
    return {
        "run_id": (
            f"{manifest['experiment_id']}-{model}-horizon-{horizon}-{variant}-seed-{seed}-final"
        ),
        "trajectory_records": str(view / "trajectories/m1_records.jsonl"),
        "feature_manifest": str(view / "features/feature_manifest.jsonl"),
        "training_report": str(root / "training/training_report.json"),
        "controller_weights": str(root / "training/controller.safetensors"),
        "evaluation_split": "final_test",
        "validation_ratio": float(manifest["training"]["validation_ratio"]),
        "stop_margin": stop_margin,
        "calibration": {"enabled": False},
        "operating_curve": {"stop_margins": [stop_margin]},
        "fixed_budgets": [
            int(value) for value in manifest["checkpoint_budgets"] if int(value) <= horizon
        ],
        "method_name": variant,
        "device": device,
        "output_dir": str(root / "evaluation"),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = args.manifest.resolve()
    manifest = read_manifest(manifest_path)
    _validate_unit(manifest, args.model, args.horizon, args.variant, args.seed)
    revision = git_commit(Path(__file__).resolve().parents[1])
    if revision.endswith("-dirty"):
        raise RuntimeError("horizon units require a clean committed source tree")
    output_root = args.output_root.resolve()
    root = unit_root(output_root, args.model, args.horizon, args.variant, args.seed)
    root.mkdir(parents=True, exist_ok=True)
    config = (
        _training_config(
            manifest,
            model=args.model,
            horizon=args.horizon,
            variant=args.variant,
            seed=args.seed,
            device=args.device,
            output_root=output_root,
        )
        if args.stage == "train"
        else _evaluation_config(
            manifest,
            model=args.model,
            horizon=args.horizon,
            variant=args.variant,
            seed=args.seed,
            device=args.device,
            output_root=output_root,
        )
    )
    config_path = root / f"resolved_{args.stage}_config.json"
    atomic_write_json(config_path, config)
    started = datetime.now(UTC).isoformat()
    report = train_controller(config) if args.stage == "train" else evaluate_replay(config)
    completed = {
        "status": "ok",
        "stage": args.stage,
        "model": args.model,
        "horizon": args.horizon,
        "variant": args.variant,
        "training_seed": args.seed,
        "device": args.device,
        "code_commit": revision,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "resolved_config": str(config_path),
        "resolved_config_sha256": sha256_file(config_path),
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "report_status": report.get("status"),
    }
    atomic_write_json(root / f"{args.stage.upper()}_COMPLETED.json", completed)
    return completed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("train", "evaluate"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--horizon", required=True, type=int)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    return parser


def main() -> int:
    completed = run(build_parser().parse_args())
    print(json.dumps(completed, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

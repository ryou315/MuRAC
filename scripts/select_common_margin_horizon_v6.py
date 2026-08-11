"""Select one common full/disabled STOP margin on development calibration items."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from murac.evaluation.oracle_damage import exact_margin_candidates, stop_continue_gaps
from murac.evaluation.replay import choose_stop_index, trajectory_outcome
from murac.model.controller import ControllerConfig, MuRACController
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.training.dataset import controller_item_role


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_controller(
    training_report: Path, weights: Path, device: torch.device
) -> tuple[MuRACController, np.ndarray, np.ndarray]:
    report = json.loads(training_report.read_text(encoding="utf-8"))
    model = MuRACController(ControllerConfig(**report["controller_config"])).to(device)
    model.load_state_dict(load_file(weights, device=str(device)))
    model.eval()
    return (
        model,
        np.asarray(report["normalizer"]["mean"], dtype=np.float32),
        np.asarray(report["normalizer"]["scale"], dtype=np.float32),
    )


def _score_controller(
    trajectories: list[dict[str, Any]],
    feature_map: dict[str, dict[str, Any]],
    *,
    training_report: Path,
    weights: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    model, normalizer_mean, normalizer_scale = _load_controller(training_report, weights, device)
    rows = []
    with torch.inference_mode():
        for trajectory in trajectories:
            record_id = f"{trajectory['item_id']}-seed{int(trajectory['seed'])}"
            feature = feature_map.get(record_id)
            if feature is None:
                raise ValueError(f"calibration trajectory lacks features: {record_id}")
            with np.load(feature["feature_file"]) as arrays:
                hidden = torch.from_numpy(arrays["hidden"].astype(np.float32)).unsqueeze(0)
                scalar_values = arrays["scalars"].astype(np.float32)
            scalars = torch.from_numpy(
                (scalar_values - normalizer_mean) / normalizer_scale
            ).unsqueeze(0)
            hidden = hidden.to(device)
            scalars = scalars.to(device)
            mask = torch.ones((1, hidden.shape[1]), dtype=torch.bool, device=device)
            values = model(hidden, scalars, checkpoint_mask=mask)["action_values"][0]
            action_values = values.detach().cpu().numpy()
            if action_values.shape[1] != 2:
                raise ValueError("horizon adaptation requires adjacent STOP/CONTINUE actions")
            action_mask = np.zeros_like(action_values, dtype=np.bool_)
            action_mask[:, 0] = True
            action_mask[:-1, 1] = True
            rows.append(
                {
                    "record_id": record_id,
                    "trajectory": trajectory,
                    "values": action_values,
                    "action_mask": action_mask,
                    "gaps": stop_continue_gaps(action_values, action_mask),
                }
            )
    return rows


def select_common_margin(
    scored: dict[str, list[dict[str, Any]]],
    *,
    lambda_cost: float,
    lambda_damage: float,
    fixed_budget_tokens: float,
) -> dict[str, Any]:
    """Maximize mean development utility over both controller variants."""

    if set(scored) != {"murac-full", "murac-damage-disabled"}:
        raise ValueError("common selection requires full and damage-disabled controllers")
    supports = {name: [str(row["record_id"]) for row in rows] for name, rows in scored.items()}
    if supports["murac-full"] != supports["murac-damage-disabled"]:
        raise ValueError("full and disabled calibration supports differ")
    candidates = exact_margin_candidates(
        np.concatenate([row["gaps"] for rows in scored.values() for row in rows])
    )
    summaries = []
    seen_signatures = set()
    for margin in candidates:
        outcomes = []
        signature = []
        for controller in ("murac-full", "murac-damage-disabled"):
            for row in scored[controller]:
                stop_index = choose_stop_index(
                    row["values"], row["action_mask"], stop_margin=float(margin)
                )
                signature.append(f"{controller}:{row['record_id']}:{stop_index}")
                outcome = trajectory_outcome(
                    row["trajectory"], stop_index=stop_index, method=controller
                )
                outcome["utility"] = (
                    float(outcome["correct"])
                    - lambda_cost * float(outcome["total_tokens"]) / float(fixed_budget_tokens)
                    - lambda_damage * float(outcome["negative_flip_incident"])
                )
                outcomes.append(outcome)
        signature_sha256 = hashlib.sha256("\n".join(signature).encode()).hexdigest()
        if signature_sha256 in seen_signatures:
            continue
        seen_signatures.add(signature_sha256)
        summaries.append(
            {
                "stop_margin": float(margin),
                "mean_utility": float(np.mean([row["utility"] for row in outcomes])),
                "accuracy": float(np.mean([row["correct"] for row in outcomes])),
                "mean_total_tokens": float(np.mean([row["total_tokens"] for row in outcomes])),
                "negative_flip_incident_rate": float(
                    np.mean([row["negative_flip_incident"] for row in outcomes])
                ),
                "combined_stop_signature_sha256": signature_sha256,
            }
        )
    selected = max(
        summaries,
        key=lambda row: (
            row["mean_utility"],
            row["accuracy"],
            -row["mean_total_tokens"],
            row["stop_margin"],
        ),
    )
    return {
        "selected": selected,
        "candidate_count_before_signature_collapse": int(len(candidates)),
        "candidate_count_after_signature_collapse": len(summaries),
        "candidates": summaries,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    trajectory_path = args.trajectory_records.resolve()
    feature_path = args.feature_manifest.resolve()
    output_dir = args.output_dir.resolve()
    trajectories = [
        row
        for row in read_jsonl(trajectory_path)
        if controller_item_role(str(row["item_id"]), validation_ratio=args.validation_ratio)
        == "calibration"
    ]
    if not trajectories:
        raise RuntimeError("development cohort contains no calibration trajectories")
    trajectories.sort(key=lambda row: (str(row["item_id"]), int(row["seed"])))
    feature_map = {str(row["record_id"]): row for row in read_jsonl(feature_path)}
    device = torch.device(args.device)
    inputs = {
        "murac-full": (args.full_training_report.resolve(), args.full_weights.resolve()),
        "murac-damage-disabled": (
            args.disabled_training_report.resolve(),
            args.disabled_weights.resolve(),
        ),
    }
    scored = {
        name: _score_controller(
            trajectories,
            feature_map,
            training_report=report,
            weights=weights,
            device=device,
        )
        for name, (report, weights) in inputs.items()
    }
    selection = select_common_margin(
        scored,
        lambda_cost=args.lambda_cost,
        lambda_damage=args.lambda_damage,
        fixed_budget_tokens=args.fixed_budget_tokens,
    )
    report = {
        "status": "ok",
        "code_commit": git_commit(),
        "selection_split": "development_calibration_only",
        "selection_scope": "joint_mean_across_full_and_damage_disabled_reference_seed",
        "test_outcomes_accessed": False,
        "calibration_item_count": len({row["item_id"] for row in trajectories}),
        "calibration_trajectory_count": len(trajectories),
        "lambda_cost": args.lambda_cost,
        "lambda_damage": args.lambda_damage,
        "cost_mode": "fixed_budget_normalized",
        "fixed_budget_tokens": args.fixed_budget_tokens,
        "tie_break": [
            "higher_mean_utility",
            "higher_accuracy",
            "lower_mean_total_tokens",
            "larger_stop_margin",
        ],
        "inputs": {
            "trajectory_records": str(trajectory_path),
            "trajectory_sha256": sha256_file(trajectory_path),
            "feature_manifest": str(feature_path),
            "feature_manifest_sha256": sha256_file(feature_path),
            **{
                f"{name}_{kind}_sha256": sha256_file(path)
                for name, paths in inputs.items()
                for kind, path in zip(("training_report", "weights"), paths, strict=True)
            },
        },
        **selection,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "common_margin_report.json", report)
    atomic_write_text(
        output_dir / "selected_margin.txt", f"{report['selected']['stop_margin']:.17g}\n"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-records", required=True, type=Path)
    parser.add_argument("--feature-manifest", required=True, type=Path)
    parser.add_argument("--full-training-report", required=True, type=Path)
    parser.add_argument("--full-weights", required=True, type=Path)
    parser.add_argument("--disabled-training-report", required=True, type=Path)
    parser.add_argument("--disabled-weights", required=True, type=Path)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--lambda-cost", type=float, default=0.8)
    parser.add_argument("--lambda-damage", type=float, default=0.5)
    parser.add_argument("--fixed-budget-tokens", type=float, default=1024.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main() -> int:
    result = run(build_parser().parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

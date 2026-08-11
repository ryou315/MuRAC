"""Export exact horizon-adapted controller curves without model generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from murac.evaluation.oracle_damage import stop_continue_gaps, stop_indices_from_gaps
from murac.evaluation.split_selection import select_evaluation_records
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from scripts.run_oracle_damage_replay_v6 import (
    action_mask,
    curve_rows,
    load_controller,
    point_row,
    read_json,
    read_jsonl,
    read_yaml,
    write_csv,
)

CONTROLLERS = ("murac-full", "murac-damage-disabled")
GAP_KEYS = {
    "murac-full": "full_gap",
    "murac-damage-disabled": "disabled_gap",
}


def _unit_root(root: Path, model: str, horizon: int, controller: str, seed: int) -> Path:
    return root / "controllers" / model / f"horizon-{horizon}" / controller / f"seed-{seed}"


def _validate_completed(unit: Path, expected_commit: str) -> dict[str, Any]:
    marker = unit / "EVALUATE_COMPLETED.json"
    value = read_json(marker)
    if (
        value.get("status") != "ok"
        or value.get("stage") != "evaluate"
        or value.get("report_status") != "ok"
        or value.get("code_commit") != expected_commit
    ):
        raise RuntimeError(f"horizon evaluation marker is not accepted: {marker}")
    return value


def _score_arrays(
    score_records: list[dict[str, Any]], expected_trajectories: int
) -> tuple[list[tuple[str, int]], dict[str, np.ndarray]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in score_records:
        key = (str(row["item_id"]), int(row["trajectory_seed"]))
        grouped.setdefault(key, []).append(row)
    keys = sorted(grouped)
    if len(keys) != expected_trajectories:
        raise RuntimeError("score export does not contain the frozen trajectory support")
    maximum_time = max(len(grouped[key]) for key in keys)
    lengths = np.asarray([len(grouped[key]) for key in keys], dtype=np.int64)
    correctness = np.zeros((len(keys), maximum_time), dtype=np.bool_)
    reasoning = np.zeros((len(keys), maximum_time), dtype=np.int64)
    finalization = np.zeros((len(keys), maximum_time), dtype=np.int64)
    gap_matrices = {
        key: np.full((len(keys), maximum_time), np.nan, dtype=np.float64)
        for key in GAP_KEYS.values()
    }
    for row_index, key in enumerate(keys):
        rows = sorted(grouped[key], key=lambda row: int(row["checkpoint_index"]))
        if [int(row["checkpoint_index"]) for row in rows] != list(range(len(rows))):
            raise RuntimeError("checkpoint score rows are not contiguous")
        for checkpoint_index, row in enumerate(rows):
            correctness[row_index, checkpoint_index] = bool(row["stop_correct"])
            reasoning[row_index, checkpoint_index] = int(row["token_budget"])
            finalization[row_index, checkpoint_index] = int(row["finalization_tokens"])
            for gap_key in gap_matrices:
                if row[gap_key] is not None:
                    gap_matrices[gap_key][row_index, checkpoint_index] = float(row[gap_key])
    prefix_correct = np.zeros_like(correctness)
    prefix_incorrect = np.zeros_like(correctness)
    for index in range(1, maximum_time):
        prefix_correct[:, index] = prefix_correct[:, index - 1] | correctness[:, index - 1]
        prefix_incorrect[:, index] = prefix_incorrect[:, index - 1] | ~correctness[:, index - 1]
    return keys, {
        "correctness": correctness,
        "reasoning_tokens": reasoning,
        "finalization_tokens": finalization,
        "lengths": lengths,
        "prefix_correct": prefix_correct,
        "prefix_incorrect": prefix_incorrect,
        **gap_matrices,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    protocol_path = args.protocol.resolve()
    protocol = read_yaml(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    if protocol_hash != args.protocol_sha256.lower():
        raise RuntimeError("horizon-frontier protocol hash mismatch")
    model = str(args.model)
    horizon = int(args.horizon)
    seed = int(args.seed)
    if model not in protocol["models"]:
        raise ValueError("model is outside the frozen horizon-frontier protocol")
    if horizon not in [int(value) for value in protocol["horizons"]]:
        raise ValueError("horizon is outside the frozen horizon-frontier protocol")
    if seed not in [int(value) for value in protocol["controller_training_seeds"]]:
        raise ValueError("seed is outside the frozen horizon-frontier protocol")

    repo_root = protocol_path.parents[3]
    horizon_protocol_path = repo_root / str(protocol["horizon_protocol"])
    horizon_protocol_hash = sha256_file(horizon_protocol_path)
    if horizon_protocol_hash != str(protocol["horizon_protocol_sha256"]):
        raise RuntimeError("frozen horizon protocol hash mismatch")
    horizon_root = args.horizon_root.resolve()
    orchestration_path = horizon_root / "orchestrator/orchestration_summary.json"
    orchestration = read_json(orchestration_path)
    if (
        orchestration.get("status") != "ok"
        or orchestration.get("manifest_sha256") != horizon_protocol_hash
        or orchestration.get("code_commit") != protocol["horizon_code_commit"]
    ):
        raise RuntimeError("formal horizon orchestration is not accepted")

    units = {
        controller: _unit_root(horizon_root, model, horizon, controller, seed)
        for controller in CONTROLLERS
    }
    markers = {
        controller: _validate_completed(unit, str(protocol["horizon_code_commit"]))
        for controller, unit in units.items()
    }
    configs = {
        controller: read_json(unit / "resolved_evaluate_config.json")
        for controller, unit in units.items()
    }
    for key in ("evaluation_split", "validation_ratio", "fixed_budgets", "stop_margin"):
        if configs[CONTROLLERS[0]].get(key) != configs[CONTROLLERS[1]].get(key):
            raise RuntimeError(f"full and disabled horizon inputs differ for {key}")
    if configs[CONTROLLERS[0]].get("evaluation_split") != "final_test":
        raise RuntimeError("horizon frontier requires the frozen final-test split")
    for key in ("trajectory_records", "feature_manifest"):
        left = Path(configs[CONTROLLERS[0]][key])
        right = Path(configs[CONTROLLERS[1]][key])
        if sha256_file(left) != sha256_file(right):
            raise RuntimeError(f"full and disabled horizon inputs differ by content for {key}")

    trajectories = select_evaluation_records(
        read_jsonl(Path(configs[CONTROLLERS[0]]["trajectory_records"])),
        evaluation_split="final_test",
        validation_ratio=float(configs[CONTROLLERS[0]]["validation_ratio"]),
    )
    if len(trajectories) != 1000 or len({str(row["item_id"]) for row in trajectories}) != 500:
        raise RuntimeError("horizon frontier does not use exactly 500 items and 1000 trajectories")
    features = read_jsonl(Path(configs[CONTROLLERS[0]]["feature_manifest"]))
    feature_map = {str(row["record_id"]): row for row in features}

    device = torch.device(args.device)
    loaded = {
        controller: load_controller(configs[controller], device) for controller in CONTROLLERS
    }
    input_paths: dict[str, Path] = {
        "frontier_protocol": protocol_path,
        "horizon_protocol": horizon_protocol_path,
        "horizon_orchestration": orchestration_path,
    }
    for controller, unit in units.items():
        input_paths[f"{controller}_evaluation_marker"] = unit / "EVALUATE_COMPLETED.json"
        input_paths[f"{controller}_evaluation_config"] = unit / "resolved_evaluate_config.json"
        input_paths[f"{controller}_training_report"] = loaded[controller][3]
        input_paths[f"{controller}_weights"] = loaded[controller][4]
    input_paths["trajectory_records"] = Path(configs[CONTROLLERS[0]]["trajectory_records"])
    input_paths["feature_manifest"] = Path(configs[CONTROLLERS[0]]["feature_manifest"])

    score_records = []
    with torch.inference_mode():
        for trajectory in trajectories:
            record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
            if record_id not in feature_map:
                raise RuntimeError(f"missing frozen horizon feature record: {record_id}")
            with np.load(feature_map[record_id]["feature_file"]) as values:
                hidden_values = values["hidden"].astype(np.float32)
                scalar_values = values["scalars"].astype(np.float32)
            hidden = torch.from_numpy(hidden_values).unsqueeze(0).to(device)
            checkpoint_mask = torch.ones(
                (1, hidden.shape[1]), dtype=torch.bool, device=device
            )
            gaps = {}
            for controller in CONTROLLERS:
                controller_model, mean, scale, _, _ = loaded[controller]
                scalars = torch.from_numpy((scalar_values - mean) / scale).unsqueeze(0)
                outputs = controller_model(
                    hidden, scalars.to(device), checkpoint_mask=checkpoint_mask
                )
                action_values = outputs["action_values"][0].cpu().numpy()
                mask = action_mask(len(trajectory["checkpoints"]))
                gaps[GAP_KEYS[controller]] = stop_continue_gaps(action_values, mask)
            for index, checkpoint in enumerate(trajectory["checkpoints"]):
                score_records.append(
                    {
                        "item_id": str(trajectory["item_id"]),
                        "trajectory_seed": int(trajectory["seed"]),
                        "checkpoint_index": index,
                        "token_budget": int(checkpoint["token_budget"]),
                        "finalization_tokens": int(checkpoint["finalization_tokens"]),
                        "stop_correct": bool(checkpoint["stop_correct"]),
                        "full_gap": (
                            None
                            if np.isnan(gaps["full_gap"][index])
                            else float(gaps["full_gap"][index])
                        ),
                        "disabled_gap": (
                            None
                            if np.isnan(gaps["disabled_gap"][index])
                            else float(gaps["disabled_gap"][index])
                        ),
                    }
                )

    keys, arrays = _score_arrays(score_records, expected_trajectories=1000)
    curve_output = []
    grid = [float(value) for value in protocol["operating_curve"]["frozen_grid_for_sensitivity"]]
    for controller, gap_key in GAP_KEYS.items():
        curve_output.extend(
            curve_rows(
                model=model,
                cohort=f"horizon-{horizon}",
                seed=seed,
                controller=controller,
                gaps=arrays[gap_key],
                lengths=arrays["lengths"],
                item_count=500,
                arrays=arrays,
                frozen_grid=grid,
            )
        )
        selected_margin = float(configs[controller]["stop_margin"])
        selected_indices = stop_indices_from_gaps(
            arrays[gap_key], arrays["lengths"], margin=selected_margin
        )
        curve_output.append(
            point_row(
                model=model,
                cohort=f"horizon-{horizon}",
                seed=seed,
                controller=controller,
                curve_kind="frozen_primary_margin",
                margin=selected_margin,
                indices=selected_indices,
                item_count=500,
                arrays=arrays,
            )
        )
    full_indices = arrays["lengths"] - 1
    curve_output.append(
        point_row(
            model=model,
            cohort=f"horizon-{horizon}",
            seed=seed,
            controller="fixed-full-budget",
            curve_kind="single_point",
            margin=None,
            indices=full_indices,
            item_count=500,
            arrays=arrays,
        )
    )

    output_dir = args.output_root.resolve() / model / f"horizon-{horizon}" / f"seed-{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / "checkpoint_scores.jsonl"
    point_path = output_dir / "operating_points.csv"
    atomic_write_text(
        score_path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in score_records),
    )
    write_csv(point_path, curve_output)
    input_hashes = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    output_hashes = {
        score_path.name: sha256_file(score_path),
        point_path.name: sha256_file(point_path),
    }
    seal_path = output_dir / "input_output_sha256.json"
    atomic_write_json(
        seal_path,
        {
            "status": "ok",
            "protocol_sha256": protocol_hash,
            "code_commit": git_commit(repo_root),
            "inputs": {
                name: {"path": str(input_paths[name]), "sha256": input_hashes[name]}
                for name in sorted(input_paths)
            },
            "outputs": output_hashes,
        },
    )
    report = {
        "status": "ok",
        "model": model,
        "horizon": horizon,
        "training_seed": seed,
        "item_count": 500,
        "trajectory_count": len(keys),
        "checkpoint_score_count": len(score_records),
        "exact_point_counts": {
            controller: sum(
                row["controller"] == controller
                and row["curve_kind"] == "exact_deterministic"
                for row in curve_output
            )
            for controller in CONTROLLERS
        },
        "protocol_sha256": protocol_hash,
        "horizon_protocol_sha256": horizon_protocol_hash,
        "horizon_orchestration_sha256": sha256_file(orchestration_path),
        "input_output_seal_sha256": sha256_file(seal_path),
        "base_model_generation_invoked": False,
        "restricted_content_exported": False,
        "markers": markers,
    }
    atomic_write_json(output_dir / "horizon_frontier_unit_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--horizon", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", required=True)
    parser.add_argument("--horizon-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    return parser


def main() -> int:
    result = run(build_parser().parse_args())
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

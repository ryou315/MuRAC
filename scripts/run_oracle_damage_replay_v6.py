"""Export score-level V6 oracle-damage diagnostics without base-model generation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from murac.evaluation.oracle_damage import (
    exact_margin_candidates,
    learned_plugin_action_values,
    oracle_adjusted_action_values,
    stop_continue_gaps,
    stop_indices_from_gaps,
)
from murac.evaluation.split_selection import select_evaluation_records
from murac.hashing import sha256_file
from murac.model.controller import ControllerConfig, MuRACController
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit

METHOD_PATHS = {
    "murac-full": "murac-full",
    "murac-damage-disabled": "murac-damage-disabled",
}
VARIANT_GAP_KEYS = {
    "murac-full": "full_gap",
    "murac-damage-disabled": "disabled_gap",
    "murac-oracle-damage": "oracle_gap",
    "murac-learned-damage-plugin": "plugin_gap",
}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def completed_attempt(unit_root: Path) -> Path:
    candidates = []
    for marker in sorted(unit_root.glob("attempt-*/COMPLETED.json")):
        report = read_json(marker)
        if report.get("status") == "ok":
            candidates.append(marker.parent)
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected one completed attempt under {unit_root}, found {len(candidates)}"
        )
    return candidates[0]


def evaluation_attempt(
    v5_root: Path,
    *,
    cohort: str,
    model: str,
    method: str,
    seed: int,
) -> Path:
    if method not in METHOD_PATHS:
        raise ValueError(f"unsupported archived method: {method}")
    if cohort == "math500":
        root = v5_root / "margin-stability" / model / method / f"seed-{seed}"
    elif cohort == "confirmation_corrected":
        root = (
            v5_root
            / "confirmation-replays-gold-corrected"
            / model
            / method
            / f"seed-{seed}"
        )
    else:
        raise ValueError(f"unsupported cohort: {cohort}")
    return completed_attempt(root)


def load_controller(
    evaluation_config: dict[str, Any], device: torch.device
) -> tuple[MuRACController, np.ndarray, np.ndarray, Path, Path]:
    report_path = Path(evaluation_config["training_report"])
    weight_path = Path(evaluation_config["controller_weights"])
    report = read_json(report_path)
    controller_config = ControllerConfig(**report["controller_config"])
    if controller_config.allow_long:
        raise RuntimeError("V6 adjacent oracle forbids an unregistered long action")
    model = MuRACController(controller_config).to(device)
    model.load_state_dict(load_file(weight_path, device=str(device)))
    model.eval()
    mean = np.asarray(report["normalizer"]["mean"], dtype=np.float32)
    scale = np.asarray(report["normalizer"]["scale"], dtype=np.float32)
    if np.any(scale <= 0.0) or not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise RuntimeError("controller normalizer is invalid")
    return model, mean, scale, report_path, weight_path


def action_mask(length: int) -> np.ndarray:
    mask = np.zeros((length, 2), dtype=np.bool_)
    mask[:, 0] = True
    if length > 1:
        mask[:-1, 1] = True
    return mask


def signature_sha256(indices: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(indices, dtype="<i2").tobytes()).hexdigest()


def summarize_indices(
    indices: np.ndarray,
    *,
    correctness: np.ndarray,
    reasoning_tokens: np.ndarray,
    finalization_tokens: np.ndarray,
    lengths: np.ndarray,
    prefix_correct: np.ndarray,
    prefix_incorrect: np.ndarray,
) -> dict[str, float | int]:
    rows = np.arange(len(indices))
    selected_correct = correctness[rows, indices]
    selected_reasoning = reasoning_tokens[rows, indices]
    selected_finalization = finalization_tokens[rows, indices]
    full_correct = correctness[rows, lengths - 1]
    negative = ~selected_correct & prefix_correct[rows, indices]
    positive = selected_correct & prefix_incorrect[rows, indices]
    premature = ~selected_correct & full_correct
    prevented = selected_correct & ~full_correct
    return {
        "trajectory_count": int(len(indices)),
        "accuracy": float(np.mean(selected_correct)),
        "mean_reasoning_tokens": float(np.mean(selected_reasoning)),
        "mean_finalization_tokens": float(np.mean(selected_finalization)),
        "mean_total_tokens": float(np.mean(selected_reasoning + selected_finalization)),
        "negative_flip_incident_rate": float(np.mean(negative)),
        "positive_flip_capture_rate": float(np.mean(positive)),
        "premature_stop_error_rate": float(np.mean(premature)),
        "prevented_full_budget_damage_rate": float(np.mean(prevented)),
    }


def point_row(
    *,
    model: str,
    cohort: str,
    seed: int,
    controller: str,
    curve_kind: str,
    margin: float | None,
    indices: np.ndarray,
    item_count: int,
    arrays: dict[str, np.ndarray],
) -> dict[str, Any]:
    return {
        "model": model,
        "cohort": cohort,
        "training_seed": seed,
        "controller": controller,
        "curve_kind": curve_kind,
        "margin": "" if margin is None else repr(float(margin)),
        "stop_signature_sha256": signature_sha256(indices),
        "item_count": item_count,
        **summarize_indices(
            indices,
            correctness=arrays["correctness"],
            reasoning_tokens=arrays["reasoning_tokens"],
            finalization_tokens=arrays["finalization_tokens"],
            lengths=arrays["lengths"],
            prefix_correct=arrays["prefix_correct"],
            prefix_incorrect=arrays["prefix_incorrect"],
        ),
    }


def curve_rows(
    *,
    model: str,
    cohort: str,
    seed: int,
    controller: str,
    gaps: np.ndarray,
    lengths: np.ndarray,
    item_count: int,
    arrays: dict[str, np.ndarray],
    frozen_grid: list[float],
) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for margin in exact_margin_candidates(gaps):
        indices = stop_indices_from_gaps(gaps, lengths, margin=float(margin))
        signature = signature_sha256(indices)
        if signature in seen:
            continue
        seen.add(signature)
        rows.append(
            point_row(
                model=model,
                cohort=cohort,
                seed=seed,
                controller=controller,
                curve_kind="exact_deterministic",
                margin=float(margin),
                indices=indices,
                item_count=item_count,
                arrays=arrays,
            )
        )
    for margin in frozen_grid:
        indices = stop_indices_from_gaps(gaps, lengths, margin=float(margin))
        rows.append(
            point_row(
                model=model,
                cohort=cohort,
                seed=seed,
                controller=controller,
                curve_kind="protocol_grid",
                margin=float(margin),
                indices=indices,
                item_count=item_count,
                arrays=arrays,
            )
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("CSV rows must not be empty")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buffer.getvalue())


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.torch_threads <= 0:
        raise ValueError("torch_threads must be positive")
    torch.set_num_threads(args.torch_threads)
    protocol_path = args.protocol.resolve()
    protocol = read_yaml(protocol_path)
    expected_protocol_hash = str(args.protocol_sha256).lower()
    observed_protocol_hash = sha256_file(protocol_path)
    if observed_protocol_hash != expected_protocol_hash:
        raise RuntimeError("oracle protocol hash does not match the frozen command-line gate")
    if args.model not in protocol["models"]:
        raise ValueError("model is outside the frozen protocol")
    if args.cohort not in protocol["cohorts"]:
        raise ValueError("cohort is outside the frozen protocol")
    if args.seed not in protocol["controller_training_seeds"]:
        raise ValueError("training seed is outside the frozen protocol")
    if float(protocol["oracle_definition"]["lambda_damage"]) != 0.5:
        raise RuntimeError("oracle damage coefficient changed from its frozen value")

    attempts = {
        method: evaluation_attempt(
            args.v5_root.resolve(),
            cohort=args.cohort,
            model=args.model,
            method=method,
            seed=args.seed,
        )
        for method in METHOD_PATHS
    }
    configs = {
        method: read_json(path / "resolved_evaluation_config.json")
        for method, path in attempts.items()
    }
    immutable_keys = ("evaluation_split", "validation_ratio", "fixed_budgets")
    for key in immutable_keys:
        if configs["murac-full"].get(key) != configs["murac-damage-disabled"].get(key):
            raise RuntimeError(f"full and disabled evaluation inputs differ for {key}")
    for key in ("trajectory_records", "feature_manifest"):
        full_path = Path(configs["murac-full"][key])
        disabled_path = Path(configs["murac-damage-disabled"][key])
        if sha256_file(full_path) != sha256_file(disabled_path):
            raise RuntimeError(
                f"full and disabled evaluation inputs differ by content for {key}"
            )
    if configs["murac-full"].get("evaluation_split") != "final_test":
        raise RuntimeError("V6 oracle requires the frozen final-test split")

    trajectories = select_evaluation_records(
        read_jsonl(Path(configs["murac-full"]["trajectory_records"])),
        evaluation_split="final_test",
        validation_ratio=float(configs["murac-full"]["validation_ratio"]),
    )
    features = read_jsonl(Path(configs["murac-full"]["feature_manifest"]))
    feature_map = {str(row["record_id"]): row for row in features}
    expected = protocol["cohorts"][args.cohort]
    item_count = len({str(row["item_id"]) for row in trajectories})
    if item_count != int(expected["expected_items_per_model"]):
        raise RuntimeError(
            f"expected {expected['expected_items_per_model']} items, found {item_count}"
        )
    if len(trajectories) != int(expected["expected_trajectories_per_model"]):
        raise RuntimeError(
            f"expected {expected['expected_trajectories_per_model']} trajectories, "
            f"found {len(trajectories)}"
        )
    if args.cohort == "confirmation_corrected" and any(
        not str(row["item_id"]).startswith("math-confirmation-") for row in trajectories
    ):
        raise RuntimeError("confirmation replay contains a non-corrected cohort identifier")

    device = torch.device(args.device)
    loaded = {
        method: load_controller(configs[method], device) for method in METHOD_PATHS
    }
    score_records = []
    input_paths: dict[str, Path] = {"protocol": protocol_path}
    for method, attempt in attempts.items():
        input_paths[f"{method}_completed"] = attempt / "COMPLETED.json"
        input_paths[f"{method}_evaluation_config"] = attempt / "resolved_evaluation_config.json"
        input_paths[f"{method}_training_report"] = loaded[method][3]
        input_paths[f"{method}_weights"] = loaded[method][4]
    for method in METHOD_PATHS:
        input_paths[f"{method}_trajectory_records"] = Path(
            configs[method]["trajectory_records"]
        )
        input_paths[f"{method}_feature_manifest"] = Path(
            configs[method]["feature_manifest"]
        )

    with torch.inference_mode():
        for trajectory in trajectories:
            record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
            if record_id not in feature_map:
                raise RuntimeError(f"missing frozen feature record: {record_id}")
            with np.load(feature_map[record_id]["feature_file"]) as values:
                hidden_values = values["hidden"].astype(np.float32)
                scalar_values = values["scalars"].astype(np.float32)
            hidden = torch.from_numpy(hidden_values).unsqueeze(0).to(device)
            checkpoint_mask = torch.ones(
                (1, hidden.shape[1]), dtype=torch.bool, device=device
            )
            outputs = {}
            for method in METHOD_PATHS:
                model, mean, scale, _, _ = loaded[method]
                scalars = torch.from_numpy((scalar_values - mean) / scale).unsqueeze(0).to(device)
                outputs[method] = model(hidden, scalars, checkpoint_mask=checkpoint_mask)
            full_values = outputs["murac-full"]["action_values"][0].cpu().numpy()
            disabled_values = outputs["murac-damage-disabled"]["action_values"][0].cpu().numpy()
            damage_probabilities = (
                torch.sigmoid(outputs["murac-full"]["damage_short_logits"])[0]
                .cpu()
                .numpy()
            )
            mask = action_mask(len(trajectory["checkpoints"]))
            correctness = [bool(row["stop_correct"]) for row in trajectory["checkpoints"]]
            oracle_values = oracle_adjusted_action_values(
                disabled_values,
                mask,
                correctness,
                lambda_damage=float(protocol["oracle_definition"]["lambda_damage"]),
            )
            plugin_values = learned_plugin_action_values(
                disabled_values,
                mask,
                damage_probabilities,
                lambda_damage=float(protocol["learned_plugin_definition"]["lambda_damage"]),
            )
            gaps = {
                "full_gap": stop_continue_gaps(full_values, mask),
                "disabled_gap": stop_continue_gaps(disabled_values, mask),
                "oracle_gap": stop_continue_gaps(oracle_values, mask),
                "plugin_gap": stop_continue_gaps(plugin_values, mask),
            }
            for index, checkpoint in enumerate(trajectory["checkpoints"]):
                computed_damage = (
                    bool(correctness[index] and not correctness[index + 1])
                    if index + 1 < len(correctness)
                    else None
                )
                recorded_damage = checkpoint.get("damage_short")
                if recorded_damage is not None and bool(recorded_damage) != computed_damage:
                    raise RuntimeError(
                        "frozen checkpoint damage label does not match its definition"
                    )
                score_records.append(
                    {
                        "item_id": str(trajectory["item_id"]),
                        "trajectory_seed": int(trajectory["seed"]),
                        "checkpoint_index": index,
                        "token_budget": int(checkpoint["token_budget"]),
                        "finalization_tokens": int(checkpoint["finalization_tokens"]),
                        "stop_correct": bool(checkpoint["stop_correct"]),
                        "full_budget_correct": bool(trajectory["checkpoints"][-1]["stop_correct"]),
                        "damage_short": computed_damage,
                        "action_continue_valid": bool(mask[index, 1]),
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
                        "oracle_gap": (
                            None
                            if np.isnan(gaps["oracle_gap"][index])
                            else float(gaps["oracle_gap"][index])
                        ),
                        "plugin_gap": (
                            None
                            if np.isnan(gaps["plugin_gap"][index])
                            else float(gaps["plugin_gap"][index])
                        ),
                        "full_damage_probability": float(damage_probabilities[index]),
                    }
                )

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in score_records:
        grouped.setdefault((row["item_id"], row["trajectory_seed"]), []).append(row)
    keys = sorted(grouped)
    if len(keys) != len(trajectories):
        raise RuntimeError("score export does not contain exactly one record per trajectory")
    maximum_time = max(len(grouped[key]) for key in keys)
    lengths = np.asarray([len(grouped[key]) for key in keys], dtype=np.int64)
    correctness = np.zeros((len(keys), maximum_time), dtype=np.bool_)
    reasoning_tokens = np.zeros((len(keys), maximum_time), dtype=np.int64)
    finalization_tokens = np.zeros((len(keys), maximum_time), dtype=np.int64)
    gap_matrices = {
        key: np.full((len(keys), maximum_time), np.nan, dtype=np.float64)
        for key in VARIANT_GAP_KEYS.values()
    }
    for row_index, key in enumerate(keys):
        rows = sorted(grouped[key], key=lambda row: row["checkpoint_index"])
        if [row["checkpoint_index"] for row in rows] != list(range(len(rows))):
            raise RuntimeError("checkpoint indices are not contiguous")
        for checkpoint_index, row in enumerate(rows):
            correctness[row_index, checkpoint_index] = row["stop_correct"]
            reasoning_tokens[row_index, checkpoint_index] = row["token_budget"]
            finalization_tokens[row_index, checkpoint_index] = row["finalization_tokens"]
            for gap_key in gap_matrices:
                if row[gap_key] is not None:
                    gap_matrices[gap_key][row_index, checkpoint_index] = float(row[gap_key])
    prefix_correct = np.zeros_like(correctness)
    prefix_incorrect = np.zeros_like(correctness)
    for index in range(1, maximum_time):
        prefix_correct[:, index] = prefix_correct[:, index - 1] | correctness[:, index - 1]
        prefix_incorrect[:, index] = prefix_incorrect[:, index - 1] | ~correctness[:, index - 1]
    arrays = {
        "correctness": correctness,
        "reasoning_tokens": reasoning_tokens,
        "finalization_tokens": finalization_tokens,
        "lengths": lengths,
        "prefix_correct": prefix_correct,
        "prefix_incorrect": prefix_incorrect,
    }

    curve_output = []
    grid = [float(value) for value in protocol["operating_curve"]["frozen_grid_for_sensitivity"]]
    for controller, gap_key in VARIANT_GAP_KEYS.items():
        curve_output.extend(
            curve_rows(
                model=args.model,
                cohort=args.cohort,
                seed=args.seed,
                controller=controller,
                gaps=gap_matrices[gap_key],
                lengths=lengths,
                item_count=item_count,
                arrays=arrays,
                frozen_grid=grid,
            )
        )
    fixed_indices = np.zeros(len(keys), dtype=np.int64)
    for row_index in range(len(keys)):
        available = np.flatnonzero(reasoning_tokens[row_index, : lengths[row_index]] <= 512)
        fixed_indices[row_index] = int(available[-1]) if len(available) else 0
    curve_output.append(
        point_row(
            model=args.model,
            cohort=args.cohort,
            seed=args.seed,
            controller="fixed-512",
            curve_kind="single_point",
            margin=None,
            indices=fixed_indices,
            item_count=item_count,
            arrays=arrays,
        )
    )

    invariant_margins = np.unique(
        np.concatenate(
            (
                exact_margin_candidates(gap_matrices["disabled_gap"]),
                exact_margin_candidates(gap_matrices["oracle_gap"]),
                np.asarray(grid, dtype=np.float64),
            )
        )
    )
    oracle_later = 0
    oracle_worse = 0
    trajectory_rows = np.arange(len(keys))
    for margin in invariant_margins:
        disabled_indices = stop_indices_from_gaps(
            gap_matrices["disabled_gap"], lengths, margin=float(margin)
        )
        oracle_indices = stop_indices_from_gaps(
            gap_matrices["oracle_gap"], lengths, margin=float(margin)
        )
        oracle_later += int(np.sum(oracle_indices > disabled_indices))
        oracle_worse += int(
            np.sum(
                correctness[trajectory_rows, oracle_indices]
                < correctness[trajectory_rows, disabled_indices]
            )
        )
    if oracle_later or oracle_worse:
        raise RuntimeError("oracle weak-dominance invariant failed")

    output_dir = args.output_root.resolve() / args.cohort / args.model / f"seed-{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = output_dir / "checkpoint_scores.jsonl"
    curve_path = output_dir / "operating_points.csv"
    score_text = "".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in score_records
    )
    atomic_write_text(score_path, score_text)
    write_csv(curve_path, curve_output)
    output_hashes = {
        score_path.name: sha256_file(score_path),
        curve_path.name: sha256_file(curve_path),
    }
    input_hashes = {name: sha256_file(path) for name, path in sorted(input_paths.items())}
    seal = {
        "status": "ok",
        "protocol_sha256": observed_protocol_hash,
        "code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "model": args.model,
        "cohort": args.cohort,
        "training_seed": args.seed,
        "inputs": {
            name: {"path": str(path), "sha256": input_hashes[name]}
            for name, path in sorted(input_paths.items())
        },
        "outputs": output_hashes,
    }
    seal_path = output_dir / "input_output_sha256.json"
    atomic_write_json(seal_path, seal)
    report = {
        "status": "ok",
        "analysis_role": protocol["analysis_role"],
        "model": args.model,
        "cohort": args.cohort,
        "training_seed": args.seed,
        "item_count": item_count,
        "trajectory_count": len(keys),
        "checkpoint_score_count": len(score_records),
        "operating_point_count": len(curve_output),
        "exact_point_counts": {
            controller: sum(
                row["controller"] == controller
                and row["curve_kind"] == "exact_deterministic"
                for row in curve_output
            )
            for controller in VARIANT_GAP_KEYS
        },
        "invariant_margin_count": len(invariant_margins),
        "oracle_later_violation_count": oracle_later,
        "oracle_correctness_violation_count": oracle_worse,
        "protocol_sha256": observed_protocol_hash,
        "input_output_seal_sha256": sha256_file(seal_path),
        "restricted_content_exported": False,
    }
    report_path = output_dir / "oracle_damage_report.json"
    atomic_write_json(report_path, report)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--v5-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    return parser


def main() -> int:
    run(build_parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

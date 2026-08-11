"""Fail-closed causal views of one long-horizon trajectory collection."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from murac.features.extract import SCALAR_FEATURE_NAMES, _atomic_save_npz
from murac.generation.reliability import audit_reliability_records
from murac.hashing import sha256_file, sha256_json
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _trajectory_identity(row: dict[str, Any]) -> str:
    return f"{row['item_id']}-seed{int(row['seed'])}"


def _truncate_checkpoints(
    row: dict[str, Any], maximum_reasoning_tokens: int
) -> list[dict[str, Any]]:
    source = list(row["checkpoints"])
    selected = [
        copy.deepcopy(point)
        for point in source
        if int(point["token_budget"]) <= maximum_reasoning_tokens
    ]
    if not selected:
        raise ValueError("horizon view removed every checkpoint")
    source_final_budget = int(source[-1]["token_budget"])
    view_final_budget = int(selected[-1]["token_budget"])
    natural_before_horizon = bool(row.get("trajectory_natural_termination")) and (
        source_final_budget <= maximum_reasoning_tokens
    )
    if view_final_budget != maximum_reasoning_tokens and not natural_before_horizon:
        raise ValueError(
            "a nonterminal source trajectory is missing the requested horizon checkpoint"
        )

    for index, point in enumerate(selected):
        point["checkpoint_index"] = index
    for index, point in enumerate(selected):
        short = selected[index + 1] if index + 1 < len(selected) else None
        long = selected[index + 2] if index + 2 < len(selected) else None
        point["short_correct"] = None if short is None else bool(short["stop_correct"])
        point["long_correct"] = None if long is None else bool(long["stop_correct"])
        point["damage_short"] = (
            None if short is None else bool(point["stop_correct"] and not short["stop_correct"])
        )
        point["damage_long"] = (
            None if long is None else bool(point["stop_correct"] and not long["stop_correct"])
        )
        point["repair_short"] = (
            None if short is None else bool(not point["stop_correct"] and short["stop_correct"])
        )
        point["repair_long"] = (
            None if long is None else bool(not point["stop_correct"] and long["stop_correct"])
        )
    return selected


def _derive_trajectories(
    source: list[dict[str, Any]],
    *,
    horizon: int,
    code_commit: str,
) -> list[dict[str, Any]]:
    output = []
    for source_row in source:
        checkpoints = _truncate_checkpoints(source_row, horizon)
        last_budget = int(checkpoints[-1]["token_budget"])
        row = copy.deepcopy(source_row)
        row["checkpoints"] = checkpoints
        row["trajectory_token_ids"] = list(source_row["trajectory_token_ids"][:last_budget])
        row.pop("trajectory_text", None)
        row.pop("trajectory_ms", None)
        row["trajectory_natural_termination"] = bool(
            source_row.get("trajectory_natural_termination")
            and int(source_row["checkpoints"][-1]["token_budget"]) <= horizon
        )
        row["horizon_view"] = {
            "maximum_reasoning_tokens": horizon,
            "source_record_sha256": sha256_json(source_row),
            "removed_future_trajectory_text": True,
            "code_commit": code_commit,
        }
        output.append(row)
    output.sort(key=lambda row: (str(row["item_id"]), int(row["seed"])))
    identities = [_trajectory_identity(row) for row in output]
    if len(identities) != len(set(identities)):
        raise ValueError("source trajectories contain duplicate item/seed identities")
    return output


def _derive_features(
    source_records: list[dict[str, Any]],
    *,
    trajectory_map: dict[str, dict[str, Any]],
    horizon: int,
    output_dir: Path,
    config_hash: str,
    source_manifest_hash: str,
    code_commit: str,
) -> list[dict[str, Any]]:
    length_index = SCALAR_FEATURE_NAMES.index("normalized_reasoning_length")
    remaining_index = SCALAR_FEATURE_NAMES.index("remaining_budget_fraction")
    array_dir = output_dir / "features/arrays"
    record_dir = output_dir / "features/records"
    output: list[dict[str, Any]] = []
    for source_record in sorted(source_records, key=lambda row: str(row["record_id"])):
        record_id = str(source_record["record_id"])
        if record_id not in trajectory_map:
            raise ValueError(f"feature record lacks a horizon-view trajectory: {record_id}")
        source_array = Path(source_record["feature_file"])
        source_array_hash = sha256_file(source_array)
        with np.load(source_array) as arrays:
            required = {"hidden", "scalars", "layer_indices", "token_budgets"}
            missing = required - set(arrays.files)
            if missing:
                raise ValueError(f"source feature array is missing: {sorted(missing)}")
            budgets = arrays["token_budgets"].astype(np.int64)
            keep = budgets <= horizon
            if not bool(np.any(keep)):
                raise ValueError("horizon view removed every feature checkpoint")
            if list(np.flatnonzero(keep)) != list(range(int(keep.sum()))):
                raise ValueError("feature budgets are not a causal prefix")
            hidden = arrays["hidden"][keep]
            scalars = arrays["scalars"][keep].astype(np.float32, copy=True)
            layer_indices = arrays["layer_indices"]
            budgets = budgets[keep]
        expected_budgets = [
            int(point["token_budget"]) for point in trajectory_map[record_id]["checkpoints"]
        ]
        if budgets.tolist() != expected_budgets:
            raise ValueError("trajectory and feature horizon checkpoints disagree")
        scalars[:, length_index] = budgets / float(horizon)
        scalars[:, remaining_index] = (horizon - budgets) / float(horizon)
        destination_array = array_dir / f"{record_id}.npz"
        _atomic_save_npz(
            destination_array,
            hidden=hidden,
            scalars=scalars,
            layer_indices=layer_indices,
            token_budgets=budgets,
        )
        checkpoints = [
            {**copy.deepcopy(point), "checkpoint_index": index}
            for index, point in enumerate(source_record["checkpoints"])
            if int(point["token_budget"]) <= horizon
        ]
        output_record = {
            **source_record,
            "feature_file": str(destination_array),
            "checkpoints": checkpoints,
            "source_feature_file": str(source_array),
            "source_feature_sha256": source_array_hash,
            "horizon_view_maximum_reasoning_tokens": horizon,
            "config_hash": config_hash,
            "input_hash": source_manifest_hash,
            "code_commit": code_commit,
        }
        atomic_write_json(record_dir / f"{record_id}.json", output_record)
        output.append(output_record)
    if set(row["record_id"] for row in output) != set(trajectory_map):
        raise ValueError("feature and trajectory horizon views are not one-to-one")
    return output


def _derive_reliability(
    source_records: list[dict[str, Any]],
    *,
    trajectory_map: dict[str, dict[str, Any]],
    horizon: int,
    trajectory_manifest_hash: str,
    config_hash: str,
    code_commit: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for source in source_records:
        record_id = f"{source['item_id']}-seed{int(source['trajectory_seed'])}"
        index = int(source["checkpoint_index"])
        if index in grouped[record_id]:
            raise ValueError("source reliability records contain duplicate prefixes")
        grouped[record_id][index] = source

    output = []
    for record_id, trajectory in sorted(trajectory_map.items()):
        time = len(trajectory["checkpoints"])
        expected = set(range(time - 1))
        available = grouped.get(record_id, {})
        if not expected.issubset(available):
            raise ValueError(f"reliability is incomplete for {record_id}")
        for index in sorted(expected):
            source = available[index]
            row = copy.deepcopy(source)
            future_count = time - index - 1
            rollouts = []
            for source_rollout in source["rollouts"]:
                future = [
                    copy.deepcopy(point)
                    for point in source_rollout["future_checkpoints"]
                    if int(point["token_budget"]) <= horizon
                ]
                if len(future) != future_count:
                    raise ValueError("reliability future path does not cover the view horizon")
                for offset, point in enumerate(future, start=index + 1):
                    point["checkpoint_index"] = offset
                rollouts.append(
                    {
                        "rollout_seed": int(source_rollout["rollout_seed"]),
                        "short": future[0],
                        "long": future[1] if len(future) > 1 else None,
                        "future_checkpoints": future,
                        "horizon_bounded_view": True,
                    }
                )
            checkpoints = trajectory["checkpoints"]
            row.update(
                {
                    "record_id": f"{record_id}-cp{index}",
                    "checkpoint_index": index,
                    "current_budget": int(checkpoints[index]["token_budget"]),
                    "current_correct": bool(checkpoints[index]["stop_correct"]),
                    "realized_short_correct": bool(checkpoints[index + 1]["stop_correct"]),
                    "realized_long_correct": (
                        bool(checkpoints[index + 2]["stop_correct"]) if index + 2 < time else None
                    ),
                    "rollouts": rollouts,
                    "input_hash": trajectory_manifest_hash,
                    "config_hash": config_hash,
                    "source_reliability_record_sha256": sha256_json(source),
                    "horizon_view_maximum_reasoning_tokens": horizon,
                    "code_commit": code_commit,
                }
            )
            output.append(row)
    audit_reliability_records(output)
    return output


def derive_horizon_view(config: dict[str, Any]) -> dict[str, Any]:
    """Derive one horizon without carrying any post-horizon state or labels."""

    horizon = int(config["maximum_reasoning_tokens"])
    if horizon <= 0:
        raise ValueError("maximum_reasoning_tokens must be positive")
    trajectory_path = Path(config["trajectory_records"])
    feature_path = Path(config["feature_manifest"])
    reliability_value = config.get("reliability_records")
    reliability_path = Path(reliability_value) if reliability_value else None
    output_dir = Path(config["output_dir"])
    code_commit = git_commit()
    config_hash = sha256_json(config)

    source_trajectories = _read_jsonl(trajectory_path)
    trajectories = _derive_trajectories(
        source_trajectories,
        horizon=horizon,
        code_commit=code_commit,
    )
    trajectory_output = output_dir / "trajectories/m1_records.jsonl"
    atomic_write_text(
        trajectory_output,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in trajectories),
    )
    trajectory_output_hash = sha256_file(trajectory_output)
    trajectory_map = {_trajectory_identity(row): row for row in trajectories}

    source_features = _read_jsonl(feature_path)
    features = _derive_features(
        source_features,
        trajectory_map=trajectory_map,
        horizon=horizon,
        output_dir=output_dir,
        config_hash=config_hash,
        source_manifest_hash=sha256_file(feature_path),
        code_commit=code_commit,
    )
    feature_output = output_dir / "features/feature_manifest.jsonl"
    atomic_write_text(
        feature_output,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in features),
    )

    reliability_output = None
    reliability_audit = None
    if reliability_path is not None:
        reliability = _derive_reliability(
            _read_jsonl(reliability_path),
            trajectory_map=trajectory_map,
            horizon=horizon,
            trajectory_manifest_hash=trajectory_output_hash,
            config_hash=config_hash,
            code_commit=code_commit,
        )
        reliability_output = output_dir / "reliability/reliability_records.jsonl"
        atomic_write_text(
            reliability_output,
            "".join(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in reliability
            ),
        )
        reliability_audit = audit_reliability_records(reliability)

    checkpoint_count = sum(len(row["checkpoints"]) for row in trajectories)
    summary = {
        "status": "ok",
        "code_commit": code_commit,
        "config_hash": config_hash,
        "maximum_reasoning_tokens": horizon,
        "trajectory_count": len(trajectories),
        "checkpoint_count": checkpoint_count,
        "source": {
            "trajectory_records": str(trajectory_path),
            "trajectory_sha256": sha256_file(trajectory_path),
            "feature_manifest": str(feature_path),
            "feature_manifest_sha256": sha256_file(feature_path),
            "reliability_records": str(reliability_path) if reliability_path else None,
            "reliability_sha256": (
                sha256_file(reliability_path) if reliability_path is not None else None
            ),
        },
        "outputs": {
            "trajectory_records": str(trajectory_output),
            "trajectory_sha256": trajectory_output_hash,
            "feature_manifest": str(feature_output),
            "feature_manifest_sha256": sha256_file(feature_output),
            "reliability_records": str(reliability_output) if reliability_output else None,
            "reliability_sha256": (
                sha256_file(reliability_output) if reliability_output is not None else None
            ),
        },
        "reliability_audit": reliability_audit,
        "future_information_removed": {
            "trajectory_tokens_after_horizon": True,
            "trajectory_text_after_horizon": True,
            "feature_rows_after_horizon": True,
            "reliability_paths_after_horizon": True,
        },
    }
    atomic_write_json(output_dir / "summary.json", summary)
    return summary

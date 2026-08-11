"""Trajectory-level controller dataset with item-disjoint splitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from murac.hashing import sha256_text
from murac.labels.training_targets import (
    build_empirical_clairvoyant_targets,
    build_empirical_open_loop_targets,
    build_realized_suffix_oracle_targets,
)


@dataclass(frozen=True)
class ScalarNormalizer:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.scale


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def controller_item_split(item_id: str, *, validation_ratio: float) -> str:
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between zero and one")
    unit = int(sha256_text(f"murac-controller-split-v1\0{item_id}")[:16], 16) / 16**16
    return "validation" if unit < validation_ratio else "train"


def controller_item_role(item_id: str, *, validation_ratio: float) -> str:
    """Four-way item role with a final evaluation set untouched by training."""

    if controller_item_split(item_id, validation_ratio=validation_ratio) == "validation":
        return "evaluation"
    unit = int(sha256_text(f"murac-policy-role-v2\0{item_id}")[:16], 16) / 16**16
    if unit < 0.15:
        return "calibration"
    if unit < 0.30:
        return "probe_validation"
    return "probe_train"


def fit_scalar_normalizer(feature_records: list[dict[str, Any]]) -> ScalarNormalizer:
    if not feature_records:
        raise ValueError("feature_records must not be empty")
    values = []
    for record in feature_records:
        with np.load(record["feature_file"]) as arrays:
            values.append(arrays["scalars"].astype(np.float64))
    stacked = np.concatenate(values, axis=0)
    mean = stacked.mean(axis=0)
    scale = stacked.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return ScalarNormalizer(mean=mean.astype(np.float32), scale=scale.astype(np.float32))


class ControllerTrajectoryDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        *,
        trajectory_records: list[dict[str, Any]],
        feature_records: list[dict[str, Any]],
        normalizer: ScalarNormalizer,
        lambda_cost: float,
        lambda_damage: float,
        controller_overhead_tokens: float,
        allow_long: bool,
        target_mode: str = "realized",
        empirical_backup: str = "open_loop_surrogate",
        cost_mode: str = "fixed_budget_normalized",
        fixed_budget_tokens: float = 1024.0,
        reliability_records: list[dict[str, Any]] | None = None,
    ) -> None:
        trajectory_map = {f"{row['item_id']}-seed{row['seed']}": row for row in trajectory_records}
        missing = [
            row["record_id"] for row in feature_records if row["record_id"] not in trajectory_map
        ]
        if missing:
            raise ValueError(f"feature records missing trajectories: {missing[:3]}")
        self.records = feature_records
        self.trajectory_map = trajectory_map
        self.normalizer = normalizer
        self.lambda_cost = lambda_cost
        self.lambda_damage = lambda_damage
        self.controller_overhead_tokens = controller_overhead_tokens
        self.allow_long = allow_long
        self.cost_mode = cost_mode
        self.fixed_budget_tokens = fixed_budget_tokens
        if target_mode not in {"realized", "empirical"}:
            raise ValueError("target_mode must be 'realized' or 'empirical'")
        self.target_mode = target_mode
        empirical_aliases = {
            "open_loop": "open_loop_surrogate",
            "open_loop_surrogate": "open_loop_surrogate",
            "clairvoyant": "clairvoyant_suffix_oracle",
            "clairvoyant_suffix_oracle": "clairvoyant_suffix_oracle",
        }
        if empirical_backup not in empirical_aliases:
            raise ValueError(
                "empirical_backup must be 'open_loop_surrogate' or 'clairvoyant_suffix_oracle'"
            )
        self.empirical_backup = empirical_aliases[empirical_backup]
        self.reliability_map: dict[str, list[dict[str, Any]]] = {}
        for row in reliability_records or []:
            record_id = f"{row['item_id']}-seed{row['trajectory_seed']}"
            self.reliability_map.setdefault(record_id, []).append(row)
        if target_mode == "empirical":
            missing_reliability = [
                row["record_id"]
                for row in feature_records
                if row["record_id"] not in self.reliability_map
                and len(self.trajectory_map[row["record_id"]]["checkpoints"]) > 1
            ]
            if missing_reliability:
                raise ValueError(
                    f"feature records missing reliability targets: {missing_reliability[:3]}"
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        feature_record = self.records[index]
        trajectory = self.trajectory_map[feature_record["record_id"]]
        with np.load(feature_record["feature_file"]) as arrays:
            hidden = arrays["hidden"].astype(np.float32)
            scalars = self.normalizer.transform(arrays["scalars"].astype(np.float32))
        target_arguments = {
            "lambda_cost": self.lambda_cost,
            "lambda_damage": self.lambda_damage,
            "controller_overhead_tokens": self.controller_overhead_tokens,
            "allow_long": self.allow_long,
            "cost_mode": self.cost_mode,
            "fixed_budget_tokens": self.fixed_budget_tokens,
        }
        if self.target_mode == "empirical":
            builder = (
                build_empirical_open_loop_targets
                if self.empirical_backup == "open_loop_surrogate"
                else build_empirical_clairvoyant_targets
            )
            targets = builder(
                trajectory["checkpoints"],
                self.reliability_map[feature_record["record_id"]],
                **target_arguments,
            )
        else:
            targets = build_realized_suffix_oracle_targets(
                trajectory["checkpoints"],
                **target_arguments,
            )
        return {
            "record_id": feature_record["record_id"],
            "item_id": trajectory["item_id"],
            "hidden": hidden,
            "scalars": scalars,
            **targets,
        }


def load_controller_splits(
    *,
    trajectory_path: str | Path,
    feature_manifest_path: str | Path,
    validation_ratio: float,
    lambda_cost: float,
    lambda_damage: float,
    controller_overhead_tokens: float,
    allow_long: bool,
    target_mode: str = "realized",
    empirical_backup: str = "open_loop_surrogate",
    cost_mode: str = "fixed_budget_normalized",
    fixed_budget_tokens: float = 1024.0,
    reliability_path: str | Path | None = None,
) -> tuple[ControllerTrajectoryDataset, ControllerTrajectoryDataset, ScalarNormalizer]:
    trajectories = _read_jsonl(trajectory_path)
    features = _read_jsonl(feature_manifest_path)
    reliability = _read_jsonl(reliability_path) if reliability_path is not None else None
    train_features = [
        row
        for row in features
        if controller_item_role(str(row["item_id"]), validation_ratio=validation_ratio)
        == "probe_train"
    ]
    validation_features = [
        row
        for row in features
        if controller_item_role(str(row["item_id"]), validation_ratio=validation_ratio)
        == "probe_validation"
    ]
    if not train_features or not validation_features:
        raise RuntimeError("controller split produced an empty train or validation set")
    normalizer = fit_scalar_normalizer(train_features)
    arguments = {
        "trajectory_records": trajectories,
        "normalizer": normalizer,
        "lambda_cost": lambda_cost,
        "lambda_damage": lambda_damage,
        "controller_overhead_tokens": controller_overhead_tokens,
        "allow_long": allow_long,
        "target_mode": target_mode,
        "empirical_backup": empirical_backup,
        "cost_mode": cost_mode,
        "fixed_budget_tokens": fixed_budget_tokens,
        "reliability_records": reliability,
    }
    return (
        ControllerTrajectoryDataset(feature_records=train_features, **arguments),
        ControllerTrajectoryDataset(feature_records=validation_features, **arguments),
        normalizer,
    )


def collate_controller_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("rows must not be empty")
    batch_size = len(rows)
    maximum_time = max(row["hidden"].shape[0] for row in rows)
    hidden_shape = rows[0]["hidden"].shape[1:]
    scalar_count = rows[0]["scalars"].shape[-1]
    action_count = rows[0]["action_utilities"].shape[-1]
    hidden = torch.zeros((batch_size, maximum_time, *hidden_shape), dtype=torch.float32)
    scalars = torch.zeros((batch_size, maximum_time, scalar_count), dtype=torch.float32)
    targets = {
        "p_now": torch.zeros(batch_size, maximum_time),
        "p_short": torch.zeros(batch_size, maximum_time),
        "p_long": torch.zeros(batch_size, maximum_time),
        "damage_short": torch.zeros(batch_size, maximum_time),
        "damage_long": torch.zeros(batch_size, maximum_time),
        "policy": torch.zeros(batch_size, maximum_time, dtype=torch.long),
        "action_utilities": torch.zeros(batch_size, maximum_time, action_count),
    }
    masks = {
        "checkpoint": torch.zeros(batch_size, maximum_time, dtype=torch.bool),
        "short": torch.zeros(batch_size, maximum_time, dtype=torch.bool),
        "long": torch.zeros(batch_size, maximum_time, dtype=torch.bool),
        "actions": torch.zeros(batch_size, maximum_time, action_count, dtype=torch.bool),
    }
    for batch_index, row in enumerate(rows):
        time = row["hidden"].shape[0]
        hidden[batch_index, :time] = torch.from_numpy(row["hidden"])
        scalars[batch_index, :time] = torch.from_numpy(row["scalars"])
        for name, target in targets.items():
            target[batch_index, :time] = torch.from_numpy(row[name])
        masks["checkpoint"][batch_index, :time] = torch.from_numpy(row["checkpoint_mask"])
        masks["short"][batch_index, :time] = torch.from_numpy(row["short_mask"])
        masks["long"][batch_index, :time] = torch.from_numpy(row["long_mask"])
        masks["actions"][batch_index, :time] = torch.from_numpy(row["action_mask"])
    return {
        "record_ids": [row["record_id"] for row in rows],
        "item_ids": [row["item_id"] for row in rows],
        "hidden": hidden,
        "scalars": scalars,
        "targets": targets,
        "masks": masks,
    }

"""Supervised training for the Re-FORC-compatible forecast baseline."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset

from murac.model.reforc import ReFORCConfig, ReFORCForecaster, beta_forecast_loss
from murac.reproducibility import atomic_write_json, git_commit, seed_everything
from murac.training.dataset import controller_item_role


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def empirical_reward_grid(
    checkpoints: list[dict[str, Any]],
    reliability_records: list[dict[str, Any]],
    *,
    horizon_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    time = len(checkpoints)
    if time > horizon_count:
        raise ValueError("trajectory has more checkpoints than the configured horizon grid")
    records = {int(row["checkpoint_index"]): row for row in reliability_records}
    if set(records) != set(range(time - 1)):
        raise ValueError("reliability records do not cover every actionable checkpoint")
    targets = np.zeros((time, horizon_count), dtype=np.float32)
    mask = np.zeros((time, horizon_count), dtype=np.bool_)
    for state_index in range(time):
        targets[state_index, state_index] = float(
            checkpoints[state_index]["stop_correct"]
        )
        mask[state_index, state_index] = True
        if state_index == time - 1:
            continue
        rollouts = records[state_index]["rollouts"]
        for horizon_index in range(state_index + 1, time):
            outcomes = []
            for rollout in rollouts:
                matches = [
                    row
                    for row in rollout["future_checkpoints"]
                    if int(row["checkpoint_index"]) == horizon_index
                ]
                if len(matches) != 1:
                    raise ValueError("future checkpoint horizon is missing or duplicated")
                outcomes.append(float(matches[0]["correct"]))
            targets[state_index, horizon_index] = float(np.mean(outcomes))
            mask[state_index, horizon_index] = True
    return targets, mask


class ReFORCDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        horizon_count: int,
    ) -> None:
        self.records = records
        self.horizon_count = horizon_count

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        with np.load(row["feature_file"]) as values:
            hidden = values["hidden"].astype(np.float32)
        targets, horizon_mask = empirical_reward_grid(
            row["checkpoints"],
            row["reliability"],
            horizon_count=self.horizon_count,
        )
        return {
            "record_id": row["record_id"],
            "item_id": row["item_id"],
            "hidden": hidden,
            "targets": targets,
            "horizon_mask": horizon_mask,
        }


def _collate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    maximum_time = max(len(row["hidden"]) for row in rows)
    horizon_count = rows[0]["targets"].shape[1]
    hidden_shape = rows[0]["hidden"].shape[1:]
    hidden = torch.zeros((len(rows), maximum_time, *hidden_shape))
    targets = torch.zeros((len(rows), maximum_time, horizon_count))
    horizon_mask = torch.zeros(
        (len(rows), maximum_time, horizon_count), dtype=torch.bool
    )
    for index, row in enumerate(rows):
        time = len(row["hidden"])
        hidden[index, :time] = torch.from_numpy(row["hidden"])
        targets[index, :time] = torch.from_numpy(row["targets"])
        horizon_mask[index, :time] = torch.from_numpy(row["horizon_mask"])
    return {"hidden": hidden, "targets": targets, "horizon_mask": horizon_mask}


def _atomic_save_weights(path: Path, state_dict: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".safetensors", dir=path.parent
    )
    os.close(descriptor)
    try:
        save_file(
            {
                name: value.detach().cpu().contiguous()
                for name, value in state_dict.items()
            },
            temporary,
        )
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _joined_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    trajectories = _read_jsonl(config["trajectory_records"])
    features = {row["record_id"]: row for row in _read_jsonl(config["feature_manifest"])}
    reliability: dict[str, list[dict[str, Any]]] = {}
    for row in _read_jsonl(config["reliability_records"]):
        record_id = f"{row['item_id']}-seed{row['trajectory_seed']}"
        reliability.setdefault(record_id, []).append(row)
    records = []
    for trajectory in trajectories:
        record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
        if record_id not in features or record_id not in reliability:
            raise ValueError(f"missing Re-FORC input for {record_id}")
        records.append(
            {
                "record_id": record_id,
                "item_id": trajectory["item_id"],
                "feature_file": features[record_id]["feature_file"],
                "checkpoints": trajectory["checkpoints"],
                "reliability": reliability[record_id],
            }
        )
    return records


def train_reforc(config: dict[str, Any]) -> dict[str, Any]:
    training = config["training"]
    seed = int(training["seed"])
    seed_everything(seed, deterministic=bool(training.get("deterministic", False)))
    records = _joined_records(config)
    validation_ratio = float(training["validation_ratio"])
    train_records = [
        row
        for row in records
        if controller_item_role(
            str(row["item_id"]), validation_ratio=validation_ratio
        )
        == "probe_train"
    ]
    validation_records = [
        row
        for row in records
        if controller_item_role(
            str(row["item_id"]), validation_ratio=validation_ratio
        )
        == "probe_validation"
    ]
    horizon_count = max(len(row["checkpoints"]) for row in records)
    train_dataset = ReFORCDataset(train_records, horizon_count=horizon_count)
    validation_dataset = ReFORCDataset(validation_records, horizon_count=horizon_count)
    first = train_dataset[0]
    model_config = ReFORCConfig(
        hidden_size=int(first["hidden"].shape[-1]),
        horizon_count=horizon_count,
        adapter_dim=int(config["forecaster"]["adapter_dim"]),
        dropout=float(config["forecaster"]["dropout"]),
    )
    device = torch.device(str(training["device"]))
    model = ReFORCForecaster(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        generator=generator,
        collate_fn=_collate,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        collate_fn=_collate,
    )
    output_dir = Path(config["output_dir"])
    best_loss = float("inf")
    best_epoch = -1
    history = []
    for epoch in range(int(training["epochs"])):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            hidden = batch["hidden"].to(device)
            targets = batch["targets"].to(device)
            mask = batch["horizon_mask"].to(device)
            output = model(hidden)
            loss = beta_forecast_loss(output["alpha"], output["beta"], targets, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["max_grad_norm"])
            )
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        validation_loss = _evaluate(model, validation_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "validation_loss": validation_loss,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            _atomic_save_weights(output_dir / "reforc.safetensors", model.state_dict())

    report = {
        "status": "ok",
        "method": "Re-FORC-compatible fixed-pooled baseline",
        "deviation": (
            "Uses the frozen deepest-layer last/mean/std features available to every "
            "method instead of the paper's trainable full-sequence attention pooling."
        ),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "train_trajectories": len(train_dataset),
        "validation_trajectories": len(validation_dataset),
        "model_config": model_config.__dict__,
        "history": history,
        "code_commit": git_commit(),
    }
    atomic_write_json(output_dir / "training_report.json", report)
    return report


def _evaluate(
    model: ReFORCForecaster, loader: DataLoader[Any], device: torch.device
) -> float:
    model.eval()
    losses = []
    with torch.inference_mode():
        for batch in loader:
            hidden = batch["hidden"].to(device)
            targets = batch["targets"].to(device)
            mask = batch["horizon_mask"].to(device)
            output = model(hidden)
            losses.append(
                float(
                    beta_forecast_loss(
                        output["alpha"], output["beta"], targets, mask
                    ).cpu()
                )
            )
    return float(np.mean(losses))

"""Probe training for the LYNX-compatible fixed-checkpoint baseline."""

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

from murac.model.lynx import LYNXConfig, LYNXProbe, weighted_probe_loss
from murac.reproducibility import atomic_write_json, git_commit, seed_everything
from murac.training.dataset import controller_item_role


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def lynx_role(item_id: str, *, validation_ratio: float) -> str:
    return controller_item_role(item_id, validation_ratio=validation_ratio)


def joined_lynx_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    trajectories = _read_jsonl(config["trajectory_records"])
    features = {row["record_id"]: row for row in _read_jsonl(config["feature_manifest"])}
    records = []
    for trajectory in trajectories:
        record_id = f"{trajectory['item_id']}-seed{trajectory['seed']}"
        if record_id not in features:
            raise ValueError(f"missing LYNX features for {record_id}")
        records.append(
            {
                "record_id": record_id,
                "item_id": trajectory["item_id"],
                "feature_file": features[record_id]["feature_file"],
                "checkpoints": trajectory["checkpoints"],
                "trajectory": trajectory,
            }
        )
    return records


class LYNXDataset(Dataset[dict[str, Any]]):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        with np.load(row["feature_file"]) as values:
            hidden = values["hidden"].astype(np.float32)
        targets = np.asarray(
            [float(value["stop_correct"]) for value in row["checkpoints"]],
            dtype=np.float32,
        )
        return {"hidden": hidden, "targets": targets}


def _collate(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    maximum_time = max(len(row["hidden"]) for row in rows)
    hidden_shape = rows[0]["hidden"].shape[1:]
    hidden = torch.zeros((len(rows), maximum_time, *hidden_shape))
    targets = torch.zeros((len(rows), maximum_time))
    mask = torch.zeros((len(rows), maximum_time), dtype=torch.bool)
    for index, row in enumerate(rows):
        time = len(row["hidden"])
        hidden[index, :time] = torch.from_numpy(row["hidden"])
        targets[index, :time] = torch.from_numpy(row["targets"])
        mask[index, :time] = True
    return {"hidden": hidden, "targets": targets, "mask": mask}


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


def train_lynx(config: dict[str, Any]) -> dict[str, Any]:
    training = config["training"]
    seed = int(training["seed"])
    seed_everything(seed, deterministic=bool(training.get("deterministic", False)))
    validation_ratio = float(training["validation_ratio"])
    records = joined_lynx_records(config)
    train_records = [
        row
        for row in records
        if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio)
        == "probe_train"
    ]
    validation_records = [
        row
        for row in records
        if lynx_role(str(row["item_id"]), validation_ratio=validation_ratio)
        == "probe_validation"
    ]
    calibration_count = sum(
        lynx_role(str(row["item_id"]), validation_ratio=validation_ratio)
        == "calibration"
        for row in records
    )
    train_dataset = LYNXDataset(train_records)
    validation_dataset = LYNXDataset(validation_records)
    first = train_dataset[0]
    model_config = LYNXConfig(
        hidden_size=int(first["hidden"].shape[-1]),
        probe_dim=int(config["probe"]["probe_dim"]),
        dropout=float(config["probe"]["dropout"]),
    )
    positives = sum(float(row["targets"].sum()) for row in train_dataset)
    total = sum(len(row["targets"]) for row in train_dataset)
    negatives = total - positives
    positive_weight = negatives / positives if positives else 1.0
    device = torch.device(str(training["device"]))
    model = LYNXProbe(model_config).to(device)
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
    best_loss = float("inf")
    best_epoch = -1
    history = []
    output_dir = Path(config["output_dir"])
    for epoch in range(int(training["epochs"])):
        model.train()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["hidden"].to(device))
            loss = weighted_probe_loss(
                logits,
                batch["targets"].to(device),
                batch["mask"].to(device),
                positive_weight=positive_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training["max_grad_norm"])
            )
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        validation_loss = _evaluate(
            model, validation_loader, device, positive_weight=positive_weight
        )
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
            _atomic_save_weights(output_dir / "lynx.safetensors", model.state_dict())
    report = {
        "status": "ok",
        "method": "LYNX-compatible fixed-checkpoint adaptation",
        "deviation": (
            "Uses the shared fixed token checkpoints rather than LYNX's native "
            "self-reflection cue tokens; a cue-token run remains required."
        ),
        "model_config": model_config.__dict__,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "probe_train_trajectories": len(train_dataset),
        "probe_validation_trajectories": len(validation_dataset),
        "calibration_trajectories": calibration_count,
        "positive_weight": positive_weight,
        "history": history,
        "code_commit": git_commit(),
    }
    atomic_write_json(output_dir / "training_report.json", report)
    return report


def _evaluate(
    model: LYNXProbe,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    positive_weight: float,
) -> float:
    model.eval()
    values = []
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["hidden"].to(device))
            values.append(
                float(
                    weighted_probe_loss(
                        logits,
                        batch["targets"].to(device),
                        batch["mask"].to(device),
                        positive_weight=positive_weight,
                    ).cpu()
                )
            )
    return float(np.mean(values))

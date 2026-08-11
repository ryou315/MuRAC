"""Deterministic supervised training for the open-loop-surrogate controller."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from torch.utils.data import DataLoader

from murac.model.controller import (
    ControllerConfig,
    MuRACController,
    detach_metrics,
    multitask_loss,
)
from murac.reproducibility import atomic_write_json, git_commit, seed_everything
from murac.training.dataset import collate_controller_batch, load_controller_splits


def _utility_settings(config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return preference settings, accepting one explicitly deprecated key."""
    if "utility" in config:
        return config["utility"], "utility"
    if "bellman" in config:
        # Legacy compatibility only for archived v2/v3 configs. New and primary
        # configurations must use ``utility`` because the training target is a
        # horizon-pooled open-loop surrogate, not a feedback Bellman target.
        return config["bellman"], "bellman_legacy_compatibility"
    raise KeyError("configuration requires a 'utility' preference section")


def _move_nested(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_nested(nested, device) for key, nested in value.items()}
    return value


def _damage_positive_weight(dataset: Any) -> tuple[float, float, float]:
    positives = 0.0
    negatives = 0.0
    for index in range(len(dataset)):
        row = dataset[index]
        mask = row["short_mask"]
        values = row["damage_short"][mask]
        positives += float(values.sum())
        negatives += float(len(values) - values.sum())
    return (negatives / positives if positives else 1.0), positives, negatives


def _atomic_save_weights(path: Path, state_dict: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".safetensors",
        dir=path.parent,
    )
    os.close(descriptor)
    try:
        cpu_state = {name: value.detach().cpu().contiguous() for name, value in state_dict.items()}
        save_file(cpu_state, temporary)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def train_controller(config: dict[str, Any]) -> dict[str, Any]:
    training = config["training"]
    utility, utility_namespace = _utility_settings(config)
    seed = int(training["seed"])
    seed_everything(seed, deterministic=bool(training.get("deterministic", False)))
    train_dataset, validation_dataset, normalizer = load_controller_splits(
        trajectory_path=config["trajectory_records"],
        feature_manifest_path=config["feature_manifest"],
        validation_ratio=float(training["validation_ratio"]),
        lambda_cost=float(utility["lambda_cost"]),
        lambda_damage=float(utility["lambda_damage"]),
        controller_overhead_tokens=float(utility["controller_overhead_tokens"]),
        allow_long=bool(config["controller"]["allow_long"]),
        target_mode=str(config.get("targets", {}).get("mode", "realized")),
        empirical_backup=str(
            config.get("targets", {}).get("empirical_backup", "open_loop_surrogate")
        ),
        cost_mode=str(utility.get("cost_mode", "fixed_budget_normalized")),
        fixed_budget_tokens=float(utility.get("fixed_budget_tokens", 1024.0)),
        reliability_path=config.get("targets", {}).get("reliability_records"),
    )
    first = train_dataset[0]
    controller_config = ControllerConfig(
        hidden_size=int(first["hidden"].shape[-1]),
        scalar_feature_count=int(first["scalars"].shape[-1]),
        layer_count=int(first["hidden"].shape[1]),
        controller_dim=int(config["controller"]["controller_dim"]),
        gru_hidden_size=int(config["controller"]["gru_hidden_size"]),
        gru_layers=int(config["controller"]["gru_layers"]),
        dropout=float(config["controller"]["dropout"]),
        allow_long=bool(config["controller"]["allow_long"]),
        use_gru=bool(config["controller"]["use_gru"]),
        use_hidden=bool(config["controller"].get("use_hidden", True)),
        use_scalars=bool(config["controller"].get("use_scalars", True)),
        layer_pooling=str(config["controller"].get("layer_pooling", "attention")),
    )
    device = torch.device(str(training["device"]))
    model = MuRACController(controller_config).to(device)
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
        collate_fn=collate_controller_batch,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        collate_fn=collate_controller_batch,
    )
    positive_weight, damage_positives, damage_negatives = _damage_positive_weight(train_dataset)
    loss_weights = {name: float(value) for name, value in config["loss_weights"].items()}
    output_dir = Path(config["output_dir"])
    history = []
    best_validation = float("inf")
    best_epoch = -1

    for epoch in range(int(training["epochs"])):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = _move_nested(batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                batch["hidden"],
                batch["scalars"],
                checkpoint_mask=batch["masks"]["checkpoint"],
            )
            losses = multitask_loss(
                outputs,
                batch["targets"],
                batch["masks"],
                weights=loss_weights,
                damage_positive_weight=positive_weight,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["max_grad_norm"]))
            optimizer.step()
            train_losses.append(detach_metrics(losses))
        validation = _evaluate(
            model,
            validation_loader,
            device=device,
            loss_weights=loss_weights,
            damage_positive_weight=positive_weight,
        )
        epoch_record = {
            "epoch": epoch,
            "train": _mean_loss_dicts(train_losses),
            "validation": validation,
        }
        history.append(epoch_record)
        if validation["loss_total"] < best_validation:
            best_validation = float(validation["loss_total"])
            best_epoch = epoch
            _atomic_save_weights(output_dir / "controller.safetensors", model.state_dict())
            atomic_write_json(
                output_dir / "best_checkpoint.json",
                {
                    "epoch": epoch,
                    "validation": validation,
                    "code_commit": git_commit(),
                },
            )

    report = {
        "status": "ok",
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation,
        "train_trajectories": len(train_dataset),
        "validation_trajectories": len(validation_dataset),
        "damage_positive_count": damage_positives,
        "damage_negative_count": damage_negatives,
        "damage_positive_weight": positive_weight,
        "target_mode": str(config.get("targets", {}).get("mode", "realized")),
        "empirical_backup": str(
            config.get("targets", {}).get("empirical_backup", "open_loop_surrogate")
        ),
        "target_semantics": (
            "horizon-pooled open-loop Monte Carlo surrogate"
            if str(config.get("targets", {}).get("empirical_backup", "open_loop_surrogate"))
            in {"open_loop", "open_loop_surrogate"}
            else "pathwise clairvoyant suffix-oracle diagnostic"
        ),
        "utility_configuration_namespace": utility_namespace,
        "legacy_bellman_config_used": utility_namespace == "bellman_legacy_compatibility",
        "cost_mode": str(utility.get("cost_mode", "fixed_budget_normalized")),
        "fixed_budget_tokens": float(utility.get("fixed_budget_tokens", 1024.0)),
        "lambda_cost": float(utility["lambda_cost"]),
        "lambda_damage": float(utility["lambda_damage"]),
        "controller_overhead_tokens": float(utility["controller_overhead_tokens"]),
        "controller_config": controller_config.__dict__,
        "normalizer": {
            "mean": normalizer.mean.tolist(),
            "scale": normalizer.scale.tolist(),
        },
        "history": history,
        "code_commit": git_commit(),
    }
    atomic_write_json(output_dir / "training_report.json", report)
    return report


def _mean_loss_dicts(rows: list[dict[str, float]]) -> dict[str, float]:
    return {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}


def _evaluate(
    model: MuRACController,
    loader: DataLoader[Any],
    *,
    device: torch.device,
    loss_weights: dict[str, float],
    damage_positive_weight: float,
) -> dict[str, float | None]:
    model.eval()
    losses = []
    action_targets = []
    action_predictions = []
    damage_targets = []
    damage_scores = []
    with torch.inference_mode():
        for batch in loader:
            batch = _move_nested(batch, device)
            outputs = model(
                batch["hidden"],
                batch["scalars"],
                checkpoint_mask=batch["masks"]["checkpoint"],
            )
            batch_losses = multitask_loss(
                outputs,
                batch["targets"],
                batch["masks"],
                weights=loss_weights,
                damage_positive_weight=damage_positive_weight,
            )
            losses.append(detach_metrics(batch_losses))
            checkpoint_mask = batch["masks"]["checkpoint"]
            action_targets.extend(batch["targets"]["policy"][checkpoint_mask].cpu().tolist())
            action_predictions.extend(
                outputs["action_values"].argmax(dim=-1)[checkpoint_mask].cpu().tolist()
            )
            short_mask = batch["masks"]["short"]
            damage_targets.extend(batch["targets"]["damage_short"][short_mask].cpu().tolist())
            damage_scores.extend(
                torch.sigmoid(outputs["damage_short_logits"])[short_mask].cpu().tolist()
            )
    means = _mean_loss_dicts(losses)
    binary_damage = all(value in {0.0, 1.0} for value in damage_targets)
    return {
        **{f"loss_{name}": value for name, value in means.items()},
        "action_balanced_accuracy": float(
            balanced_accuracy_score(action_targets, action_predictions)
        ),
        "damage_auprc": (
            float(average_precision_score(damage_targets, damage_scores))
            if binary_damage and len(set(damage_targets)) == 2
            else None
        ),
        "damage_brier": sum(
            (target - score) ** 2
            for target, score in zip(damage_targets, damage_scores, strict=True)
        )
        / len(damage_targets),
        "damage_prevalence": sum(damage_targets) / len(damage_targets),
    }

"""Multi-layer, history-aware checkpoint controller."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ControllerConfig:
    hidden_size: int
    scalar_feature_count: int
    layer_count: int = 4
    controller_dim: int = 256
    gru_hidden_size: int = 256
    gru_layers: int = 2
    dropout: float = 0.1
    allow_long: bool = False
    use_gru: bool = True
    use_hidden: bool = True
    use_scalars: bool = True
    layer_pooling: str = "attention"

    def __post_init__(self) -> None:
        if not self.use_hidden and not self.use_scalars:
            raise ValueError("at least one controller feature family must be enabled")
        if self.layer_pooling not in {"attention", "last"}:
            raise ValueError("layer_pooling must be 'attention' or 'last'")

    @property
    def action_count(self) -> int:
        return 3 if self.allow_long else 2


class LayerProjector(nn.Module):
    def __init__(self, input_size: int, output_size: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, output_size),
            nn.LayerNorm(output_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


class MuRACController(nn.Module):
    """Project relative layers, attend across them, then encode checkpoint history."""

    def __init__(self, config: ControllerConfig) -> None:
        super().__init__()
        self.config = config
        hidden_feature_size = config.hidden_size * 3
        self.layer_projectors = nn.ModuleList(
            LayerProjector(hidden_feature_size, config.controller_dim, config.dropout)
            for _ in range(config.layer_count)
        )
        self.layer_attention = nn.Linear(config.controller_dim, 1)
        self.scalar_projector = nn.Sequential(
            nn.Linear(config.scalar_feature_count, config.controller_dim),
            nn.LayerNorm(config.controller_dim),
            nn.GELU(),
        )
        self.checkpoint_fusion = nn.Sequential(
            nn.Linear(config.controller_dim * 2, config.controller_dim),
            nn.LayerNorm(config.controller_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        if config.use_gru:
            self.history = nn.GRU(
                input_size=config.controller_dim,
                hidden_size=config.gru_hidden_size,
                num_layers=config.gru_layers,
                dropout=config.dropout if config.gru_layers > 1 else 0.0,
                batch_first=True,
            )
            head_input = config.gru_hidden_size
        else:
            self.history = None
            head_input = config.controller_dim
        self.p_now = nn.Linear(head_input, 1)
        self.p_short = nn.Linear(head_input, 1)
        self.damage_short = nn.Linear(head_input, 1)
        self.policy = nn.Linear(head_input, config.action_count)
        self.action_value = nn.Linear(head_input, config.action_count)
        if config.allow_long:
            self.p_long: nn.Linear | None = nn.Linear(head_input, 1)
            self.damage_long: nn.Linear | None = nn.Linear(head_input, 1)
        else:
            self.p_long = None
            self.damage_long = None

    def forward(
        self,
        hidden: torch.Tensor,
        scalars: torch.Tensor,
        *,
        checkpoint_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Accept hidden `[B,T,L,3,H]` and scalars `[B,T,S]`."""

        if hidden.ndim != 5:
            raise ValueError("hidden must have shape [batch,time,layers,statistics,hidden]")
        if scalars.ndim != 3 or hidden.shape[:2] != scalars.shape[:2]:
            raise ValueError("scalars must have shape [batch,time,features]")
        if hidden.shape[2] != self.config.layer_count or hidden.shape[3] != 3:
            raise ValueError("hidden layer/statistic dimensions do not match controller config")
        projected = []
        for layer_index, projector in enumerate(self.layer_projectors):
            layer_value = hidden[:, :, layer_index].flatten(start_dim=-2)
            projected.append(projector(layer_value))
        layer_stack = torch.stack(projected, dim=2)
        if self.config.layer_pooling == "last":
            attention = torch.zeros_like(self.layer_attention(layer_stack).squeeze(-1))
            attention[..., -1] = 1.0
            hidden_fused = layer_stack[:, :, -1]
        else:
            attention = torch.softmax(self.layer_attention(layer_stack).squeeze(-1), dim=2)
            hidden_fused = (layer_stack * attention.unsqueeze(-1)).sum(dim=2)
        scalar_fused = self.scalar_projector(scalars)
        if not self.config.use_hidden:
            hidden_fused = torch.zeros_like(hidden_fused)
        if not self.config.use_scalars:
            scalar_fused = torch.zeros_like(scalar_fused)
        checkpoints = self.checkpoint_fusion(torch.cat((hidden_fused, scalar_fused), dim=-1))
        encoded = self.history(checkpoints)[0] if self.history is not None else checkpoints
        if checkpoint_mask is not None:
            encoded = encoded * checkpoint_mask.unsqueeze(-1).to(encoded.dtype)
        result = {
            "p_now_logits": self.p_now(encoded).squeeze(-1),
            "p_short_logits": self.p_short(encoded).squeeze(-1),
            "damage_short_logits": self.damage_short(encoded).squeeze(-1),
            "policy_logits": self.policy(encoded),
            "action_values": self.action_value(encoded),
            "layer_attention": attention,
            "checkpoint_encoding": encoded,
        }
        if self.p_long is not None and self.damage_long is not None:
            result["p_long_logits"] = self.p_long(encoded).squeeze(-1)
            result["damage_long_logits"] = self.damage_long(encoded).squeeze(-1)
        return result


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    denominator = weights.sum().clamp_min(1.0)
    return (values * weights).sum() / denominator


def _masked_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    positive_weight: float = 1.0,
) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets.to(logits.dtype),
        reduction="none",
        pos_weight=torch.as_tensor(positive_weight, device=logits.device, dtype=logits.dtype),
    )
    return masked_mean(loss, mask)


def pairwise_ranking_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    action_mask: torch.Tensor,
    checkpoint_mask: torch.Tensor,
    *,
    margin: float = 0.1,
) -> torch.Tensor:
    losses = []
    action_count = scores.shape[-1]
    for better in range(action_count):
        for worse in range(action_count):
            if better == worse:
                continue
            preferred = targets[..., better] > targets[..., worse]
            valid = (
                action_mask[..., better]
                & action_mask[..., worse]
                & checkpoint_mask
                & preferred
            )
            difference = scores[..., better] - scores[..., worse]
            losses.append(masked_mean(torch.relu(margin - difference), valid))
    return torch.stack(losses).mean() if losses else scores.sum() * 0.0


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    *,
    weights: dict[str, float],
    damage_positive_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    checkpoint_mask = masks["checkpoint"]
    correctness_terms = [
        _masked_bce(outputs["p_now_logits"], targets["p_now"], checkpoint_mask),
        _masked_bce(outputs["p_short_logits"], targets["p_short"], masks["short"]),
    ]
    damage_terms = [
        _masked_bce(
            outputs["damage_short_logits"],
            targets["damage_short"],
            masks["short"],
            positive_weight=damage_positive_weight,
        )
    ]
    if "p_long_logits" in outputs:
        correctness_terms.append(
            _masked_bce(outputs["p_long_logits"], targets["p_long"], masks["long"])
        )
        damage_terms.append(
            _masked_bce(
                outputs["damage_long_logits"],
                targets["damage_long"],
                masks["long"],
                positive_weight=damage_positive_weight,
            )
        )
    correctness = torch.stack(correctness_terms).mean()
    damage = torch.stack(damage_terms).mean()
    policy_raw = nn.functional.cross_entropy(
        outputs["policy_logits"].flatten(0, 1),
        targets["policy"].flatten(),
        reduction="none",
    ).view_as(checkpoint_mask)
    policy = masked_mean(policy_raw, checkpoint_mask)
    probabilities = torch.sigmoid(outputs["p_now_logits"])
    calibration = masked_mean((probabilities - targets["p_now"]) ** 2, checkpoint_mask)
    ranking = pairwise_ranking_loss(
        outputs["action_values"],
        targets["action_utilities"],
        masks["actions"],
        checkpoint_mask,
    )
    utility_squared_error = (outputs["action_values"] - targets["action_utilities"]) ** 2
    utility_mask = masks["actions"] & checkpoint_mask.unsqueeze(-1)
    utility = masked_mean(utility_squared_error, utility_mask)
    total = (
        weights["policy"] * policy
        + weights["utility"] * utility
        + weights["correctness"] * correctness
        + weights["damage"] * damage
        + weights["ranking"] * ranking
        + weights["calibration"] * calibration
    )
    return {
        "total": total,
        "policy": policy,
        "utility": utility,
        "correctness": correctness,
        "damage": damage,
        "ranking": ranking,
        "calibration": calibration,
    }


def detach_metrics(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: float(value.detach().cpu()) for name, value in losses.items()}

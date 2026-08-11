"""LYNX-compatible multi-layer correctness probe baseline."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LYNXConfig:
    hidden_size: int
    probe_dim: int = 256
    dropout: float = 0.1


class LYNXProbe(nn.Module):
    def __init__(self, config: LYNXConfig) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.Sequential(
            nn.Linear(config.hidden_size * 3, config.probe_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.probe_dim, 1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 5 or hidden.shape[2] < 3 or hidden.shape[3] != 3:
            raise ValueError("hidden must have shape [batch,time,layers,3,hidden]")
        selected = hidden[:, :, -3:, 0, :].flatten(start_dim=-2)
        return self.layers(selected).squeeze(-1)


def weighted_probe_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    positive_weight: float,
) -> torch.Tensor:
    raw = nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets.to(logits.dtype),
        pos_weight=torch.as_tensor(
            positive_weight, device=logits.device, dtype=logits.dtype
        ),
        reduction="none",
    )
    weights = mask.to(raw.dtype)
    return (raw * weights).sum() / weights.sum().clamp_min(1.0)


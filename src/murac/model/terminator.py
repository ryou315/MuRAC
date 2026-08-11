"""Checkpoint adaptation of the TERMINATOR single-layer sequence probe."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TerminatorConfig:
    hidden_size: int
    model_dim: int = 256
    attention_heads: int = 4
    dropout: float = 0.1


class TerminatorProbe(nn.Module):
    def __init__(self, config: TerminatorConfig) -> None:
        super().__init__()
        self.config = config
        self.projector = nn.Linear(config.hidden_size, config.model_dim)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=config.model_dim,
            nhead=config.attention_heads,
            dim_feedforward=config.model_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Linear(config.model_dim, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 5 or hidden.shape[3] != 3:
            raise ValueError("hidden must have shape [batch,time,layers,3,hidden]")
        values = self.projector(hidden[:, :, -1, 0, :])
        time = values.shape[1]
        causal_mask = torch.triu(
            torch.ones(time, time, dtype=torch.bool, device=values.device), diagonal=1
        )
        return self.head(self.encoder(values, src_mask=causal_mask)).squeeze(-1)


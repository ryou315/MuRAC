"""Re-FORC-compatible all-horizon reward forecaster baseline."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ReFORCConfig:
    hidden_size: int
    horizon_count: int
    adapter_dim: int = 256
    dropout: float = 0.1


class ReFORCForecaster(nn.Module):
    """Forecast Beta reward distributions at every absolute checkpoint horizon."""

    def __init__(self, config: ReFORCConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter = nn.Sequential(
            nn.Linear(config.hidden_size * 3, config.adapter_dim),
            nn.LayerNorm(config.adapter_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.head = nn.Linear(config.adapter_dim, config.horizon_count * 2)

    def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        if hidden.ndim != 5 or hidden.shape[-2] != 3:
            raise ValueError("hidden must have shape [batch,time,layers,3,hidden]")
        deepest_pooled = hidden[:, :, -1].flatten(start_dim=-2)
        raw = self.head(self.adapter(deepest_pooled))
        raw = raw.view(*raw.shape[:-1], self.config.horizon_count, 2)
        parameters = nn.functional.softplus(raw) + 1e-4
        alpha, beta = parameters.unbind(dim=-1)
        return {
            "alpha": alpha,
            "beta": beta,
            "mean": alpha / (alpha + beta),
        }


def beta_forecast_loss(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    if alpha.shape != beta.shape or alpha.shape != targets.shape or mask.shape != alpha.shape:
        raise ValueError("forecast tensors and mask must share one shape")
    clipped = targets.clamp(epsilon, 1.0 - epsilon)
    log_likelihood = torch.distributions.Beta(alpha, beta).log_prob(clipped)
    weights = mask.to(log_likelihood.dtype)
    return -(log_likelihood * weights).sum() / weights.sum().clamp_min(1.0)


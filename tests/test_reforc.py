import numpy as np
import torch

from murac.evaluation.reforc import reforc_stop_index
from murac.model.reforc import ReFORCConfig, ReFORCForecaster, beta_forecast_loss


def test_reforc_forecaster_shapes_and_loss() -> None:
    model = ReFORCForecaster(ReFORCConfig(hidden_size=8, horizon_count=4, adapter_dim=16))
    output = model(torch.randn(2, 3, 4, 3, 8))
    assert output["mean"].shape == (2, 3, 4)
    targets = torch.rand(2, 3, 4)
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    loss = beta_forecast_loss(output["alpha"], output["beta"], targets, mask)
    loss.backward()
    assert torch.isfinite(loss)


def test_reforc_gittins_rule_changes_with_cost() -> None:
    forecast = np.asarray(
        [
            [0.2, 0.5, 0.8],
            [0.0, 0.5, 0.8],
            [0.0, 0.0, 0.8],
        ]
    )
    budgets = np.asarray([128, 256, 512])
    assert reforc_stop_index(forecast, budgets, lambda_cost=0.0) == 2
    assert reforc_stop_index(forecast, budgets, lambda_cost=2.0, fixed_budget_tokens=512.0) == 0


def test_reforc_cost_scale_does_not_use_observed_last_checkpoint() -> None:
    forecast = np.asarray([[0.2, 0.5, 0.01], [0.0, 0.5, 0.01], [0.0, 0.0, 0.01]])
    short = reforc_stop_index(
        forecast,
        np.asarray([128, 256, 512]),
        lambda_cost=1.0,
        fixed_budget_tokens=1024.0,
    )
    long = reforc_stop_index(
        forecast,
        np.asarray([128, 256, 1024]),
        lambda_cost=1.0,
        fixed_budget_tokens=1024.0,
    )
    assert short == long == 1

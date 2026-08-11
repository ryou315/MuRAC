import pytest
import torch

from murac.model.controller import (
    ControllerConfig,
    MuRACController,
    multitask_loss,
)


def _synthetic_batch(allow_long: bool = False):
    batch, time, layers, hidden_size, scalars = 2, 4, 4, 8, 5
    hidden = torch.randn(batch, time, layers, 3, hidden_size)
    scalar_values = torch.randn(batch, time, scalars)
    checkpoint_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    short_mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
    long_mask = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    action_count = 3 if allow_long else 2
    targets = {
        "p_now": torch.randint(0, 2, (batch, time)).float(),
        "p_short": torch.randint(0, 2, (batch, time)).float(),
        "damage_short": torch.randint(0, 2, (batch, time)).float(),
        "policy": torch.zeros(batch, time, dtype=torch.long),
        "action_utilities": torch.randn(batch, time, action_count),
    }
    masks = {
        "checkpoint": checkpoint_mask,
        "short": short_mask,
        "actions": torch.ones(batch, time, action_count, dtype=torch.bool),
    }
    if allow_long:
        targets["p_long"] = torch.randint(0, 2, (batch, time)).float()
        targets["damage_long"] = torch.randint(0, 2, (batch, time)).float()
        masks["long"] = long_mask
    return hidden, scalar_values, checkpoint_mask, targets, masks


def test_controller_binary_shapes_and_loss() -> None:
    hidden, scalars, checkpoint_mask, targets, masks = _synthetic_batch()
    model = MuRACController(
        ControllerConfig(hidden_size=8, scalar_feature_count=5, controller_dim=16)
    )
    outputs = model(hidden, scalars, checkpoint_mask=checkpoint_mask)
    assert outputs["policy_logits"].shape == (2, 4, 2)
    assert outputs["layer_attention"].shape == (2, 4, 4)
    losses = multitask_loss(
        outputs,
        targets,
        masks,
        weights={
            "policy": 1.0,
            "utility": 1.0,
            "correctness": 1.0,
            "damage": 1.0,
            "ranking": 0.2,
            "calibration": 0.1,
        },
    )
    losses["total"].backward()
    assert torch.isfinite(losses["total"])


def test_controller_optional_long_heads() -> None:
    hidden, scalars, checkpoint_mask, targets, masks = _synthetic_batch(allow_long=True)
    model = MuRACController(
        ControllerConfig(
            hidden_size=8,
            scalar_feature_count=5,
            controller_dim=16,
            allow_long=True,
            use_gru=False,
        )
    )
    outputs = model(hidden, scalars, checkpoint_mask=checkpoint_mask)
    assert outputs["policy_logits"].shape[-1] == 3
    assert "p_long_logits" in outputs
    losses = multitask_loss(
        outputs,
        targets,
        masks,
        weights={
            "policy": 1.0,
            "utility": 1.0,
            "correctness": 1.0,
            "damage": 1.0,
            "ranking": 0.2,
            "calibration": 0.1,
        },
    )
    assert torch.isfinite(losses["total"])


def test_controller_rejects_empty_feature_ablation() -> None:
    with pytest.raises(ValueError, match="feature family"):
        ControllerConfig(
            hidden_size=8,
            scalar_feature_count=5,
            use_hidden=False,
            use_scalars=False,
        )


def test_last_layer_pooling_ignores_earlier_layers() -> None:
    hidden, scalars, checkpoint_mask, _, _ = _synthetic_batch()
    model = MuRACController(
        ControllerConfig(
            hidden_size=8,
            scalar_feature_count=5,
            controller_dim=16,
            dropout=0.0,
            layer_pooling="last",
        )
    ).eval()
    changed = hidden.clone()
    changed[:, :, :-1] += 1000.0
    with torch.inference_mode():
        original = model(hidden, scalars, checkpoint_mask=checkpoint_mask)
        perturbed = model(changed, scalars, checkpoint_mask=checkpoint_mask)
    torch.testing.assert_close(original["action_values"], perturbed["action_values"])
    assert torch.all(original["layer_attention"][..., :-1] == 0)
    assert torch.all(original["layer_attention"][..., -1] == 1)


def test_controller_rejects_unknown_layer_pooling() -> None:
    with pytest.raises(ValueError, match="layer_pooling"):
        ControllerConfig(
            hidden_size=8,
            scalar_feature_count=5,
            layer_pooling="middle",
        )

import numpy as np
import torch

from murac.evaluation.lynx import conformal_exit_threshold, lynx_stop_index
from murac.model.lynx import LYNXConfig, LYNXProbe, weighted_probe_loss


def test_lynx_probe_and_weighted_loss() -> None:
    model = LYNXProbe(LYNXConfig(hidden_size=8, probe_dim=16))
    logits = model(torch.randn(2, 4, 4, 3, 8))
    assert logits.shape == (2, 4)
    loss = weighted_probe_loss(
        logits,
        torch.randint(0, 2, (2, 4)).float(),
        torch.ones(2, 4, dtype=torch.bool),
        positive_weight=2.0,
    )
    loss.backward()
    assert torch.isfinite(loss)


def test_lynx_conformal_threshold_and_stopping() -> None:
    threshold = conformal_exit_threshold(
        np.asarray([0.7, 0.8, 0.9, 0.95]), confidence=0.75
    )
    assert 0.7 <= threshold <= 0.95
    assert lynx_stop_index(np.asarray([0.2, threshold, 0.99]), threshold=threshold) == 1

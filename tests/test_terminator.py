import numpy as np
import torch

from murac.evaluation.terminator import terminator_stop_index, terminator_targets
from murac.model.terminator import TerminatorConfig, TerminatorProbe


def test_terminator_probe_is_checkpoint_causal() -> None:
    model = TerminatorProbe(
        TerminatorConfig(hidden_size=8, model_dim=16, attention_heads=4, dropout=0.0)
    )
    model.eval()
    hidden = torch.randn(1, 4, 4, 3, 8)
    changed = hidden.clone()
    changed[:, 2:] += 10.0
    with torch.inference_mode():
        before = model(hidden)
        after = model(changed)
    assert torch.allclose(before[:, :2], after[:, :2], atol=1e-6)


def test_terminator_targets_first_final_answer_and_window() -> None:
    checkpoints = [
        {"stop_answer": "1"},
        {"stop_answer": "2"},
        {"stop_answer": "2"},
    ]
    assert terminator_targets(checkpoints).tolist() == [0.0, 1.0, 1.0]
    assert (
        terminator_stop_index(
            np.asarray([0.8, 0.6, 0.9]), threshold=0.7, window=2
        )
        == 2
    )

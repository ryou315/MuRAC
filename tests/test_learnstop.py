import numpy as np

from murac.evaluation.learnstop import (
    calibrate_lost_correct_risk,
    learnstop_stop_index,
)
from murac.training.learnstop import score_learnstop


def test_learnstop_scoring_and_first_exit() -> None:
    weights = {
        "mean": [0.0, 0.0],
        "scale": [1.0, 1.0],
        "coefficient": [1.0, -1.0],
        "intercept": 0.0,
    }
    scores = score_learnstop(np.asarray([[0.0, 0.0], [2.0, 0.0]]), weights)
    assert np.allclose(scores, [0.5, 1.0 / (1.0 + np.exp(-2.0))])
    assert learnstop_stop_index(scores, threshold=0.8) == 1


def test_lost_correct_calibration_can_fall_back() -> None:
    records = [
        {
            "record_id": "a",
            "checkpoints": [
                {"stop_correct": False, "token_budget": 1},
                {"stop_correct": True, "token_budget": 2},
            ],
        }
    ]
    report = calibrate_lost_correct_risk(
        records,
        {"a": np.asarray([0.9, 0.9])},
        thresholds=[0.5, 0.8],
        alpha=0.01,
        delta=0.05,
    )
    assert report["selected"]["fallback"] is True
    assert report["selected"]["threshold"] is None

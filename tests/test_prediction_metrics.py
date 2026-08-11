import numpy as np

from murac.evaluation.prediction_metrics import (
    expected_calibration_error,
    summarize_binary_predictions,
)


def test_expected_calibration_error_is_zero_for_groupwise_calibration() -> None:
    targets = np.asarray([0.0, 1.0])
    scores = np.asarray([0.0, 1.0])
    assert expected_calibration_error(targets, scores) == 0.0


def test_prediction_summary_reports_discrimination_and_brier() -> None:
    rows = [
        {"item_id": "a", "target": 0.0, "score": 0.1},
        {"item_id": "b", "target": 1.0, "score": 0.9},
        {"item_id": "c", "target": 0.0, "score": 0.2},
        {"item_id": "d", "target": 1.0, "score": 0.8},
    ]
    summary = summarize_binary_predictions(rows)
    assert summary["auroc"]["estimate"] == 1.0
    assert summary["auprc"]["estimate"] == 1.0
    assert summary["brier"]["estimate"] < 0.05


def test_single_class_discrimination_is_strict_json_compatible() -> None:
    rows = [
        {"item_id": "a", "target": 0.0, "score": 0.1},
        {"item_id": "b", "target": 0.0, "score": 0.2},
    ]
    summary = summarize_binary_predictions(rows)
    for metric in ("auroc", "auprc"):
        assert summary[metric]["estimate"] is None
        assert summary[metric]["lower"] is None
        assert summary[metric]["upper"] is None
        assert summary[metric]["metric_defined"] is False
        assert summary[metric]["undefined_reason"] == "single_class_labels"

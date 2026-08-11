import numpy as np

from murac.evaluation.replay import (
    calibrate_stop_margin,
    choose_stop_index,
    replay_method_name,
    summarize_policy_rows,
    trajectory_outcome,
)


def test_replay_method_name_supports_frozen_variant_labels() -> None:
    assert replay_method_name({}, "action_value") == "murac-action-value"
    assert replay_method_name({"method_name": "damage-full"}, "action_value") == ("damage-full")


def test_choose_stop_index_obeys_mask_and_first_stop() -> None:
    values = np.asarray([[0.1, 0.9], [0.8, 0.2], [0.1, 0.9]])
    mask = np.asarray([[True, True], [True, True], [True, False]])
    assert choose_stop_index(values, mask) == 1
    assert choose_stop_index(values, mask, stop_margin=0.7) == 2


def test_stop_margin_calibration_uses_frozen_utility() -> None:
    trajectory = {
        "item_id": "a",
        "seed": 0,
        "checkpoints": [
            {"token_budget": 1, "finalization_tokens": 0, "stop_correct": False},
            {"token_budget": 2, "finalization_tokens": 0, "stop_correct": True},
        ],
    }
    result = calibrate_stop_margin(
        [
            {
                "trajectory": trajectory,
                "values": np.asarray([[0.6, 0.5], [1.0, 0.0]]),
                "action_mask": np.asarray([[True, True], [True, False]]),
            }
        ],
        margins=[0.0, 0.2],
        lambda_cost=0.0,
        lambda_damage=0.0,
    )
    assert result["selected"]["stop_margin"] == 0.2


def test_margin_calibration_cost_is_invariant_to_observed_horizon() -> None:
    def scored(final_budget: int) -> list[dict]:
        trajectory = {
            "item_id": f"item-{final_budget}",
            "seed": 0,
            "checkpoints": [
                {"token_budget": 128, "finalization_tokens": 0, "stop_correct": True},
                {
                    "token_budget": final_budget,
                    "finalization_tokens": 0,
                    "stop_correct": True,
                },
            ],
        }
        return [
            {
                "trajectory": trajectory,
                "values": np.asarray([[0.6, 0.5], [1.0, 0.0]]),
                "action_mask": np.asarray([[True, True], [True, False]]),
            }
        ]

    first = calibrate_stop_margin(
        scored(512),
        margins=[0.0],
        lambda_cost=1.0,
        lambda_damage=0.0,
        fixed_budget_tokens=1024.0,
    )
    second = calibrate_stop_margin(
        scored(1024),
        margins=[0.0],
        lambda_cost=1.0,
        lambda_damage=0.0,
        fixed_budget_tokens=1024.0,
    )
    assert first["selected"]["mean_utility"] == second["selected"]["mean_utility"]


def test_trajectory_outcome_marks_prevented_damage() -> None:
    trajectory = {
        "item_id": "item",
        "seed": 0,
        "checkpoints": [
            {"token_budget": 128, "finalization_tokens": 4, "stop_correct": True},
            {"token_budget": 256, "finalization_tokens": 4, "stop_correct": False},
        ],
    }
    row = trajectory_outcome(trajectory, stop_index=0, method="test")
    assert row["prevented_full_budget_damage"] is True
    assert row["total_tokens"] == 132


def test_summarize_policy_rows_clusters_by_item() -> None:
    rows = [
        {
            "item_id": "a",
            "correct": True,
            "reasoning_tokens": 128,
            "total_tokens": 132,
            "negative_flip_incident": False,
            "positive_flip_capture": False,
            "premature_stop_error": False,
            "prevented_full_budget_damage": True,
            "controller_ms": 1.0,
        },
        {
            "item_id": "b",
            "correct": False,
            "reasoning_tokens": 256,
            "total_tokens": 260,
            "negative_flip_incident": False,
            "positive_flip_capture": False,
            "premature_stop_error": True,
            "prevented_full_budget_damage": False,
            "controller_ms": 2.0,
        },
    ]
    summary = summarize_policy_rows(rows)
    assert summary["accuracy"]["estimate"] == 0.5
    assert summary["total_tokens"]["estimate"] == 196.0
    sparse = summary["sparse_event_item_sensitivity"]["negative_flip_incident"]
    assert sparse["estimate"] == 0.0
    assert sparse["upper"] > 0.0

from murac.training.reforc import empirical_reward_grid


def test_empirical_reward_grid_averages_future_rollouts() -> None:
    checkpoints = [{"stop_correct": False}, {"stop_correct": True}]
    reliability = [
        {
            "checkpoint_index": 0,
            "rollouts": [
                {"future_checkpoints": [{"checkpoint_index": 1, "correct": True}]},
                {"future_checkpoints": [{"checkpoint_index": 1, "correct": False}]},
            ],
        }
    ]
    targets, mask = empirical_reward_grid(
        checkpoints, reliability, horizon_count=3
    )
    assert targets.tolist() == [[0.0, 0.5, 0.0], [0.0, 1.0, 0.0]]
    assert mask.tolist() == [[True, True, False], [False, True, False]]

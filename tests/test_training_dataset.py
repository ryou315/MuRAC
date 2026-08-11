import numpy as np

from murac.training.dataset import (
    collate_controller_batch,
    controller_item_role,
    controller_item_split,
)


def _row(time: int) -> dict[str, object]:
    return {
        "record_id": f"r{time}",
        "item_id": f"i{time}",
        "hidden": np.zeros((time, 4, 3, 8), dtype=np.float32),
        "scalars": np.zeros((time, 5), dtype=np.float32),
        "p_now": np.zeros(time, dtype=np.float32),
        "p_short": np.zeros(time, dtype=np.float32),
        "p_long": np.zeros(time, dtype=np.float32),
        "damage_short": np.zeros(time, dtype=np.float32),
        "damage_long": np.zeros(time, dtype=np.float32),
        "policy": np.zeros(time, dtype=np.int64),
        "action_utilities": np.zeros((time, 2), dtype=np.float32),
        "checkpoint_mask": np.ones(time, dtype=np.bool_),
        "short_mask": np.asarray([True] * (time - 1) + [False]),
        "long_mask": np.zeros(time, dtype=np.bool_),
        "action_mask": np.asarray([[True, index < time - 1] for index in range(time)]),
    }


def test_controller_item_split_is_stable() -> None:
    assert controller_item_split("abc", validation_ratio=0.2) == controller_item_split(
        "abc", validation_ratio=0.2
    )
    assert controller_item_role("abc", validation_ratio=0.2) in {
        "probe_train",
        "probe_validation",
        "calibration",
        "evaluation",
    }


def test_collate_controller_batch_pads_time_only() -> None:
    batch = collate_controller_batch([_row(4), _row(2)])
    assert batch["hidden"].shape == (2, 4, 4, 3, 8)
    assert batch["masks"]["checkpoint"].tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]

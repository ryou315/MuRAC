import numpy as np
import pytest

from murac.analysis.expected_oracle import replay_target_policy


def test_replay_target_policy_follows_short_and_long() -> None:
    assert replay_target_policy(np.asarray([1, 2, 0, 0])) == (3, [1, 2, 0])
    assert replay_target_policy(np.asarray([0, 1, 0])) == (0, [0])


def test_replay_target_policy_rejects_invalid_terminal_jump() -> None:
    with pytest.raises(ValueError, match="invalid continuation"):
        replay_target_policy(np.asarray([1, 2, 0]))

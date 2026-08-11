import numpy as np

from murac.evaluation.oracle_damage import (
    adjacent_harmful_targets,
    exact_margin_candidates,
    learned_plugin_action_values,
    oracle_adjusted_action_values,
    stop_continue_gaps,
    stop_indices_from_gaps,
)


def _scores() -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray([[0.2, 0.4], [0.3, 0.5], [0.1, -9.0]])
    mask = np.asarray([[True, True], [True, True], [True, False]])
    return values, mask


def test_adjacent_oracle_uses_exact_harmful_definition() -> None:
    assert adjacent_harmful_targets([True, False, True, False]).tolist() == [1, 0, 1, 0]


def test_zero_damage_penalty_reproduces_disabled_scores_and_stops() -> None:
    values, mask = _scores()
    adjusted = oracle_adjusted_action_values(
        values, mask, [True, False, True], lambda_damage=0.0
    )
    assert np.array_equal(values, adjusted)
    base_gaps = stop_continue_gaps(values, mask)[None, :]
    adjusted_gaps = stop_continue_gaps(adjusted, mask)[None, :]
    for margin in (-1.0, 0.0, 1.0):
        assert np.array_equal(
            stop_indices_from_gaps(base_gaps, [3], margin=margin),
            stop_indices_from_gaps(adjusted_gaps, [3], margin=margin),
        )


def test_oracle_changes_only_valid_continue_scores() -> None:
    values, mask = _scores()
    adjusted = oracle_adjusted_action_values(
        values, mask, [True, False, True], lambda_damage=0.5
    )
    assert np.array_equal(adjusted[:, 0], values[:, 0])
    assert adjusted[0, 1] == values[0, 1] - 0.5
    assert adjusted[1, 1] == values[1, 1]
    assert adjusted[2, 1] == values[2, 1]


def test_learned_plugin_uses_probability_without_touching_stop() -> None:
    values, mask = _scores()
    adjusted = learned_plugin_action_values(
        values, mask, [0.2, 0.8, 0.4], lambda_damage=0.5
    )
    assert np.array_equal(adjusted[:, 0], values[:, 0])
    assert np.allclose(adjusted[:2, 1], [0.3, 0.1])
    assert adjusted[2, 1] == values[2, 1]


def test_exact_margin_candidates_cover_equality_and_just_above() -> None:
    candidates = exact_margin_candidates(np.asarray([[-0.2, 0.4, np.nan]]))
    assert -0.2 in candidates
    assert 0.4 in candidates
    assert np.nextafter(-0.2, np.inf) in candidates
    assert np.nextafter(0.4, np.inf) in candidates


def test_oracle_is_trajectorywise_weakly_dominant_at_same_margin() -> None:
    values, mask = _scores()
    correctness = np.asarray([True, False, True])
    oracle = oracle_adjusted_action_values(
        values, mask, correctness, lambda_damage=0.5
    )
    disabled_gaps = stop_continue_gaps(values, mask)[None, :]
    oracle_gaps = stop_continue_gaps(oracle, mask)[None, :]
    margins = np.unique(
        np.concatenate(
            (exact_margin_candidates(disabled_gaps), exact_margin_candidates(oracle_gaps))
        )
    )
    for margin in margins:
        disabled_stop = stop_indices_from_gaps(disabled_gaps, [3], margin=float(margin))[0]
        oracle_stop = stop_indices_from_gaps(oracle_gaps, [3], margin=float(margin))[0]
        assert oracle_stop <= disabled_stop
        assert correctness[oracle_stop] >= correctness[disabled_stop]

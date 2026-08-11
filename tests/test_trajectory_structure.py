import pytest

from murac.analysis.trajectory_structure import classify_correctness_trajectory


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([True, True], "early_solved"),
        ([False, False, True], "beneficial_thinking"),
        ([True, False], "harmful_overthinking"),
        ([False, False], "unsolved"),
        ([False, True, False, True], "oscillating"),
    ],
)
def test_trajectory_classification(values: list[bool], expected: str) -> None:
    assert classify_correctness_trajectory(values) == expected

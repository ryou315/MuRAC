import json
from pathlib import Path

import pytest

from murac.statistics.comparison import compare_policy_family, load_policy_methods


def _row(method: str, item: str, seed: int, correct: bool, tokens: int) -> dict:
    return {
        "method": method,
        "item_id": item,
        "trajectory_seed": seed,
        "correct": correct,
        "total_tokens": tokens,
    }


def test_policy_family_comparison_and_duplicate_guard(tmp_path: Path) -> None:
    rows = [
        _row("reference", "a", 0, True, 5),
        _row("reference", "b", 0, True, 6),
        _row("baseline", "a", 0, False, 8),
        _row("baseline", "b", 0, True, 9),
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "report.json"
    result = compare_policy_family(
        {
            "policy_files": [str(path)],
            "reference_method": "reference",
            "baseline_methods": ["baseline"],
            "metrics": ["correct", "total_tokens"],
            "bootstrap_resamples": 100,
            "output_file": str(output),
        }
    )
    assert output.exists()
    comparison = result["comparisons"]["baseline"]
    assert comparison["metrics"]["correct"]["reference_minus_baseline"][
        "estimate"
    ] == pytest.approx(0.5)
    assert comparison["metrics"]["total_tokens"]["reference_minus_baseline"][
        "estimate"
    ] == pytest.approx(-3.0)

    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate policy outcome"):
        load_policy_methods([path, duplicate])

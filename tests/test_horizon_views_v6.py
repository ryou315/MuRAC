from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from murac.features.extract import SCALAR_FEATURE_NAMES
from murac.features.horizon_views import derive_horizon_view


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _checkpoint(index: int, budget: int, correct: bool) -> dict:
    return {
        "checkpoint_index": index,
        "token_budget": budget,
        "prefix_hash": f"prefix-{budget}",
        "stop_text": str(correct),
        "stop_answer": str(correct),
        "stop_correct": correct,
        "finalization_tokens": 4,
        "short_correct": None,
        "long_correct": None,
        "damage_short": None,
        "damage_long": None,
        "repair_short": None,
        "repair_long": None,
    }


def _future(index: int, budget: int, correct: bool) -> dict:
    return {
        "checkpoint_index": index,
        "token_budget": budget,
        "budget_reached": budget,
        "answer": str(correct),
        "correct": correct,
        "error": None,
        "finalization_tokens": 4,
        "finalization_ms": 1.0,
    }


def test_derive_horizon_view_removes_all_future_payloads(tmp_path: Path) -> None:
    budgets = [128, 256, 512, 1024]
    correctness = [True, False, True, False]
    checkpoints = [
        _checkpoint(index, budget, correctness[index]) for index, budget in enumerate(budgets)
    ]
    trajectory = {
        "item_id": "math-test",
        "seed": 0,
        "checkpoints": checkpoints,
        "trajectory_token_ids": list(range(1024)),
        "trajectory_text": "contains post-horizon text",
        "trajectory_ms": 12.0,
        "trajectory_natural_termination": False,
        "prompt": "prompt",
        "question": "question",
        "gold_answer": "answer",
    }
    trajectory_path = tmp_path / "source/trajectories.jsonl"
    _write_jsonl(trajectory_path, [trajectory])

    scalar_count = len(SCALAR_FEATURE_NAMES)
    source_array = tmp_path / "source/features.npz"
    np.savez_compressed(
        source_array,
        hidden=np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3),
        scalars=np.zeros((4, scalar_count), dtype=np.float32),
        layer_indices=np.asarray([0, 1]),
        token_budgets=np.asarray(budgets),
    )
    feature_path = tmp_path / "source/features.jsonl"
    _write_jsonl(
        feature_path,
        [
            {
                "record_id": "math-test-seed0",
                "item_id": "math-test",
                "trajectory_seed": 0,
                "feature_file": str(source_array),
                "checkpoints": [
                    {"checkpoint_index": index, "token_budget": budget}
                    for index, budget in enumerate(budgets)
                ],
            }
        ],
    )

    reliability = []
    for index in range(3):
        future = [
            _future(future_index, budgets[future_index], correctness[future_index])
            for future_index in range(index + 1, 4)
        ]
        reliability.append(
            {
                "record_id": f"math-test-seed0-cp{index}",
                "item_id": "math-test",
                "trajectory_seed": 0,
                "checkpoint_index": index,
                "current_budget": budgets[index],
                "current_correct": correctness[index],
                "realized_short_correct": correctness[index + 1],
                "realized_long_correct": (correctness[index + 2] if index + 2 < 4 else None),
                "rollouts": [
                    {
                        "rollout_seed": seed,
                        "short": future[0],
                        "long": future[1] if len(future) > 1 else None,
                        "future_checkpoints": future,
                        "continuation_tokens": 896,
                        "continuation_ms": 10.0,
                        "natural_termination": False,
                    }
                    for seed in (1000, 1001)
                ],
            }
        )
    reliability_path = tmp_path / "source/reliability.jsonl"
    _write_jsonl(reliability_path, reliability)

    output = tmp_path / "view"
    result = derive_horizon_view(
        {
            "maximum_reasoning_tokens": 512,
            "trajectory_records": str(trajectory_path),
            "feature_manifest": str(feature_path),
            "reliability_records": str(reliability_path),
            "output_dir": str(output),
        }
    )
    assert result["status"] == "ok"
    row = json.loads((output / "trajectories/m1_records.jsonl").read_text().strip())
    assert len(row["trajectory_token_ids"]) == 512
    assert "trajectory_text" not in row
    assert [point["token_budget"] for point in row["checkpoints"]] == [128, 256, 512]
    assert row["checkpoints"][1]["short_correct"] is True
    assert row["checkpoints"][1]["repair_short"] is True

    feature_row = json.loads((output / "features/feature_manifest.jsonl").read_text().strip())
    with np.load(feature_row["feature_file"]) as arrays:
        assert arrays["hidden"].shape[0] == 3
        length = SCALAR_FEATURE_NAMES.index("normalized_reasoning_length")
        remaining = SCALAR_FEATURE_NAMES.index("remaining_budget_fraction")
        assert arrays["scalars"][:, length].tolist() == pytest.approx([0.25, 0.5, 1.0])
        assert arrays["scalars"][:, remaining].tolist() == pytest.approx([0.75, 0.5, 0.0])

    reliability_rows = [
        json.loads(line)
        for line in (output / "reliability/reliability_records.jsonl").read_text().splitlines()
    ]
    assert len(reliability_rows) == 2
    assert len(reliability_rows[0]["rollouts"][0]["future_checkpoints"]) == 2
    assert "continuation_tokens" not in reliability_rows[0]["rollouts"][0]
    assert result["reliability_audit"]["status"] == "ok"


def test_horizon_view_fails_when_requested_checkpoint_is_missing(tmp_path: Path) -> None:
    trajectory_path = tmp_path / "trajectories.jsonl"
    _write_jsonl(
        trajectory_path,
        [
            {
                "item_id": "x",
                "seed": 0,
                "checkpoints": [_checkpoint(0, 128, True), _checkpoint(1, 1024, False)],
                "trajectory_token_ids": list(range(1024)),
                "trajectory_natural_termination": False,
            }
        ],
    )
    feature_path = tmp_path / "features.jsonl"
    _write_jsonl(feature_path, [])
    with pytest.raises(ValueError, match="missing the requested horizon checkpoint"):
        derive_horizon_view(
            {
                "maximum_reasoning_tokens": 512,
                "trajectory_records": str(trajectory_path),
                "feature_manifest": str(feature_path),
                "output_dir": str(tmp_path / "output"),
            }
        )

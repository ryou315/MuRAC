from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_horizon_frontier_v6 import (
    _write_gzip_jsonl,
    reconstruct_outcomes,
    score_arrays,
)
from scripts.run_horizon_frontier_replay_v6 import _score_arrays
from scripts.run_oracle_damage_replay_v6 import curve_rows


def _record(item: str, seed: int, index: int, correct: bool) -> dict:
    return {
        "item_id": item,
        "trajectory_seed": seed,
        "checkpoint_index": index,
        "token_budget": 128 * (index + 1),
        "finalization_tokens": 4,
        "stop_correct": correct,
        "full_gap": 0.25 if index == 0 else None,
        "disabled_gap": 0.5 if index == 0 else None,
    }


def test_score_export_arrays_preserve_controller_gaps() -> None:
    records = [
        _record("a", 0, 0, True),
        _record("a", 0, 1, False),
        _record("b", 1, 0, False),
        _record("b", 1, 1, True),
    ]

    keys, arrays = _score_arrays(records, expected_trajectories=2)

    assert keys == [("a", 0), ("b", 1)]
    assert arrays["lengths"].tolist() == [2, 2]
    assert arrays["full_gap"][:, 0].tolist() == [0.25, 0.25]
    assert arrays["disabled_gap"][:, 0].tolist() == [0.5, 0.5]


def test_curve_rows_ignore_auxiliary_controller_gap_arrays() -> None:
    records = [
        _record("a", 0, 0, True),
        _record("a", 0, 1, False),
        _record("b", 1, 0, False),
        _record("b", 1, 1, True),
    ]
    _, arrays = _score_arrays(records, expected_trajectories=2)

    rows = curve_rows(
        model="qwen3-8b",
        cohort="horizon-1024",
        seed=20260804,
        controller="murac-full",
        gaps=arrays["full_gap"],
        lengths=arrays["lengths"],
        item_count=1,
        arrays=arrays,
        frozen_grid=[0.0],
    )

    assert rows
    assert all(row["trajectory_count"] == 2 for row in rows)


def test_matched_point_reconstruction_uses_exact_stop_signature(tmp_path: Path) -> None:
    rows = []
    for item_index in range(500):
        for seed in (0, 1):
            rows.extend(
                [
                    _record(f"item-{item_index}", seed, 0, item_index % 2 == 0),
                    _record(f"item-{item_index}", seed, 1, item_index % 2 == 1),
                ]
            )
    path = tmp_path / "scores.jsonl"
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    arrays = score_arrays(path)
    indices = np.zeros(1000, dtype="<i2")
    signature = hashlib.sha256(indices.tobytes()).hexdigest()

    outcomes = reconstruct_outcomes(
        arrays,
        {
            "controller": "murac-full",
            "margin": 0.0,
            "stop_signature_sha256": signature,
        },
    )

    assert len(outcomes) == 1000
    assert {row["total_tokens"] for row in outcomes} == {132}


def test_compact_matched_rows_gzip_is_deterministic(tmp_path: Path) -> None:
    rows = [{"item_id": "a", "correct": True}]
    first = tmp_path / "first.jsonl.gz"
    second = tmp_path / "second.jsonl.gz"

    _write_gzip_jsonl(first, rows)
    _write_gzip_jsonl(second, rows)

    assert first.read_bytes() == second.read_bytes()
    assert gzip.decompress(first.read_bytes()) == (
        json.dumps(rows[0], sort_keys=True) + "\n"
    ).encode("utf-8")

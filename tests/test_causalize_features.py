from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from murac.features.causalize import causalize_features
from murac.features.extract import SCALAR_FEATURE_NAMES


def test_causalize_features_uses_configured_budget_and_preserves_other_values(
    tmp_path: Path,
) -> None:
    source_array = tmp_path / "source.npz"
    hidden = np.arange(24, dtype=np.float16).reshape(2, 2, 2, 3)
    scalars = np.arange(2 * len(SCALAR_FEATURE_NAMES), dtype=np.float32).reshape(
        2, len(SCALAR_FEATURE_NAMES)
    )
    original = scalars.copy()
    token_budgets = np.asarray([128, 512], dtype=np.int64)
    np.savez_compressed(
        source_array,
        hidden=hidden,
        scalars=scalars,
        layer_indices=np.asarray([0, 1], dtype=np.int64),
        token_budgets=token_budgets,
    )
    source_record = {
        "record_id": "item-seed0",
        "feature_file": str(source_array),
        "checkpoints": [{"token_budget": 128}, {"token_budget": 512}],
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(source_record) + "\n", encoding="utf-8")
    output_dir = tmp_path / "causal"

    report = causalize_features(
        {
            "input_manifest": str(manifest),
            "maximum_reasoning_tokens": 1024,
            "output_dir": str(output_dir),
        }
    )

    assert report["trajectory_count"] == 1
    record = json.loads((output_dir / "feature_manifest.jsonl").read_text())
    assert record["causal_maximum_reasoning_tokens"] == 1024
    with np.load(record["feature_file"]) as repaired:
        actual = repaired["scalars"]
        assert np.array_equal(repaired["hidden"], hidden)
    length_index = SCALAR_FEATURE_NAMES.index("normalized_reasoning_length")
    remaining_index = SCALAR_FEATURE_NAMES.index("remaining_budget_fraction")
    assert np.allclose(actual[:, length_index], [0.125, 0.5])
    assert np.allclose(actual[:, remaining_index], [0.875, 0.5])
    preserved = [
        index
        for index in range(len(SCALAR_FEATURE_NAMES))
        if index not in {length_index, remaining_index}
    ]
    assert np.array_equal(actual[:, preserved], original[:, preserved])


def test_causalize_features_rejects_budget_above_configured_maximum(tmp_path: Path) -> None:
    source_array = tmp_path / "source.npz"
    np.savez_compressed(
        source_array,
        hidden=np.zeros((1, 1, 1, 1), dtype=np.float16),
        scalars=np.zeros((1, len(SCALAR_FEATURE_NAMES)), dtype=np.float32),
        layer_indices=np.asarray([0], dtype=np.int64),
        token_budgets=np.asarray([1025], dtype=np.int64),
    )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "record_id": "item-seed0",
                "feature_file": str(source_array),
                "checkpoints": [{"token_budget": 1025}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    try:
        causalize_features(
            {
                "input_manifest": str(manifest),
                "maximum_reasoning_tokens": 1024,
                "output_dir": str(tmp_path / "causal"),
            }
        )
    except ValueError as error:
        assert "configured reasoning budget" in str(error)
    else:
        raise AssertionError("expected the non-causal budget repair to fail closed")

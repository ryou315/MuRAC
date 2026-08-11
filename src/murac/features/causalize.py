"""Repair trajectory-relative scalar features without recomputing hidden states."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from murac.features.extract import SCALAR_FEATURE_NAMES, _atomic_save_npz
from murac.hashing import sha256_file, sha256_json
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit


def causalize_features(config: dict[str, Any]) -> dict[str, Any]:
    """Replace non-causal trajectory-relative budget scalars with configured-budget values.

    Existing hidden tensors and all other scalars are copied exactly. Outputs are written to a
    new artifact tree so the source features remain immutable and auditable.
    """

    input_path = Path(config["input_manifest"])
    maximum_budget = int(config["maximum_reasoning_tokens"])
    if maximum_budget <= 0:
        raise ValueError("maximum_reasoning_tokens must be positive")
    records = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise RuntimeError("input feature manifest contains no records")

    length_index = SCALAR_FEATURE_NAMES.index("normalized_reasoning_length")
    remaining_index = SCALAR_FEATURE_NAMES.index("remaining_budget_fraction")
    output_dir = Path(config["output_dir"])
    record_dir = output_dir / "records"
    array_dir = output_dir / "arrays"
    record_dir.mkdir(parents=True, exist_ok=True)
    input_hash = sha256_file(input_path)
    config_hash = sha256_json(config)
    output_records: list[dict[str, Any]] = []

    for source_record in sorted(records, key=lambda row: str(row["record_id"])):
        record_id = str(source_record["record_id"])
        source_array = Path(source_record["feature_file"])
        source_array_hash = sha256_file(source_array)
        destination_array = array_dir / f"{record_id}.npz"
        destination_record = record_dir / f"{record_id}.json"
        if destination_array.exists() and destination_record.exists():
            previous = json.loads(destination_record.read_text(encoding="utf-8"))
            unchanged = (
                previous.get("config_hash") == config_hash
                and previous.get("input_hash") == input_hash
                and previous.get("source_feature_sha256") == source_array_hash
            )
            if not unchanged:
                raise RuntimeError(
                    f"refusing to reuse stale causal feature record: {destination_record}"
                )
            output_records.append(previous)
            continue

        with np.load(source_array) as source:
            required = {"hidden", "scalars", "layer_indices", "token_budgets"}
            missing = required - set(source.files)
            if missing:
                raise ValueError(
                    f"source feature array is missing required values: {sorted(missing)}"
                )
            hidden = source["hidden"]
            scalars = source["scalars"].astype(np.float32, copy=True)
            layer_indices = source["layer_indices"]
            token_budgets = source["token_budgets"]
        if scalars.ndim != 2 or scalars.shape[1] != len(SCALAR_FEATURE_NAMES):
            raise ValueError("scalar feature matrix does not match the frozen feature order")
        if len(token_budgets) != len(scalars):
            raise ValueError("token budgets and scalar rows must have equal length")
        if np.any(token_budgets <= 0) or np.any(token_budgets > maximum_budget):
            raise ValueError("token budgets must lie within the configured reasoning budget")

        scalars[:, length_index] = token_budgets / maximum_budget
        scalars[:, remaining_index] = (maximum_budget - token_budgets) / maximum_budget
        _atomic_save_npz(
            destination_array,
            hidden=hidden,
            scalars=scalars,
            layer_indices=layer_indices,
            token_budgets=token_budgets,
        )
        output_record = {
            **source_record,
            "feature_file": str(destination_array),
            "source_feature_file": str(source_array),
            "source_feature_sha256": source_array_hash,
            "causal_maximum_reasoning_tokens": maximum_budget,
            "config_hash": config_hash,
            "input_hash": input_hash,
            "code_commit": git_commit(),
        }
        atomic_write_json(destination_record, output_record)
        output_records.append(output_record)

    manifest_path = output_dir / "feature_manifest.jsonl"
    atomic_write_text(
        manifest_path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in output_records
        ),
    )
    summary = {
        "status": "ok",
        "config_hash": config_hash,
        "input_hash": input_hash,
        "maximum_reasoning_tokens": maximum_budget,
        "trajectory_count": len(output_records),
        "checkpoint_count": sum(len(row["checkpoints"]) for row in output_records),
        "source_manifest": str(input_path),
        "output_manifest": str(manifest_path),
        "output_manifest_sha256": sha256_file(manifest_path),
        "scalar_feature_names": SCALAR_FEATURE_NAMES,
    }
    atomic_write_json(output_dir / "summary.json", summary)
    return summary

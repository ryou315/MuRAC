"""Resumable multi-layer checkpoint feature extraction."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from murac.features.scalars import (
    relative_layer_indices,
    repeated_ngram_ratio,
    text_structure_features,
)
from murac.generation.model_runner import CheckpointModelRunner
from murac.hashing import sha256_file, sha256_json
from murac.reproducibility import (
    atomic_write_json,
    atomic_write_text,
    git_commit,
    shard_values,
)

SCALAR_FEATURE_NAMES = (
    "normalized_reasoning_length",
    "next_token_entropy",
    "top1_top2_margin",
    "mean_entropy_last16",
    "entropy_variance_last16",
    "hidden_cosine_drift",
    "hidden_l2_drift",
    "repeated_3gram_ratio",
    "repeated_4gram_ratio",
    "newline_frequency",
    "transition_word_frequency",
    "checkpoint_index",
    "remaining_budget_fraction",
)


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.stem}.",
        suffix=".npz",
        dir=path.parent,
    )
    os.close(descriptor)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def extract_features(config: dict[str, Any]) -> dict[str, Any]:
    input_path = Path(config["input_records"])
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()]
    execution = config.get("execution", {})
    shard_index = int(execution.get("shard_index", 0))
    shard_count = int(execution.get("shard_count", 1))
    rows = shard_values(rows, shard_index=shard_index, shard_count=shard_count)
    if not rows:
        raise RuntimeError("feature shard contains no trajectories")

    model_config = config["model"]
    runner = CheckpointModelRunner(
        model_id=str(model_config["id"]),
        revision=str(model_config["revision"]),
        device=str(model_config.get("device", "cuda:0")),
        dtype=str(model_config.get("dtype", "bfloat16")),
        local_files_only=bool(model_config.get("local_files_only", False)),
    )
    layer_indices = relative_layer_indices(int(runner.model.config.num_hidden_layers))
    output_dir = Path(config["output_dir"])
    record_dir = output_dir / "records"
    array_dir = output_dir / "arrays"
    record_dir.mkdir(parents=True, exist_ok=True)
    config_hash = sha256_json(config)
    input_hash = sha256_file(input_path)
    paths: list[Path] = []

    for row in rows:
        record_id = f"{row['item_id']}-seed{row['seed']}"
        record_path = record_dir / f"{record_id}.json"
        array_path = array_dir / f"{record_id}.npz"
        if record_path.exists() and array_path.exists():
            previous = json.loads(record_path.read_text(encoding="utf-8"))
            unchanged = (
                previous.get("config_hash") == config_hash
                and previous.get("input_hash") == input_hash
            )
            if not unchanged:
                raise RuntimeError(f"refusing to reuse stale feature record: {record_path}")
            paths.append(record_path)
            continue
        metadata, arrays = _extract_row(row, runner=runner, layer_indices=layer_indices)
        _atomic_save_npz(array_path, **arrays)
        atomic_write_json(
            record_path,
            {
                "config_hash": config_hash,
                "input_hash": input_hash,
                "record_id": record_id,
                "code_commit": git_commit(),
                "feature_file": str(array_path),
                **metadata,
            },
        )
        paths.append(record_path)

    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(paths)]
    atomic_write_text(
        output_dir / "feature_manifest.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
    )
    summary = {
        "status": "ok",
        "config_hash": config_hash,
        "input_hash": input_hash,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "trajectory_count": len(records),
        "checkpoint_count": sum(len(row["checkpoints"]) for row in records),
        "layer_indices": layer_indices,
        "scalar_feature_names": SCALAR_FEATURE_NAMES,
    }
    atomic_write_json(output_dir / "summary.json", summary)
    return summary


def merge_feature_shards(input_paths: list[str | Path], output_dir: str | Path) -> dict[str, Any]:
    paths = [Path(value) for value in input_paths]
    if not paths:
        raise ValueError("at least one feature manifest is required")
    records = [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    identities = [str(row["record_id"]) for row in records]
    if len(identities) != len(set(identities)):
        raise ValueError("feature shards contain duplicate trajectory records")
    input_hashes = {str(row["input_hash"]) for row in records}
    if len(input_hashes) != 1:
        raise ValueError("feature shards do not share one M1 input hash")
    records.sort(key=lambda row: str(row["record_id"]))
    destination = Path(output_dir)
    atomic_write_text(
        destination / "feature_manifest.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
    )
    summary = {
        "status": "ok",
        "input_hash": next(iter(input_hashes)),
        "source_hashes": sorted(sha256_file(path) for path in paths),
        "shard_count": len(paths),
        "trajectory_count": len(records),
        "checkpoint_count": sum(len(row["checkpoints"]) for row in records),
        "scalar_feature_names": SCALAR_FEATURE_NAMES,
    }
    atomic_write_json(destination / "summary.json", summary)
    return summary


def _extract_row(
    row: dict[str, Any],
    *,
    runner: CheckpointModelRunner,
    layer_indices: tuple[int, int, int, int],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    torch = runner._torch
    maximum_budget = int(row["checkpoints"][-1]["token_budget"])
    hidden_features: list[np.ndarray] = []
    scalar_features: list[list[float]] = []
    checkpoint_metadata: list[dict[str, Any]] = []
    previous_last: Any | None = None

    for checkpoint in row["checkpoints"]:
        budget = int(checkpoint["token_budget"])
        prefix = tuple(int(value) for value in row["trajectory_token_ids"][:budget])
        snapshot = runner.forward_checkpoint(
            prompt=str(row["prompt"]),
            reasoning_prefix_ids=prefix,
            logits_to_keep=16,
        )
        feature_started = time.perf_counter()
        per_layer = []
        for layer_index in layer_indices:
            hidden = snapshot.hidden_states[layer_index + 1][0]
            recent = hidden[-min(32, budget) :]
            per_layer.append(
                torch.stack((hidden[-1], recent.mean(dim=0), recent.std(dim=0, unbiased=False)))
            )
        fused = torch.stack(per_layer)
        logits = snapshot.logits[0].float()
        probabilities = torch.softmax(logits, dim=-1)
        entropies = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(dim=-1)
        top2 = torch.topk(probabilities[-1], k=2).values
        current_last = snapshot.hidden_states[layer_indices[-1] + 1][0, -1].float()
        if previous_last is None:
            cosine_drift = 0.0
            l2_drift = 0.0
        else:
            similarity = torch.nn.functional.cosine_similarity(
                current_last,
                previous_last,
                dim=0,
            )
            cosine_drift = float(1.0 - similarity)
            l2_drift = float(
                torch.linalg.vector_norm(current_last - previous_last)
                / np.sqrt(current_last.numel())
            )
        previous_last = current_last.detach()
        decoded = runner.tokenizer.decode(prefix, skip_special_tokens=True)
        structure = text_structure_features(decoded, budget)
        values = {
            "normalized_reasoning_length": budget / maximum_budget,
            "next_token_entropy": float(entropies[-1]),
            "top1_top2_margin": float(top2[0] - top2[1]),
            "mean_entropy_last16": float(entropies.mean()),
            "entropy_variance_last16": float(entropies.var(unbiased=False)),
            "hidden_cosine_drift": cosine_drift,
            "hidden_l2_drift": l2_drift,
            "repeated_3gram_ratio": repeated_ngram_ratio(prefix, 3),
            "repeated_4gram_ratio": repeated_ngram_ratio(prefix, 4),
            **structure,
            "checkpoint_index": float(checkpoint["checkpoint_index"]),
            "remaining_budget_fraction": (maximum_budget - budget) / maximum_budget,
        }
        if torch.cuda.is_available():
            torch.cuda.synchronize(runner.device)
        feature_ms = (time.perf_counter() - feature_started) * 1000.0
        transfer_started = time.perf_counter()
        hidden_features.append(fused.to(dtype=torch.float16, device="cpu").numpy())
        if torch.cuda.is_available():
            torch.cuda.synchronize(runner.device)
        transfer_ms = (time.perf_counter() - transfer_started) * 1000.0
        scalar_features.append([values[name] for name in SCALAR_FEATURE_NAMES])
        checkpoint_metadata.append(
            {
                "checkpoint_index": checkpoint["checkpoint_index"],
                "token_budget": budget,
                "forward_ms": snapshot.elapsed_ms,
                "feature_ms": feature_ms,
                "transfer_ms": transfer_ms,
                "peak_memory_bytes": snapshot.peak_memory_bytes,
            }
        )
        del snapshot, fused, logits, probabilities

    return (
        {
            "item_id": row["item_id"],
            "trajectory_seed": row["seed"],
            "checkpoints": checkpoint_metadata,
        },
        {
            "hidden": np.stack(hidden_features),
            "scalars": np.asarray(scalar_features, dtype=np.float32),
            "layer_indices": np.asarray(layer_indices, dtype=np.int64),
            "token_budgets": np.asarray(
                [point["token_budget"] for point in row["checkpoints"]], dtype=np.int64
            ),
        },
    )

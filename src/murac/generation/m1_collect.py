"""Resumable M1 trajectory/checkpoint collection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from murac.data.registry import (
    DatasetItem,
    load_final_evaluation_items,
    load_training_items,
)
from murac.evaluation.scoring import score_answer
from murac.generation.checkpoints import validate_checkpoints
from murac.generation.model_runner import CheckpointModelRunner
from murac.hashing import sha256_file, sha256_json, sha256_text
from murac.reproducibility import (
    atomic_write_json,
    atomic_write_text,
    git_commit,
    shard_values,
)
from murac.schemas import SplitName


def _checkpoint_budgets(token_count: int, requested: tuple[int, ...]) -> tuple[int, ...]:
    existing = tuple(value for value in requested if value <= token_count)
    if token_count > 0 and (not existing or existing[-1] != token_count):
        return (*existing, token_count)
    return existing


def _locked_confirmation_items(
    items: list[DatasetItem],
    *,
    lock_path: str | Path,
    expected_sha256: str,
    expected_count: int,
) -> list[DatasetItem]:
    path = Path(lock_path)
    actual_hash = sha256_file(path)
    if not expected_sha256 or actual_hash != expected_sha256:
        raise RuntimeError("locked confirmation cohort hash does not match configuration")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("status") != "locked":
        raise ValueError("confirmation cohort file is not locked")
    locked_rows = list(lock["items"])
    ordered_ids = [str(row["item_id"]) for row in locked_rows]
    if len(ordered_ids) != len(set(ordered_ids)):
        raise ValueError("locked confirmation cohort contains duplicate item IDs")
    item_map = {item.item_id: item for item in items}
    missing = [item_id for item_id in ordered_ids if item_id not in item_map]
    if missing:
        raise ValueError(f"locked confirmation items are missing from the source: {missing[:3]}")
    for row in locked_rows:
        item = item_map[str(row["item_id"])]
        if str(row["question_sha256"]) != sha256_text(item.question.strip()):
            raise ValueError(f"locked confirmation question hash changed: {item.item_id}")
    selected = [item_map[item_id] for item_id in ordered_ids]
    if len(selected) != expected_count:
        raise ValueError("locked confirmation cohort size does not match dataset.limit")
    return selected


def collect_m1(config: dict[str, Any]) -> dict[str, Any]:
    dataset_key = str(config["dataset"]["key"])
    task = str(config["dataset"].get("task", "gpqa" if dataset_key == "gpqa_diamond" else "math"))
    limit = int(config["dataset"]["limit"])
    selection = str(config["dataset"].get("selection", "derived_split"))
    if selection == "derived_split":
        split = SplitName(str(config["dataset"]["derived_split"]))
        items = load_training_items(dataset_key, derived_split=split, limit=limit)
    elif selection == "final_test":
        raw_filters = config["dataset"].get("metadata_filters", {})
        filters = {str(key): tuple(value) for key, value in raw_filters.items()}
        items = load_final_evaluation_items(
            dataset_key,
            metadata_filters=filters,
            limit=None if config["dataset"].get("locked_item_ids_file") else limit,
        )
    else:
        raise ValueError("dataset.selection must be 'derived_split' or 'final_test'")
    locked_file = config["dataset"].get("locked_item_ids_file")
    if locked_file:
        items = _locked_confirmation_items(
            items,
            lock_path=str(locked_file),
            expected_sha256=str(config["dataset"].get("locked_item_ids_sha256", "")),
            expected_count=limit,
        )

    execution = config.get("execution", {})
    shard_index = int(execution.get("shard_index", 0))
    shard_count = int(execution.get("shard_count", 1))
    items = shard_values(items, shard_index=shard_index, shard_count=shard_count)
    if not items:
        raise RuntimeError("deterministic dataset selection returned no items")

    model_config = config["model"]
    runner = CheckpointModelRunner(
        model_id=str(model_config["id"]),
        revision=str(model_config["revision"]),
        device=str(model_config.get("device", "cuda:0")),
        dtype=str(model_config.get("dtype", "bfloat16")),
        local_files_only=bool(model_config.get("local_files_only", False)),
    )
    generation = config["generation"]
    output_dir = Path(config["output_dir"])
    item_dir = output_dir / "items"
    item_dir.mkdir(parents=True, exist_ok=True)
    config_hash = sha256_json(config)

    completed: list[Path] = []
    for item in items:
        for seed in tuple(int(value) for value in generation["trajectory_seeds"]):
            path = item_dir / f"{item.item_id}-seed{seed}.json"
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                if existing.get("config_hash") != config_hash:
                    raise RuntimeError(f"refusing to reuse stale item output: {path}")
                completed.append(path)
                continue
            bundle = _collect_item(item, seed=seed, runner=runner, config=config, task=task)
            atomic_write_json(path, {"config_hash": config_hash, **bundle})
            completed.append(path)

    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(completed)]
    atomic_write_text(
        output_dir / "m1_records.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )
    summary = {
        **_summarize(rows, config_hash=config_hash),
        "shard_index": shard_index,
        "shard_count": shard_count,
    }
    atomic_write_json(output_dir / "summary.json", summary)
    return summary


def merge_m1_shards(input_paths: list[str | Path], output_dir: str | Path) -> dict[str, Any]:
    """Merge completed disjoint shards without rerunning the base model."""

    paths = [Path(value) for value in input_paths]
    if not paths:
        raise ValueError("at least one input path is required")
    rows = [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    identities = [(row["item_id"], int(row["seed"])) for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("M1 shards contain duplicate item/seed records")
    rows.sort(key=lambda row: (str(row["item_id"]), int(row["seed"])))
    source_hashes = sorted(sha256_file(path) for path in paths)
    merge_hash = sha256_json({"source_hashes": source_hashes})
    destination = Path(output_dir)
    atomic_write_text(
        destination / "m1_records.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )
    summary = {
        **_summarize(rows, config_hash=merge_hash),
        "source_hashes": source_hashes,
        "shard_count": len(paths),
    }
    atomic_write_json(destination / "summary.json", summary)
    return summary


def _collect_item(
    item: DatasetItem,
    *,
    seed: int,
    runner: CheckpointModelRunner,
    config: dict[str, Any],
    task: str = "math",
) -> dict[str, Any]:
    generation = config["generation"]
    prompt, trajectory = runner.generate_reasoning(
        item.question,
        seed=seed,
        max_new_tokens=int(generation["max_reasoning_tokens"]),
        do_sample=bool(generation["do_sample"]),
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
        task=task,
    )
    budgets = _checkpoint_budgets(
        len(trajectory.token_ids),
        validate_checkpoints(generation["checkpoints"]),
    )
    checkpoint_rows: list[dict[str, Any]] = []
    for index, budget in enumerate(budgets):
        prefix = trajectory.token_ids[:budget]
        finalization = runner.finalize_prefix(
            prompt=prompt,
            reasoning_prefix_ids=prefix,
            seed=int(generation["finalization_seed"]),
            max_new_tokens=int(generation["max_finalization_tokens"]),
            task=task,
        )
        score = score_answer(
            finalization.text,
            item.gold_answer,
            task=task,
            require_boxed=task == "math",
        )
        checkpoint_rows.append(
            {
                "checkpoint_index": index,
                "token_budget": budget,
                "prefix_hash": sha256_text(json.dumps(prefix)),
                "stop_text": finalization.text,
                "stop_answer": score.extracted_answer,
                "stop_correct": score.correct,
                "scoring_error": score.error,
                "finalization_tokens": len(finalization.token_ids),
                "finalization_ms": finalization.elapsed_ms,
                "peak_memory_bytes": finalization.peak_memory_bytes,
                "answer_mean_log_probability": finalization.mean_token_log_probability,
                "answer_mean_token_entropy": finalization.mean_token_entropy,
            }
        )
    for index, row in enumerate(checkpoint_rows):
        row["short_correct"] = (
            checkpoint_rows[index + 1]["stop_correct"] if index + 1 < len(checkpoint_rows) else None
        )
        row["long_correct"] = (
            checkpoint_rows[index + 2]["stop_correct"] if index + 2 < len(checkpoint_rows) else None
        )
        row["damage_short"] = (
            bool(row["stop_correct"] and not row["short_correct"])
            if row["short_correct"] is not None
            else None
        )
        row["damage_long"] = (
            bool(row["stop_correct"] and not row["long_correct"])
            if row["long_correct"] is not None
            else None
        )
        row["repair_short"] = (
            bool(not row["stop_correct"] and row["short_correct"])
            if row["short_correct"] is not None
            else None
        )
        row["repair_long"] = (
            bool(not row["stop_correct"] and row["long_correct"])
            if row["long_correct"] is not None
            else None
        )

    return {
        "run_id": str(config["run_id"]),
        "dataset": item.dataset,
        "dataset_revision": item.dataset_revision,
        "derived_split": item.derived_split.value,
        "item_id": item.item_id,
        "question": item.question,
        "gold_answer": item.gold_answer,
        "task": task,
        "item_metadata": item.metadata,
        "model_id": runner.model_id,
        "model_revision": runner.revision,
        "code_commit": git_commit(),
        "seed": seed,
        "prompt": prompt,
        "trajectory_token_ids": trajectory.token_ids,
        "trajectory_text": trajectory.text,
        "trajectory_ms": trajectory.elapsed_ms,
        "trajectory_natural_termination": trajectory.natural_termination,
        "checkpoints": checkpoint_rows,
    }


def _summarize(rows: list[dict[str, Any]], *, config_hash: str) -> dict[str, Any]:
    checkpoints = [checkpoint for row in rows for checkpoint in row["checkpoints"]]
    labeled = [row for row in checkpoints if row["stop_answer"] is not None]
    short = [row for row in checkpoints if row["short_correct"] is not None]
    return {
        "status": "ok",
        "config_hash": config_hash,
        "trajectory_count": len(rows),
        "checkpoint_count": len(checkpoints),
        "answer_extraction_rate": len(labeled) / len(checkpoints) if checkpoints else 0.0,
        "checkpoint_accuracy": (
            sum(bool(row["stop_correct"]) for row in checkpoints) / len(checkpoints)
            if checkpoints
            else 0.0
        ),
        "negative_flip_count_short": sum(bool(row["damage_short"]) for row in short),
        "positive_flip_count_short": sum(bool(row["repair_short"]) for row in short),
    }

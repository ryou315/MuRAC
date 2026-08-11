"""Repeated continuation pilot for identifying expected checkpoint outcomes."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from murac.evaluation.scoring import score_answer
from murac.generation.model_runner import CheckpointModelRunner
from murac.hashing import sha256_file, sha256_json, sha256_text
from murac.reproducibility import (
    atomic_write_json,
    atomic_write_text,
    git_commit,
    shard_values,
)
from murac.statistics.cluster_bootstrap import item_cluster_bootstrap


def run_reliability_pilot(config: dict[str, Any]) -> dict[str, Any]:
    input_path = Path(config["input_records"])
    source_rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()]
    candidates = [
        (row, index)
        for row in source_rows
        for index in range(max(0, len(row["checkpoints"]) - 1))
    ]
    candidates.sort(
        key=lambda value: sha256_text(
            f"murac-reliability-v1\0{value[0]['item_id']}\0{value[0]['seed']}\0{value[1]}"
        )
    )
    prefix_limit = int(config["reliability"]["prefix_limit"])
    if prefix_limit <= 0:
        raise ValueError("prefix_limit must be positive")
    candidates = candidates[:prefix_limit]
    execution = config.get("execution", {})
    shard_index = int(execution.get("shard_index", 0))
    shard_count = int(execution.get("shard_count", 1))
    candidates = shard_values(
        candidates,
        shard_index=shard_index,
        shard_count=shard_count,
    )
    if not candidates:
        raise RuntimeError("no actionable prefixes found in M1 input records")

    rollout_seeds = tuple(int(value) for value in config["reliability"]["rollout_seeds"])
    if len(rollout_seeds) < 2 or len(set(rollout_seeds)) != len(rollout_seeds):
        raise ValueError("rollout_seeds must contain at least two unique values")

    model_config = config["model"]
    runner = CheckpointModelRunner(
        model_id=str(model_config["id"]),
        revision=str(model_config["revision"]),
        device=str(model_config.get("device", "cuda:0")),
        dtype=str(model_config.get("dtype", "bfloat16")),
        local_files_only=bool(model_config.get("local_files_only", False)),
    )
    output_dir = Path(config["output_dir"])
    record_dir = output_dir / "prefixes"
    record_dir.mkdir(parents=True, exist_ok=True)
    config_hash = sha256_json(config)
    input_hash = sha256_file(input_path)
    generation = config["generation"]

    paths: list[Path] = []
    for row, checkpoint_index in candidates:
        record_id = f"{row['item_id']}-seed{row['seed']}-cp{checkpoint_index}"
        path = record_dir / f"{record_id}.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            hashes_changed = (
                previous.get("config_hash") != config_hash
                or previous.get("input_hash") != input_hash
            )
            if hashes_changed:
                raise RuntimeError(f"refusing to reuse stale reliability record: {path}")
            paths.append(path)
            continue
        result = _evaluate_prefix(
            row,
            checkpoint_index=checkpoint_index,
            runner=runner,
            rollout_seeds=rollout_seeds,
            generation=generation,
        )
        atomic_write_json(
            path,
            {
                "config_hash": config_hash,
                "input_hash": input_hash,
                "record_id": record_id,
                "code_commit": git_commit(),
                **result,
            },
        )
        paths.append(path)

    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(paths)]
    atomic_write_text(
        output_dir / "reliability_records.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
    )
    summary = {
        **summarize_reliability(records, config_hash=config_hash, input_hash=input_hash),
        "shard_index": shard_index,
        "shard_count": shard_count,
    }
    atomic_write_json(output_dir / "summary.json", summary)
    return summary


def merge_reliability_shards(
    input_paths: list[str | Path], output_dir: str | Path
) -> dict[str, Any]:
    paths = [Path(value) for value in input_paths]
    if not paths:
        raise ValueError("at least one input path is required")
    records = [
        json.loads(line)
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    identities = [str(row["record_id"]) for row in records]
    if len(identities) != len(set(identities)):
        raise ValueError("reliability shards contain duplicate prefix records")
    records.sort(key=lambda row: str(row["record_id"]))
    input_hashes = {str(row["input_hash"]) for row in records}
    if len(input_hashes) != 1:
        raise ValueError("reliability shards do not share one M1 input hash")
    source_hashes = sorted(sha256_file(path) for path in paths)
    merge_hash = sha256_json({"source_hashes": source_hashes})
    destination = Path(output_dir)
    atomic_write_text(
        destination / "reliability_records.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
    )
    summary = {
        **summarize_reliability(
            records,
            config_hash=merge_hash,
            input_hash=next(iter(input_hashes)),
        ),
        "source_hashes": source_hashes,
        "shard_count": len(paths),
        "audit": audit_reliability_records(records),
    }
    atomic_write_json(destination / "summary.json", summary)
    return summary


def audit_reliability_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate complete horizons, nested rollout seeds and provenance."""

    if not records:
        raise ValueError("reliability audit requires records")
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    rollout_seed_sets = set()
    extraction_total = 0
    extraction_valid = 0
    for row in records:
        grouped[(str(row["item_id"]), int(row["trajectory_seed"]))].append(row)
        rollouts = list(row["rollouts"])
        seeds = tuple(int(value["rollout_seed"]) for value in rollouts)
        if len(seeds) < 2 or len(seeds) != len(set(seeds)):
            raise ValueError("each prefix must contain at least two unique rollout seeds")
        rollout_seed_sets.add(seeds)
        checkpoint_index = int(row["checkpoint_index"])
        for rollout in rollouts:
            future = list(rollout["future_checkpoints"])
            indices = [int(value["checkpoint_index"]) for value in future]
            expected_indices = list(
                range(checkpoint_index + 1, checkpoint_index + 1 + len(future))
            )
            if indices != expected_indices:
                raise ValueError("future checkpoint indices are not contiguous")
            budgets = [int(value["token_budget"]) for value in future]
            if budgets != sorted(budgets) or len(budgets) != len(set(budgets)):
                raise ValueError("future checkpoint budgets must increase strictly")
            extraction_total += len(future)
            extraction_valid += sum(value["answer"] is not None for value in future)
    if len(rollout_seed_sets) != 1:
        raise ValueError("prefixes do not share one ordered rollout-seed set")

    for values in grouped.values():
        indices = sorted(int(value["checkpoint_index"]) for value in values)
        if indices != list(range(indices[-1] + 1)):
            raise ValueError("trajectory reliability prefixes are incomplete")
        expected_max = indices[-1]
        for row in values:
            expected_horizon = expected_max - int(row["checkpoint_index"]) + 1
            if any(
                len(rollout["future_checkpoints"]) != expected_horizon
                for rollout in row["rollouts"]
            ):
                raise ValueError("rollout does not cover the complete future horizon")
    commit_counts = Counter(str(row.get("code_commit", "unknown")) for row in records)
    config_counts = Counter(str(row.get("config_hash", "unknown")) for row in records)
    only_seeds = next(iter(rollout_seed_sets))
    return {
        "status": "ok",
        "trajectory_count": len(grouped),
        "prefix_count": len(records),
        "rollouts_per_prefix": len(only_seeds),
        "rollout_seeds": list(only_seeds),
        "future_finalization_count": extraction_total,
        "future_extraction_rate": extraction_valid / extraction_total,
        "code_commit_counts": dict(sorted(commit_counts.items())),
        "source_config_hash_counts": dict(sorted(config_counts.items())),
    }


def _evaluate_prefix(
    row: dict[str, Any],
    *,
    checkpoint_index: int,
    runner: CheckpointModelRunner,
    rollout_seeds: tuple[int, ...],
    generation: dict[str, Any],
) -> dict[str, Any]:
    checkpoints = row["checkpoints"]
    checkpoint = checkpoints[checkpoint_index]
    current_budget = int(checkpoint["token_budget"])
    long_budget = (
        int(checkpoints[checkpoint_index + 2]["token_budget"])
        if checkpoint_index + 2 < len(checkpoints)
        else None
    )
    target_budget = int(checkpoints[-1]["token_budget"])
    prefix = tuple(int(value) for value in row["trajectory_token_ids"][:current_budget])
    continuations = runner.continue_reasoning_batch(
        prompt=str(row["prompt"]),
        reasoning_prefix_ids=prefix,
        seeds=rollout_seeds,
        max_new_tokens=target_budget - current_budget,
        do_sample=True,
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
    )
    future_by_rollout: list[list[dict[str, Any]]] = [[] for _ in rollout_seeds]
    task = str(row.get("task", "math"))
    for future_index in range(checkpoint_index + 1, len(checkpoints)):
        future_budget = int(checkpoints[future_index]["token_budget"])
        future_deltas = [
            min(future_budget - current_budget, len(value.token_ids))
            for value in continuations
        ]
        future_prefixes = tuple(
            (*prefix, *value.token_ids[:delta])
            for value, delta in zip(continuations, future_deltas, strict=True)
        )
        future_finals = runner.finalize_prefix_batch(
            prompt=str(row["prompt"]),
            reasoning_prefix_ids=future_prefixes,
            seed=int(generation["finalization_seed"]),
            max_new_tokens=int(generation["max_finalization_tokens"]),
            task=task,
        )
        for rollout_index, (future_delta, future_final) in enumerate(
            zip(future_deltas, future_finals, strict=True)
        ):
            future_score = score_answer(
                future_final.text,
                str(row["gold_answer"]),
                task=task,
                require_boxed=task == "math",
            )
            future_by_rollout[rollout_index].append(
                {
                    "checkpoint_index": future_index,
                    "token_budget": future_budget,
                    "budget_reached": current_budget + future_delta,
                    "answer": future_score.extracted_answer,
                    "correct": future_score.correct,
                    "error": future_score.error,
                    "finalization_tokens": len(future_final.token_ids),
                    "finalization_ms": future_final.elapsed_ms,
                }
            )

    rollouts: list[dict[str, Any]] = []
    for rollout_index, (seed, continuation) in enumerate(
        zip(rollout_seeds, continuations, strict=True)
    ):
        future_checkpoints = future_by_rollout[rollout_index]
        short_payload = future_checkpoints[0]
        long_payload = future_checkpoints[1] if long_budget is not None else None
        rollouts.append(
            {
                "rollout_seed": seed,
                "continuation_tokens": len(continuation.token_ids),
                "continuation_ms": continuation.elapsed_ms,
                "natural_termination": continuation.natural_termination,
                "short": short_payload,
                "long": long_payload,
                "future_checkpoints": future_checkpoints,
            }
        )

    return {
        "item_id": row["item_id"],
        "trajectory_seed": row["seed"],
        "checkpoint_index": checkpoint_index,
        "current_budget": current_budget,
        "current_correct": checkpoint["stop_correct"],
        "realized_short_correct": checkpoint["short_correct"],
        "realized_long_correct": checkpoint["long_correct"],
        "rollouts": rollouts,
    }


def summarize_reliability(
    records: list[dict[str, Any]], *, config_hash: str, input_hash: str
) -> dict[str, Any]:
    short_outcomes = [bool(run["short"]["correct"]) for row in records for run in row["rollouts"]]
    short_extracted = [
        run["short"]["answer"] is not None
        for row in records
        for run in row["rollouts"]
    ]
    long_runs = [
        run["long"]
        for row in records
        for run in row["rollouts"]
        if run["long"] is not None
    ]
    long_outcomes = [bool(run["correct"]) for run in long_runs]
    short_successes = sum(short_outcomes)

    majority_matches = 0
    realized_count = 0
    within_prefix_agreements: list[float] = []
    short_cluster_rows = []
    extraction_cluster_rows = []
    damage_cluster_rows = []
    repair_cluster_rows = []
    within_cluster_rows = []
    realized_cluster_rows = []
    for row in records:
        outcomes = [bool(run["short"]["correct"]) for run in row["rollouts"]]
        for run in row["rollouts"]:
            short_cluster_rows.append(
                {"item_id": row["item_id"], "value": float(run["short"]["correct"])}
            )
            extraction_cluster_rows.append(
                {
                    "item_id": row["item_id"],
                    "value": float(run["short"]["answer"] is not None),
                }
            )
            if row["current_correct"]:
                damage_cluster_rows.append(
                    {
                        "item_id": row["item_id"],
                        "value": float(not run["short"]["correct"]),
                    }
                )
            else:
                repair_cluster_rows.append(
                    {
                        "item_id": row["item_id"],
                        "value": float(run["short"]["correct"]),
                    }
                )
        majority = sum(outcomes) * 2 >= len(outcomes)
        within_agreement = sum(value == majority for value in outcomes) / len(outcomes)
        within_prefix_agreements.append(within_agreement)
        within_cluster_rows.append(
            {"item_id": row["item_id"], "value": within_agreement}
        )
        if row["realized_short_correct"] is not None:
            realized_count += 1
            match = bool(row["realized_short_correct"]) == majority
            majority_matches += match
            realized_cluster_rows.append(
                {"item_id": row["item_id"], "value": float(match)}
            )

    def mean_statistic(sample: list[dict[str, Any]]) -> float:
        return sum(row["value"] for row in sample) / len(sample)
    short_ci = item_cluster_bootstrap(short_cluster_rows, mean_statistic)
    extraction_ci = item_cluster_bootstrap(extraction_cluster_rows, mean_statistic)
    within_ci = item_cluster_bootstrap(within_cluster_rows, mean_statistic)
    realized_ci = item_cluster_bootstrap(realized_cluster_rows, mean_statistic)
    damage_ci = (
        item_cluster_bootstrap(damage_cluster_rows, mean_statistic)
        if damage_cluster_rows
        else None
    )
    repair_ci = (
        item_cluster_bootstrap(repair_cluster_rows, mean_statistic)
        if repair_cluster_rows
        else None
    )

    return {
        "status": "ok",
        "config_hash": config_hash,
        "input_hash": input_hash,
        "prefix_count": len(records),
        "rollout_count": len(short_outcomes),
        "short_correct_rate": short_successes / len(short_outcomes),
        "short_correct_item_cluster_ci95": short_ci,
        "short_extraction_rate": sum(short_extracted) / len(short_extracted),
        "short_extraction_item_cluster_ci95": extraction_ci,
        "long_correct_rate": sum(long_outcomes) / len(long_outcomes) if long_outcomes else None,
        "negative_flip_item_cluster_ci95": damage_ci,
        "positive_flip_item_cluster_ci95": repair_ci,
        "mean_within_prefix_majority_agreement": sum(within_prefix_agreements)
        / len(within_prefix_agreements),
        "within_prefix_agreement_item_cluster_ci95": within_ci,
        "realized_short_vs_majority_agreement": majority_matches / realized_count,
        "realized_vs_majority_item_cluster_ci95": realized_ci,
    }

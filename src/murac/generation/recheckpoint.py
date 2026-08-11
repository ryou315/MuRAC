"""Re-finalize frozen reasoning trajectories at semantic checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from murac.evaluation.scoring import score_answer
from murac.generation.checkpoints import (
    semantic_checkpoint_specs,
    sentence_checkpoint_specs,
)
from murac.generation.m1_collect import _checkpoint_budgets, _summarize
from murac.generation.model_runner import CheckpointModelRunner
from murac.hashing import sha256_file, sha256_json, sha256_text
from murac.reproducibility import (
    atomic_write_json,
    atomic_write_text,
    git_commit,
    shard_values,
)


def _transition_annotations(rows: list[dict[str, Any]]) -> None:
    for index, row in enumerate(rows):
        short = rows[index + 1]["stop_correct"] if index + 1 < len(rows) else None
        long = rows[index + 2]["stop_correct"] if index + 2 < len(rows) else None
        row["short_correct"] = short
        row["long_correct"] = long
        row["damage_short"] = bool(row["stop_correct"] and not short) if short is not None else None
        row["damage_long"] = bool(row["stop_correct"] and not long) if long is not None else None
        row["repair_short"] = bool(not row["stop_correct"] and short) if short is not None else None
        row["repair_long"] = bool(not row["stop_correct"] and long) if long is not None else None


def _semantic_checkpoint_rows(
    row: dict[str, Any],
    *,
    runner: CheckpointModelRunner,
    schedule: dict[str, Any],
    generation: dict[str, Any],
) -> list[dict[str, Any]]:
    token_ids = tuple(int(value) for value in row["trajectory_token_ids"])
    mode = str(schedule.get("mode", "semantic-boundary"))
    if mode == "semantic-boundary":
        specs = semantic_checkpoint_specs(
            token_ids,
            schedule["minimum_budgets"],
            decode=lambda values: runner.tokenizer.decode(values, skip_special_tokens=True),
            maximum_delay=int(schedule["maximum_delay"]),
        )
    elif mode == "sentence-boundary":
        specs = sentence_checkpoint_specs(
            token_ids,
            decode=lambda values: runner.tokenizer.decode(values, skip_special_tokens=True),
            minimum_tokens_between_boundaries=int(
                schedule.get("minimum_tokens_between_boundaries", 1)
            ),
        )
    elif mode == "fixed-token":
        specs = tuple(
            {
                "token_budget": budget,
                "requested_budget": budget,
                "boundary_type": "fixed-token",
                "boundary_fallback": False,
            }
            for budget in _checkpoint_budgets(
                len(token_ids), tuple(int(value) for value in schedule["budgets"])
            )
        )
    else:
        raise ValueError(
            "checkpoint schedule mode must be semantic-boundary, sentence-boundary, or fixed-token"
        )
    checkpoint_rows = []
    task = str(row.get("task", "math"))
    for index, spec in enumerate(specs):
        budget = int(spec["token_budget"])
        prefix = token_ids[:budget]
        finalizer = (
            runner.finalize_prefix_inline
            if str(generation.get("finalization_mode", "new-user-turn")) == "same-assistant-inline"
            else runner.finalize_prefix
        )
        finalization = finalizer(
            prompt=str(row["prompt"]),
            reasoning_prefix_ids=prefix,
            seed=int(generation["finalization_seed"]),
            max_new_tokens=int(generation["max_finalization_tokens"]),
            task=task,
        )
        score = score_answer(
            finalization.text,
            str(row["gold_answer"]),
            task=task,
            require_boxed=task == "math",
        )
        checkpoint_rows.append(
            {
                "checkpoint_index": index,
                **spec,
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
    _transition_annotations(checkpoint_rows)
    return checkpoint_rows


def recheckpoint_m1(config: dict[str, Any]) -> dict[str, Any]:
    """Reuse exact base trajectories and apply a causal semantic schedule."""

    input_path = Path(config["input_records"])
    source_rows = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    execution = config.get("execution", {})
    shard_index = int(execution.get("shard_index", 0))
    shard_count = int(execution.get("shard_count", 1))
    rows = shard_values(
        source_rows,
        shard_index=shard_index,
        shard_count=shard_count,
    )
    if not rows:
        raise RuntimeError("semantic checkpoint shard contains no trajectories")
    model_config = config["model"]
    runner = CheckpointModelRunner(
        model_id=str(model_config["id"]),
        revision=str(model_config["revision"]),
        device=str(model_config.get("device", "cuda:0")),
        dtype=str(model_config.get("dtype", "bfloat16")),
        local_files_only=bool(model_config.get("local_files_only", False)),
    )
    output_dir = Path(config["output_dir"])
    item_dir = output_dir / "items"
    item_dir.mkdir(parents=True, exist_ok=True)
    config_hash = sha256_json(config)
    input_hash = sha256_file(input_path)
    completed = []
    for row in rows:
        path = item_dir / f"{row['item_id']}-seed{row['seed']}.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            unchanged = (
                previous.get("config_hash") == config_hash
                and previous.get("source_input_hash") == input_hash
            )
            if not unchanged:
                raise RuntimeError(f"refusing to reuse stale semantic output: {path}")
            completed.append(path)
            continue
        checkpoints = _semantic_checkpoint_rows(
            row,
            runner=runner,
            schedule=config["checkpoint_schedule"],
            generation=config["generation"],
        )
        payload = {
            key: value
            for key, value in row.items()
            if key not in {"config_hash", "run_id", "code_commit", "checkpoints"}
        }
        atomic_write_json(
            path,
            {
                **payload,
                "run_id": str(config["run_id"]),
                "config_hash": config_hash,
                "source_input_hash": input_hash,
                "source_record_id": f"{row['item_id']}-seed{row['seed']}",
                "checkpoint_schedule": str(config["checkpoint_schedule"]["mode"]),
                "code_commit": git_commit(),
                "checkpoints": checkpoints,
            },
        )
        completed.append(path)

    result_rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(completed)]
    atomic_write_text(
        output_dir / "m1_records.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in result_rows),
    )
    summary = {
        **_summarize(result_rows, config_hash=config_hash),
        "source_input_hash": input_hash,
        "checkpoint_schedule": str(config["checkpoint_schedule"]["mode"]),
        "boundary_type_counts": {
            name: sum(
                checkpoint["boundary_type"] == name
                for row in result_rows
                for checkpoint in row["checkpoints"]
            )
            for name in sorted(
                {
                    checkpoint["boundary_type"]
                    for row in result_rows
                    for checkpoint in row["checkpoints"]
                }
            )
        },
        "fallback_count": sum(
            bool(checkpoint["boundary_fallback"])
            for row in result_rows
            for checkpoint in row["checkpoints"]
        ),
        "shard_index": shard_index,
        "shard_count": shard_count,
    }
    atomic_write_json(output_dir / "summary.json", summary)
    return summary

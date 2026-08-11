"""Near-native answer-consistency stopping on sentence-like partial chains."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from murac.evaluation.replay import summarize_policy_rows, trajectory_outcome
from murac.evaluation.split_selection import select_evaluation_records
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit
from murac.statistics.cluster_bootstrap import item_cluster_bootstrap


def choose_consistent_answer_stop(answers: list[str | None], *, threshold: int = 3) -> int:
    """Return the first index reaching ``threshold`` identical consecutive answers."""

    if threshold <= 0 or not answers:
        raise ValueError("answers must be non-empty and threshold must be positive")
    last: str | None = None
    count = 0
    for index, answer in enumerate(answers):
        normalized = None if answer is None else str(answer).strip()
        if normalized and normalized == last:
            count += 1
        elif normalized:
            last = normalized
            count = 1
        else:
            last = None
            count = 0
        if count >= threshold:
            return index
    return len(answers) - 1


def answer_consistency_outcome(
    trajectory: dict[str, Any],
    *,
    stop_index: int,
    method: str,
) -> dict[str, Any]:
    """Build an outcome while charging every answer probe used online."""

    outcome = trajectory_outcome(trajectory, stop_index=stop_index, method=method)
    checkpoints = trajectory["checkpoints"]
    cumulative_finalization_tokens = sum(
        int(checkpoint["finalization_tokens"])
        for checkpoint in checkpoints[: stop_index + 1]
    )
    return {
        **outcome,
        "finalization_tokens": cumulative_finalization_tokens,
        "total_tokens": int(outcome["reasoning_tokens"]) + cumulative_finalization_tokens,
        "answer_probe_count": stop_index + 1,
    }


def mean_row_interval(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    """Item-clustered mean interval for baseline-specific accounting fields."""

    samples = [{"item_id": row["item_id"], "value": float(row[key])} for row in rows]

    def statistic(values: list[dict[str, Any]]) -> float:
        return sum(float(value["value"]) for value in values) / len(values)

    return item_cluster_bootstrap(samples, statistic)


def evaluate_answer_consistency(config: dict[str, Any]) -> dict[str, Any]:
    trajectories = [
        json.loads(line)
        for line in Path(config["trajectory_records"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trajectories = select_evaluation_records(
        trajectories,
        evaluation_split=str(config.get("evaluation_split", "final_test")),
        validation_ratio=float(config.get("validation_ratio", 0.2)),
    )
    threshold = int(config.get("consecutive_answer_threshold", 3))
    method = str(config.get("method_name", "answer-consistency-near-native"))
    rows = []
    decisions = []
    for trajectory in trajectories:
        answers = [checkpoint.get("stop_answer") for checkpoint in trajectory["checkpoints"]]
        stop_index = choose_consistent_answer_stop(answers, threshold=threshold)
        normalized_window = [
            None if answer is None else str(answer).strip()
            for answer in answers[max(0, stop_index - threshold + 1) : stop_index + 1]
        ]
        threshold_reached = (
            len(normalized_window) == threshold
            and bool(normalized_window[0])
            and len(set(normalized_window)) == 1
        )
        rows.append(
            answer_consistency_outcome(
                trajectory,
                stop_index=stop_index,
                method=method,
            )
        )
        decisions.append(
            {
                "item_id": str(trajectory["item_id"]),
                "trajectory_seed": int(trajectory["seed"]),
                "stop_index": stop_index,
                "stop_answer": answers[stop_index],
                "threshold_reached": threshold_reached,
                "checkpoint_count": len(answers),
            }
        )
    output_dir = Path(config["output_dir"])
    atomic_write_text(
        output_dir / "policy_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )
    atomic_write_text(
        output_dir / "decision_rows.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in decisions),
    )
    report = {
        "status": "ok",
        "code_commit": git_commit(),
        "method": method,
        "consecutive_answer_threshold": threshold,
        "decision_signal_uses_gold_labels": False,
        "token_accounting": (
            "reasoning prefix plus every greedy answer-readout output through the decision"
        ),
        "summary": summarize_policy_rows(rows),
        "answer_probe_count": mean_row_interval(rows, "answer_probe_count"),
        "cumulative_finalization_tokens": mean_row_interval(rows, "finalization_tokens"),
        "threshold_reached_rate": sum(row["threshold_reached"] for row in decisions)
        / len(decisions),
        "implementation_fidelity": config["implementation_fidelity"],
    }
    atomic_write_json(output_dir / "answer_consistency_report.json", report)
    return report

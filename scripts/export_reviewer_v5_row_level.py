"""Export redistributable reviewer-v5 row-level outcomes without raw text."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

POLICY_FIELDS = (
    "item_id",
    "trajectory_seed",
    "method",
    "correct",
    "full_budget_correct",
    "reasoning_tokens",
    "finalization_tokens",
    "total_tokens",
    "stop_index",
    "negative_flip_incident",
    "positive_flip_capture",
    "premature_stop_error",
    "prevented_full_budget_damage",
)

CHECKPOINT_FIELDS = (
    "checkpoint_index",
    "token_budget",
    "stop_correct",
    "finalization_tokens",
    "damage_short",
    "damage_long",
    "repair_short",
    "repair_long",
    "prefix_hash",
)

FORBIDDEN_KEYS = {
    "answer",
    "choices",
    "generated_text",
    "generation",
    "gold_answer",
    "options",
    "problem",
    "prompt",
    "question",
    "reasoning_text",
    "solution",
    "stop_answer",
    "stop_text",
    "trajectory_text",
    "trajectory_token_ids",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonl_rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"non-object JSONL row: {path}:{line_number}")
            yield value


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if set(row) - set(fieldnames):
                raise ValueError(f"unexpected output columns: {sorted(set(row) - set(fieldnames))}")
            writer.writerow(row)
            count += 1
    return count


def trajectory_rows(path: Path, *, family: str, job: str) -> Iterable[dict[str, Any]]:
    for record in jsonl_rows(path):
        checkpoints = record.get("checkpoints")
        if not isinstance(checkpoints, list):
            raise ValueError(f"missing checkpoints: {path}")
        for checkpoint in checkpoints:
            yield {
                "family": family,
                "job": job,
                "item_id": record["item_id"],
                "trajectory_seed": record["seed"],
                "trajectory_natural_termination": record[
                    "trajectory_natural_termination"
                ],
                **{field: checkpoint.get(field) for field in CHECKPOINT_FIELDS},
            }


def policy_rows(
    path: Path, *, family: str, job: str, variant: str, training_seed: int | str
) -> Iterable[dict[str, Any]]:
    for record in jsonl_rows(path):
        yield {
            "family": family,
            "job": job,
            "variant": variant,
            "training_seed": training_seed,
            **{field: record.get(field) for field in POLICY_FIELDS},
        }


def one_attempt_policy_path(seed_dir: Path) -> Path:
    matches = sorted(seed_dir.glob("attempt-*/evaluation/policy_rows.jsonl"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one accepted attempt under {seed_dir}, found {len(matches)}")
    return matches[0]


def export(results_root: Path, output_dir: Path) -> dict[str, Any]:
    results_root = results_root.resolve()
    output_dir = output_dir.resolve()
    sources: list[dict[str, Any]] = []
    outputs: dict[str, dict[str, Any]] = {}

    checkpoint_columns = (
        "family",
        "job",
        "item_id",
        "trajectory_seed",
        "trajectory_natural_termination",
        *CHECKPOINT_FIELDS,
    )
    policy_columns = (
        "family",
        "job",
        "variant",
        "training_seed",
        *POLICY_FIELDS,
    )

    def source_record(path: Path) -> None:
        sources.append(
            {
                "relative_path": path.resolve().relative_to(results_root).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )

    long_trajectory_paths = sorted(
        (results_root / "long-budget-data").glob(
            "*/trajectories/merged/m1_records.jsonl"
        )
    )
    if len(long_trajectory_paths) != 4:
        raise RuntimeError(
            "expected four long-budget trajectory files, "
            f"found {len(long_trajectory_paths)}"
        )
    for path in long_trajectory_paths:
        source_record(path)
    long_checkpoint_output = output_dir / "long_budget_checkpoint_outcomes.csv"
    long_checkpoint_count = write_csv(
        long_checkpoint_output,
        checkpoint_columns,
        (
            row
            for path in long_trajectory_paths
            for row in trajectory_rows(path, family="long_budget", job=path.parents[2].name)
        ),
    )

    confirmation_trajectory_paths = sorted(
        (results_root / "confirmation-data-gold-corrected").glob(
            "*/trajectories/merged/m1_records.jsonl"
        )
    )
    if len(confirmation_trajectory_paths) != 2:
        raise RuntimeError(
            "expected two corrected confirmation trajectory files, "
            f"found {len(confirmation_trajectory_paths)}"
        )
    for path in confirmation_trajectory_paths:
        source_record(path)
    confirmation_checkpoint_output = output_dir / "confirmation_checkpoint_outcomes.csv"
    confirmation_checkpoint_count = write_csv(
        confirmation_checkpoint_output,
        checkpoint_columns,
        (
            row
            for path in confirmation_trajectory_paths
            for row in trajectory_rows(
                path, family="confirmation_corrected", job=path.parents[2].name
            )
        ),
    )

    def export_policy_family(
        directory_name: str, family: str, output_name: str
    ) -> tuple[Path, int]:
        paths: list[tuple[Path, str, str, int]] = []
        family_root = results_root / directory_name
        for job_dir in sorted(path for path in family_root.iterdir() if path.is_dir()):
            for variant_dir in sorted(path for path in job_dir.iterdir() if path.is_dir()):
                for seed_dir in sorted(variant_dir.glob("seed-*")):
                    training_seed = int(seed_dir.name.removeprefix("seed-"))
                    path = one_attempt_policy_path(seed_dir)
                    paths.append((path, job_dir.name, variant_dir.name, training_seed))
                    source_record(path)
        output = output_dir / output_name
        count = write_csv(
            output,
            policy_columns,
            (
                row
                for path, job, variant, training_seed in paths
                for row in policy_rows(
                    path,
                    family=family,
                    job=job,
                    variant=variant,
                    training_seed=training_seed,
                )
            ),
        )
        return output, count

    long_policy_output, long_policy_count = export_policy_family(
        "long-budget-replays", "long_budget", "long_budget_policy_outcomes.csv"
    )
    confirmation_policy_output, confirmation_policy_count = export_policy_family(
        "confirmation-replays-gold-corrected",
        "confirmation_corrected",
        "confirmation_policy_outcomes.csv",
    )

    answer_root = results_root / "answer-consistency-near-native-v2" / "evaluation"
    answer_policy_source = answer_root / "policy_rows.jsonl"
    answer_decision_source = answer_root / "decision_rows.jsonl"
    source_record(answer_policy_source)
    source_record(answer_decision_source)
    answer_policy_output = output_dir / "answer_consistency_policy_outcomes.csv"
    answer_policy_count = write_csv(
        answer_policy_output,
        policy_columns,
        policy_rows(
            answer_policy_source,
            family="answer_consistency",
            job="math500-qwen3-8b",
            variant="rule-faithful-adaptation",
            training_seed="not_applicable",
        ),
    )
    answer_decision_columns = (
        "family",
        "job",
        "item_id",
        "trajectory_seed",
        "checkpoint_count",
        "stop_index",
        "threshold_reached",
    )
    answer_decision_output = output_dir / "answer_consistency_decisions.csv"
    answer_decision_count = write_csv(
        answer_decision_output,
        answer_decision_columns,
        (
            {
                "family": "answer_consistency",
                "job": "math500-qwen3-8b",
                **{field: record.get(field) for field in answer_decision_columns[2:]},
            }
            for record in jsonl_rows(answer_decision_source)
        ),
    )

    for path, count in (
        (long_checkpoint_output, long_checkpoint_count),
        (confirmation_checkpoint_output, confirmation_checkpoint_count),
        (long_policy_output, long_policy_count),
        (confirmation_policy_output, confirmation_policy_count),
        (answer_policy_output, answer_policy_count),
        (answer_decision_output, answer_decision_count),
    ):
        outputs[path.name] = {
            "rows": count,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    expected_counts = {
        # Natural terminations yield fewer stored checkpoints than the
        # nominal budget grid. Policy ledgers contain every replayed method,
        # not only the full-vs-disabled comparison used in the main table.
        "long_budget_checkpoint_outcomes.csv": 11928,
        "confirmation_checkpoint_outcomes.csv": 3114,
        "long_budget_policy_outcomes.csv": 89600,
        "confirmation_policy_outcomes.csv": 40000,
        "answer_consistency_policy_outcomes.csv": 1000,
        "answer_consistency_decisions.csv": 1000,
    }
    observed_counts = {name: value["rows"] for name, value in outputs.items()}
    if observed_counts != expected_counts:
        raise RuntimeError(f"row-count contract failed: {observed_counts}")

    manifest = {
        "status": "ok",
        "description": (
            "Redistributable derived outcomes; raw benchmark and generation "
            "content excluded."
        ),
        "forbidden_content_keys": sorted(FORBIDDEN_KEYS),
        "sources": sorted(sources, key=lambda value: value["relative_path"]),
        "outputs": outputs,
    }
    manifest_path = output_dir / "ROW_LEVEL_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = export(args.results_root, args.output_dir)
    print(json.dumps({"status": manifest["status"], "outputs": manifest["outputs"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

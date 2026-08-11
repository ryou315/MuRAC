"""Freeze an outcome-blind, prospectively locked MATH-test confirmation cohort."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from murac.data.registry import DATASETS, DatasetItem, load_final_evaluation_items
from murac.hashing import sha256_file, sha256_text
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit


def select_cohort(
    candidates: list[DatasetItem],
    exclusions: list[DatasetItem],
    *,
    count: int,
    namespace: str,
) -> tuple[list[DatasetItem], int]:
    if count <= 0:
        raise ValueError("confirmation cohort count must be positive")
    excluded_questions = {sha256_text(item.question.strip()) for item in exclusions}
    eligible = [
        item for item in candidates if sha256_text(item.question.strip()) not in excluded_questions
    ]
    eligible.sort(key=lambda item: sha256_text(f"{namespace}\0{item.item_id}"))
    if len(eligible) < count:
        raise RuntimeError("not enough non-overlapping confirmation candidates")
    return eligible[:count], len(candidates) - len(eligible)


def freeze(protocol_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite frozen cohort: {output_path}")
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(protocol, dict) or int(protocol.get("schema_version", -1)) != 1:
        raise ValueError("unsupported confirmation selection protocol")
    candidates = load_final_evaluation_items(str(protocol["candidate_dataset"]), limit=None)
    exclusions = load_final_evaluation_items(str(protocol["exclusion_dataset"]), limit=None)
    selected, overlap_count = select_cohort(
        candidates,
        exclusions,
        count=int(protocol["selection_count"]),
        namespace=str(protocol["selection_namespace"]),
    )
    items = [
        {
            "item_id": item.item_id,
            "question_sha256": sha256_text(item.question.strip()),
            "level": item.metadata.get("level"),
            "type": item.metadata.get("type"),
        }
        for item in selected
    ]
    strata = Counter(f"{row['type']}|{row['level']}" for row in items)
    lock = {
        "status": "locked",
        "experiment_id": protocol["experiment_id"],
        "created_at_utc": datetime.now(UTC).isoformat(),
        "code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "selection_namespace": protocol["selection_namespace"],
        "selection_rule": "ascending SHA-256(namespace + NUL + item_id)",
        "selection_inputs": protocol["selection_inputs"],
        "selection_forbidden_inputs": protocol["selection_forbidden_inputs"],
        "candidate_dataset": {
            "key": protocol["candidate_dataset"],
            "repository": DATASETS[str(protocol["candidate_dataset"])].repository,
            "revision": DATASETS[str(protocol["candidate_dataset"])].revision,
            "split": DATASETS[str(protocol["candidate_dataset"])].source_split,
            "count": len(candidates),
        },
        "exclusion_dataset": {
            "key": protocol["exclusion_dataset"],
            "repository": DATASETS[str(protocol["exclusion_dataset"])].repository,
            "revision": DATASETS[str(protocol["exclusion_dataset"])].revision,
            "count": len(exclusions),
        },
        "exact_question_overlap_excluded": overlap_count,
        "selected_count": len(items),
        "stratum_counts": dict(sorted(strata.items())),
        "ordered_item_id_hash": sha256_text("\n".join(row["item_id"] for row in items)),
        "items": items,
    }
    atomic_write_json(output_path, lock)
    digest = sha256_file(output_path)
    atomic_write_text(output_path.with_suffix(output_path.suffix + ".sha256"), digest + "\n")
    return {**lock, "lock_path": str(output_path), "lock_sha256": digest}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = freeze(args.protocol.resolve(), args.output.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Fail-closed audit for one frozen model/task evaluation bundle."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CHECKPOINT_BUDGETS = (128, 256, 512, 1024)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise RuntimeError(f"artifact is empty: {path}")
    return rows


def require_clean_commits(rows: list[dict[str, Any]], *, source: str) -> list[str]:
    commits = sorted({str(row.get("code_commit", "")) for row in rows})
    if any(not value or value.endswith("-dirty") for value in commits):
        raise RuntimeError(f"{source} has absent or dirty code commits: {commits}")
    return commits


def audit_trajectories(
    path: Path,
    *,
    expected_items: int,
    dataset_revision: str,
    model_revision: str,
) -> tuple[dict[str, Any], set[tuple[str, int]]]:
    rows = read_jsonl(path)
    identities = [(str(row["item_id"]), int(row["seed"])) for row in rows]
    if len(identities) != len(set(identities)):
        raise RuntimeError("trajectory artifact contains duplicate item/seed rows")
    by_item: dict[str, set[int]] = defaultdict(set)
    for item_id, seed in identities:
        by_item[item_id].add(seed)
    if len(rows) != expected_items * 2 or len(by_item) != expected_items:
        raise RuntimeError(
            "trajectory count mismatch: "
            f"rows={len(rows)}, items={len(by_item)}, expected_items={expected_items}"
        )
    invalid_seeds = {item_id: seeds for item_id, seeds in by_item.items() if seeds != {0, 1}}
    if invalid_seeds:
        raise RuntimeError(f"items do not contain exactly seeds 0/1: {invalid_seeds}")
    if {str(row.get("derived_split")) for row in rows} != {"final_test"}:
        raise RuntimeError("trajectory rows are not exclusively final_test")
    if {str(row.get("dataset_revision")) for row in rows} != {dataset_revision}:
        raise RuntimeError("trajectory dataset revision differs from the frozen revision")
    if {str(row.get("model_revision")) for row in rows} != {model_revision}:
        raise RuntimeError("trajectory model revision differs from the frozen revision")
    commits = require_clean_commits(rows, source="trajectories")
    config_hashes = sorted({str(row.get("config_hash", "")) for row in rows})
    if any(len(value) != 64 for value in config_hashes):
        raise RuntimeError(f"trajectory config hashes are invalid: {config_hashes}")
    checkpoint_counts: Counter[int] = Counter()
    for row in rows:
        checkpoints = row.get("checkpoints")
        if not isinstance(checkpoints, list) or not checkpoints:
            raise RuntimeError("trajectory has no checkpoints")
        indexes = [int(value["checkpoint_index"]) for value in checkpoints]
        budgets = [int(value["token_budget"]) for value in checkpoints]
        if indexes != list(range(len(indexes))):
            raise RuntimeError("checkpoint indexes are not consecutive")
        if budgets != sorted(budgets) or len(budgets) != len(set(budgets)):
            raise RuntimeError(f"invalid checkpoint order: {budgets}")
        nonstandard = [value for value in budgets if value not in CHECKPOINT_BUDGETS]
        natural = bool(row.get("trajectory_natural_termination"))
        if nonstandard and (
            not natural or len(nonstandard) != 1 or nonstandard[0] != budgets[-1]
        ):
            raise RuntimeError(f"invalid natural-termination checkpoint: {budgets}")
        if budgets[-1] > CHECKPOINT_BUDGETS[-1]:
            raise RuntimeError(f"checkpoint exceeds the frozen maximum: {budgets}")
        checkpoint_counts[len(checkpoints)] += 1
    return (
        {
            "rows": len(rows),
            "items": len(by_item),
            "seeds": [0, 1],
            "derived_split": "final_test",
            "dataset_revision": dataset_revision,
            "model_revision": model_revision,
            "code_commits": commits,
            "config_hashes": config_hashes,
            "checkpoint_count_distribution": dict(sorted(checkpoint_counts.items())),
        },
        set(identities),
    )


def audit_features(path: Path, expected_identities: set[tuple[str, int]]) -> dict[str, Any]:
    rows = read_jsonl(path)
    identities = {
        (str(row["item_id"]), int(row["trajectory_seed"])) for row in rows
    }
    if len(rows) != len(identities):
        raise RuntimeError("feature manifest contains duplicate item/seed rows")
    if identities != expected_identities:
        raise RuntimeError("feature manifest and trajectory identities differ")
    commits = require_clean_commits(rows, source="features")
    input_hashes = sorted({str(row.get("input_hash", "")) for row in rows})
    if len(input_hashes) != 1 or len(input_hashes[0]) != 64:
        raise RuntimeError(f"feature input hashes are inconsistent: {input_hashes}")
    missing = [
        str(row.get("feature_file"))
        for row in rows
        if not Path(row["feature_file"]).is_file()
    ]
    if missing:
        raise RuntimeError(f"feature arrays are missing: {missing[:3]}")
    return {
        "rows": len(rows),
        "code_commits": commits,
        "input_hash": input_hashes[0],
    }


def load_policy_rows(root: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    paths = sorted(root.glob("*/policy_rows.jsonl")) + sorted(
        root.glob("*/baseline_rows.jsonl")
    )
    if not paths:
        raise FileNotFoundError(f"no policy rows under {root}")
    for path in paths:
        for row in read_jsonl(path):
            method = str(row["method"])
            key = (method, str(row["item_id"]), int(row["trajectory_seed"]))
            if key in seen:
                continue
            seen.add(key)
            grouped[method].append(row)
    return dict(grouped)


def audit_policies(
    root: Path,
    comparison_path: Path,
    expected_identities: set[tuple[str, int]],
) -> dict[str, Any]:
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if str(comparison.get("status")) != "ok":
        raise RuntimeError("primary comparison status is not ok")
    commit = str(comparison.get("code_commit", ""))
    if not commit or commit.endswith("-dirty"):
        raise RuntimeError(f"primary comparison commit is absent or dirty: {commit}")
    methods = load_policy_rows(root)
    selected = [
        str(comparison["reference_method"]),
        *[str(value) for value in comparison["baseline_methods"]],
    ]
    summaries = {}
    for method in selected:
        if method not in methods:
            raise RuntimeError(f"selected policy method is missing: {method}")
        rows = methods[method]
        identities = {
            (str(row["item_id"]), int(row["trajectory_seed"])) for row in rows
        }
        if len(rows) != len(identities) or identities != expected_identities:
            raise RuntimeError(f"selected method has incomplete or duplicate rows: {method}")
        required = {
            "correct",
            "total_tokens",
            "negative_flip_incident",
            "premature_stop_error",
        }
        if any(not required.issubset(row) for row in rows):
            raise RuntimeError(f"selected method lacks required metrics: {method}")
        summaries[method] = {
            "rows": len(rows),
            "accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
            "mean_total_tokens": sum(float(row["total_tokens"]) for row in rows) / len(rows),
        }
    return {
        "comparison_commit": commit,
        "reference_method": comparison["reference_method"],
        "baseline_methods": comparison["baseline_methods"],
        "methods": summaries,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--expected-items", type=int, required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--feature-manifest", type=Path)
    parser.add_argument("--policy-root", type=Path)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trajectory_report, identities = audit_trajectories(
        args.trajectory,
        expected_items=args.expected_items,
        dataset_revision=args.dataset_revision,
        model_revision=args.model_revision,
    )
    report: dict[str, Any] = {"status": "ok", "trajectories": trajectory_report}
    if args.feature_manifest is not None:
        report["features"] = audit_features(args.feature_manifest, identities)
    if (args.policy_root is None) != (args.comparison is None):
        raise ValueError("policy-root and comparison must be supplied together")
    if args.policy_root is not None and args.comparison is not None:
        report["policies"] = audit_policies(args.policy_root, args.comparison, identities)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()

"""Fail-closed audit for the four frozen integrated serving reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from murac.reproducibility import atomic_write_json

METHODS = {
    "fixed-512",
    "murac-open-loop-v4",
    "reforc-c0.8",
    "lynx-c0.8",
    "fixed-1024",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def audit_system_reports(system_root: Path, expected_commit: str) -> dict[str, Any]:
    reports = {
        "qwen-batch1": system_root / "qwen3-8b" / "batch1",
        "qwen-concurrent4": system_root / "qwen3-8b" / "concurrent4",
        "deepseek-batch1": system_root / "deepseek-r1-distill-llama-8b" / "batch1",
        "deepseek-concurrent4": (system_root / "deepseek-r1-distill-llama-8b" / "concurrent4"),
    }
    audits: dict[str, Any] = {}
    item_sets: dict[str, set[str]] = {}
    for name, root in reports.items():
        report = json.loads((root / "systems_report.json").read_text(encoding="utf-8"))
        rows = _read_jsonl(root / "request_rows.jsonl")
        replicas = 4 if name.endswith("concurrent4") else 1
        if report["status"] != "ok" or report["code_commit"] != expected_commit:
            raise RuntimeError(f"{name} has invalid status or commit")
        if report["replicas"] != replicas or len(report["devices"]) != replicas:
            raise RuntimeError(f"{name} has invalid replica/device coverage")
        if len(rows) != 120 or report["request_count"] != 120:
            raise RuntimeError(f"{name} must contain 120 requests")
        if set(report["methods"]) != METHODS:
            raise RuntimeError(f"{name} does not contain the frozen method family")
        counts = {method: sum(row["policy"] == method for row in rows) for method in METHODS}
        if set(counts.values()) != {24}:
            raise RuntimeError(f"{name} method request counts are incomplete: {counts}")
        if not all(row["cache_preserved"] and row["cache_rebuild_count"] == 0 for row in rows):
            raise RuntimeError(f"{name} does not preserve KV cache")
        if not all(
            row["energy_joules"] is not None and row["power_sample_count"] >= 2 for row in rows
        ):
            raise RuntimeError(f"{name} contains incomplete energy sampling")
        if report["common_prefix_audit"]["status"] != "ok":
            raise RuntimeError(f"{name} failed common-prefix validation")
        item_sets[name] = set(report["item_ids"])
        audits[name] = {
            "status": "pass",
            "requests": len(rows),
            "replicas": replicas,
            "methods": counts,
            "minimum_power_samples": min(row["power_sample_count"] for row in rows),
            "maximum_cache_rebuilds": max(row["cache_rebuild_count"] for row in rows),
            "checkpoint_groups": report["common_prefix_audit"]["checkpoint_groups"],
        }
    if len({frozenset(values) for values in item_sets.values()}) != 1:
        raise RuntimeError("the four systems groups do not share one item set")
    return {
        "status": "pass",
        "expected_commit": expected_commit,
        "reports": audits,
        "shared_item_count": len(next(iter(item_sets.values()))),
        "total_requests": sum(row["requests"] for row in audits.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/system-v1/system_audit.json")
    )
    args = parser.parse_args()
    report = audit_system_reports(args.system_root, args.expected_commit)
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

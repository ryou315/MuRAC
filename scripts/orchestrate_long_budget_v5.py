"""Generate, merge, and featurize frozen 4096-token stress-test trajectories."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from murac.features.causalize import causalize_features
from murac.features.extract import merge_feature_shards
from murac.generation.m1_collect import merge_m1_shards
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, git_commit


def read_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(os.path.expandvars(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise TypeError(f"configuration must be a mapping: {path}")
    return value


def _status_ok(path: Path, *, expected: int | None = None) -> bool:
    if not path.is_file():
        return False
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "ok":
        return False
    return expected is None or int(value.get("trajectory_count", -1)) == expected


def ensure_start_gate(
    output_root: Path,
    *,
    revision: str,
    manifest_sha256: str,
    frozen_input_sha256: dict[str, str],
) -> dict[str, Any]:
    """Freeze code, protocol, and common-prefix inputs before long-horizon outcomes."""

    gate_path = output_root / "START_GATE.json"
    expected = {
        "status": "locked_before_long_budget_outcomes",
        "code_commit": revision,
        "manifest_sha256": manifest_sha256,
        "frozen_input_sha256": frozen_input_sha256,
    }
    if gate_path.is_file():
        value = json.loads(gate_path.read_text(encoding="utf-8"))
        if any(value.get(key) != expected_value for key, expected_value in expected.items()):
            raise RuntimeError("long-budget start gate mismatch")
        return value
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError("long-budget output root is non-empty without a start gate")
    output_root.mkdir(parents=True, exist_ok=True)
    value = {**expected, "created_at_utc": datetime.now(UTC).isoformat()}
    atomic_write_json(gate_path, value)
    return value


def _run_logged(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
) -> dict[str, Any]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        process = subprocess.run(
            command,
            cwd=cwd,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            check=False,
            text=True,
        )
    return {
        "command": command,
        "returncode": process.returncode,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }


def _worker(device: str, units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for unit in units:
        result = _run_logged(unit.pop("command"), **unit)
        result["device"] = device
        results.append(result)
        if result["returncode"] != 0:
            break
    return results


def _parallel_units(units: list[dict[str, Any]], devices: list[str]) -> list[dict[str, Any]]:
    assignments = {device: [] for device in devices}
    for index, unit in enumerate(units):
        assignments[devices[index % len(devices)]].append(unit)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [
            executor.submit(_worker, device, rows) for device, rows in assignments.items() if rows
        ]
        for future in concurrent.futures.as_completed(futures):
            results.extend(future.result())
    return results


def _resolved_collection(
    base: dict[str, Any], manifest: dict[str, Any], *, job_name: str
) -> dict[str, Any]:
    config = copy.deepcopy(base)
    config["run_id"] = f"{manifest['experiment_id']}-{job_name}"
    generation = config["generation"]
    generation["checkpoints"] = [int(value) for value in manifest["checkpoint_budgets"]]
    generation["max_reasoning_tokens"] = int(manifest["maximum_reasoning_tokens"])
    generation["trajectory_seeds"] = [int(value) for value in manifest["trajectory_seeds"]]
    generation["finalization_seed"] = int(manifest["finalization_seed"])
    return config


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def audit_common_prefixes(
    new_records: Path,
    frozen_records: Path,
    *,
    common_budgets: tuple[int, ...] = (128, 256, 512, 1024),
) -> dict[str, Any]:
    new = {(str(row["item_id"]), int(row["seed"])): row for row in _read_jsonl(new_records)}
    frozen = {(str(row["item_id"]), int(row["seed"])): row for row in _read_jsonl(frozen_records)}
    if set(new) != set(frozen):
        raise ValueError("long-budget and frozen v4 cohorts are not identical")
    comparisons = []
    mismatches = []
    for key in sorted(new):
        new_points = {int(row["token_budget"]): row for row in new[key]["checkpoints"]}
        old_points = {int(row["token_budget"]): row for row in frozen[key]["checkpoints"]}
        for budget in common_budgets:
            if budget not in old_points:
                continue
            comparison = {
                "item_id": key[0],
                "trajectory_seed": key[1],
                "budget": budget,
                "prefix_hash_match": (
                    budget in new_points
                    and new_points[budget]["prefix_hash"] == old_points[budget]["prefix_hash"]
                ),
                "stop_outcome_match": (
                    budget in new_points
                    and bool(new_points[budget]["stop_correct"])
                    == bool(old_points[budget]["stop_correct"])
                ),
                "stop_text_match": (
                    budget in new_points
                    and str(new_points[budget]["stop_text"]) == str(old_points[budget]["stop_text"])
                ),
            }
            comparisons.append(comparison)
            if not all(
                comparison[name]
                for name in ("prefix_hash_match", "stop_outcome_match", "stop_text_match")
            ):
                mismatches.append(comparison)
    return {
        "status": "ok" if not mismatches else "mismatch",
        "cohort_trajectory_count": len(new),
        "comparison_count": len(comparisons),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:100],
        "new_records": str(new_records),
        "new_sha256": sha256_file(new_records),
        "frozen_records": str(frozen_records),
        "frozen_sha256": sha256_file(frozen_records),
        "interpretation": (
            "Exact common-prefix identity is required before attributing differences at "
            "2048/4096 tokens to the extended horizon."
        ),
    }


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    frozen_root = Path(args.frozen_root).resolve()
    manifest = read_yaml(manifest_path)
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError("unsupported long-budget manifest schema")
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("long-budget generation requires a clean committed tree")
    manifest_sha256 = sha256_file(manifest_path)
    frozen_input_sha256 = {}
    for job_name, job in manifest["jobs"].items():
        frozen_records = frozen_root / job["frozen_trajectory_records"]
        if not frozen_records.is_file():
            raise FileNotFoundError(frozen_records)
        frozen_input_sha256[job_name] = sha256_file(frozen_records)
    gate = ensure_start_gate(
        output_root,
        revision=revision,
        manifest_sha256=manifest_sha256,
        frozen_input_sha256=frozen_input_sha256,
    )
    if args.lock_only:
        summary = {
            "status": "locked",
            "experiment_id": manifest["experiment_id"],
            "code_commit": revision,
            "manifest": str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "frozen_input_sha256": frozen_input_sha256,
            "start_gate": gate,
            "start_gate_sha256": sha256_file(output_root / "START_GATE.json"),
            "locked_at_utc": datetime.now(UTC).isoformat(),
        }
        atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
        return summary
    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one GPU device is required")
    shard_count = int(manifest["shard_count"])
    environment = os.environ.copy()
    source_path = str(repo_root / "src")
    environment["PYTHONPATH"] = (
        source_path
        if not environment.get("PYTHONPATH")
        else source_path + os.pathsep + environment["PYTHONPATH"]
    )
    protocol_dir = output_root / "protocol"
    log_dir = output_root / "orchestrator/logs"
    protocol_dir.mkdir(parents=True, exist_ok=True)

    collection_units = []
    resolved_jobs: dict[str, dict[str, Any]] = {}
    for job_name, job in manifest["jobs"].items():
        base = read_yaml(repo_root / job["base_collection_config"])
        config = _resolved_collection(base, manifest, job_name=job_name)
        config_path = protocol_dir / f"{job_name}-collection.json"
        atomic_write_json(config_path, config)
        resolved_jobs[job_name] = {"spec": job, "collection_config": config_path}
        for shard in range(shard_count):
            shard_dir = output_root / job_name / "trajectories" / f"shard-{shard}"
            if _status_ok(shard_dir / "summary.json"):
                continue
            device = devices[len(collection_units) % len(devices)]
            collection_units.append(
                {
                    "command": [
                        sys.executable,
                        "-m",
                        "murac.cli",
                        "collect-m1",
                        "--config",
                        str(config_path),
                        "--shard-index",
                        str(shard),
                        "--shard-count",
                        str(shard_count),
                        "--device",
                        device,
                        "--output-dir",
                        str(shard_dir),
                    ],
                    "cwd": repo_root,
                    "environment": environment,
                    "stdout_path": log_dir / f"collect-{job_name}-shard-{shard}.stdout.log",
                    "stderr_path": log_dir / f"collect-{job_name}-shard-{shard}.stderr.log",
                }
            )

    collection_results = _parallel_units(collection_units, devices) if collection_units else []
    collection_failures = [row for row in collection_results if row["returncode"] != 0]
    if collection_failures:
        summary = {
            "status": "collection_failed",
            "code_commit": revision,
            "failures": collection_failures,
            "collection_results": collection_results,
        }
        atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
        return summary

    prefix_audits = {}
    for job_name, resolved in resolved_jobs.items():
        job = resolved["spec"]
        shard_manifests = [
            output_root / job_name / "trajectories" / f"shard-{shard}/m1_records.jsonl"
            for shard in range(shard_count)
        ]
        merged_dir = output_root / job_name / "trajectories/merged"
        expected = int(job["expected_trajectories"])
        if not _status_ok(merged_dir / "summary.json", expected=expected):
            merge_m1_shards(shard_manifests, merged_dir)
        frozen_records = frozen_root / job["frozen_trajectory_records"]
        audit = audit_common_prefixes(merged_dir / "m1_records.jsonl", frozen_records)
        atomic_write_json(output_root / job_name / "common_prefix_audit.json", audit)
        prefix_audits[job_name] = audit
    prefix_failures = [name for name, audit in prefix_audits.items() if audit["status"] != "ok"]
    if prefix_failures:
        summary = {
            "status": "prefix_audit_failed",
            "code_commit": revision,
            "prefix_failures": prefix_failures,
            "prefix_audits": prefix_audits,
        }
        atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
        return summary

    feature_units = []
    for job_name, resolved in resolved_jobs.items():
        job = resolved["spec"]
        base = read_yaml(repo_root / job["base_feature_config"])
        base["run_id"] = f"{manifest['experiment_id']}-{job_name}-features"
        base["input_records"] = str(output_root / job_name / "trajectories/merged/m1_records.jsonl")
        config_path = protocol_dir / f"{job_name}-features.json"
        atomic_write_json(config_path, base)
        for shard in range(shard_count):
            shard_dir = output_root / job_name / "features/raw" / f"shard-{shard}"
            summary_path = shard_dir / "summary.json"
            if (
                summary_path.is_file()
                and json.loads(summary_path.read_text(encoding="utf-8")).get("status") == "ok"
            ):
                continue
            device = devices[len(feature_units) % len(devices)]
            feature_units.append(
                {
                    "command": [
                        sys.executable,
                        "-m",
                        "murac.cli",
                        "extract-features",
                        "--config",
                        str(config_path),
                        "--shard-index",
                        str(shard),
                        "--shard-count",
                        str(shard_count),
                        "--device",
                        device,
                        "--output-dir",
                        str(shard_dir),
                    ],
                    "cwd": repo_root,
                    "environment": environment,
                    "stdout_path": log_dir / f"features-{job_name}-shard-{shard}.stdout.log",
                    "stderr_path": log_dir / f"features-{job_name}-shard-{shard}.stderr.log",
                }
            )

    feature_results = _parallel_units(feature_units, devices) if feature_units else []
    feature_failures = [row for row in feature_results if row["returncode"] != 0]
    if feature_failures:
        summary = {
            "status": "features_failed",
            "code_commit": revision,
            "failures": feature_failures,
            "collection_results": collection_results,
            "feature_results": feature_results,
        }
        atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
        return summary

    final_jobs = {}
    for job_name, _resolved in resolved_jobs.items():
        raw_manifests = [
            output_root / job_name / "features/raw" / f"shard-{shard}/feature_manifest.jsonl"
            for shard in range(shard_count)
        ]
        merged_dir = output_root / job_name / "features/raw/merged"
        if not (merged_dir / "summary.json").is_file():
            merge_feature_shards(raw_manifests, merged_dir)
        causal_dir = output_root / job_name / "features/causal-4096"
        causal_config = {
            "run_id": f"{manifest['experiment_id']}-{job_name}-causal-4096",
            "input_manifest": str(merged_dir / "feature_manifest.jsonl"),
            "maximum_reasoning_tokens": int(manifest["maximum_reasoning_tokens"]),
            "output_dir": str(causal_dir),
        }
        atomic_write_json(protocol_dir / f"{job_name}-causalize.json", causal_config)
        if not (causal_dir / "summary.json").is_file():
            causalize_features(causal_config)
        final_jobs[job_name] = {
            "trajectory_records": str(
                output_root / job_name / "trajectories/merged/m1_records.jsonl"
            ),
            "trajectory_sha256": sha256_file(
                output_root / job_name / "trajectories/merged/m1_records.jsonl"
            ),
            "feature_manifest": str(causal_dir / "feature_manifest.jsonl"),
            "feature_manifest_sha256": sha256_file(causal_dir / "feature_manifest.jsonl"),
            "prefix_audit": prefix_audits[job_name],
        }

    summary = {
        "status": "ok",
        "experiment_id": manifest["experiment_id"],
        "code_commit": revision,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "frozen_input_sha256": frozen_input_sha256,
        "start_gate": gate,
        "start_gate_sha256": sha256_file(output_root / "START_GATE.json"),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "devices": devices,
        "collection_results": collection_results,
        "feature_results": feature_results,
        "jobs": final_jobs,
    }
    atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--frozen-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--gpu-devices", default="cuda:3,cuda:4,cuda:5,cuda:6,cuda:7")
    parser.add_argument(
        "--lock-only",
        action="store_true",
        help="Freeze provenance without executing generation or feature extraction.",
    )
    return parser


def main() -> int:
    summary = orchestrate(build_parser().parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] in {"ok", "locked"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

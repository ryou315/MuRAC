"""One-time-gated generation and features for the prospectively locked cohort."""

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


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(os.path.expandvars(path.read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def status_ok(path: Path, *, count_key: str | None = None, expected: int = 0) -> bool:
    if not path.is_file():
        return False
    value = read_json(path)
    if value.get("status") != "ok":
        return False
    return count_key is None or int(value.get(count_key, -1)) == expected


def ensure_start_gate(
    output_root: Path,
    *,
    revision: str,
    execution_manifest_sha256: str,
    cohort_lock_sha256: str,
) -> dict[str, Any]:
    gate_path = output_root / "START_GATE.json"
    expected = {
        "status": "locked_before_confirmation_outcomes",
        "code_commit": revision,
        "execution_manifest_sha256": execution_manifest_sha256,
        "cohort_lock_sha256": cohort_lock_sha256,
    }
    if gate_path.is_file():
        gate = read_json(gate_path)
        for key, value in expected.items():
            if gate.get(key) != value:
                raise RuntimeError(f"confirmation start gate mismatch: {key}")
        return gate
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError("confirmation output root is non-empty but has no start gate")
    output_root.mkdir(parents=True, exist_ok=True)
    gate = {**expected, "created_at_utc": datetime.now(UTC).isoformat()}
    atomic_write_json(gate_path, gate)
    return gate


def run_logged(unit: dict[str, Any]) -> dict[str, Any]:
    started = datetime.now(UTC).isoformat()
    unit["stdout"].parent.mkdir(parents=True, exist_ok=True)
    with (
        unit["stdout"].open("w", encoding="utf-8") as stdout,
        unit["stderr"].open("w", encoding="utf-8") as stderr,
    ):
        process = subprocess.run(
            unit["command"],
            cwd=unit["cwd"],
            env=unit["environment"],
            stdout=stdout,
            stderr=stderr,
            check=False,
            text=True,
        )
    return {
        "unit": unit["name"],
        "device": unit["device"],
        "returncode": process.returncode,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "stdout": str(unit["stdout"]),
        "stderr": str(unit["stderr"]),
    }


def worker(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for unit in units:
        results.append(run_logged(unit))
        if results[-1]["returncode"] != 0:
            break
    return results


def parallel(units: list[dict[str, Any]], devices: list[str]) -> list[dict[str, Any]]:
    assignments = {device: [] for device in devices}
    for index, unit in enumerate(units):
        assignments[devices[index % len(devices)]].append(unit)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [executor.submit(worker, rows) for rows in assignments.values() if rows]
        for future in concurrent.futures.as_completed(futures):
            results.extend(future.result())
    return results


def resolved_collection(
    base: dict[str, Any],
    manifest: dict[str, Any],
    *,
    model_key: str,
    lock_path: Path,
) -> dict[str, Any]:
    config = copy.deepcopy(base)
    config["run_id"] = f"{manifest['experiment_id']}-{model_key}-generation"
    config["dataset"] = {
        "key": "math_test_confirmation",
        "selection": "final_test",
        "limit": int(manifest["expected_items"]),
        "locked_item_ids_file": str(lock_path),
        "locked_item_ids_sha256": str(manifest["cohort_lock_sha256"]),
    }
    generation = config["generation"]
    frozen = manifest["generation"]
    generation["checkpoints"] = [int(value) for value in frozen["checkpoints"]]
    generation["max_reasoning_tokens"] = int(frozen["maximum_reasoning_tokens"])
    generation["trajectory_seeds"] = [int(value) for value in frozen["trajectory_seeds"]]
    generation["finalization_seed"] = int(frozen["finalization_seed"])
    return config


def failed_summary(
    output_root: Path,
    *,
    status: str,
    revision: str,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    failures = [row for row in results if row["returncode"] != 0]
    summary = {
        "status": status,
        "code_commit": revision,
        "failure_count": len(failures),
        "failures": failures,
        "results": results,
    }
    atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
    return summary


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("confirmation generation requires a clean committed tree")
    manifest_path = Path(args.manifest).resolve()
    manifest = read_yaml(manifest_path)
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError("unsupported confirmation execution schema")
    lock_path = repo_root / manifest["cohort_lock"]
    if sha256_file(lock_path) != manifest["cohort_lock_sha256"]:
        raise RuntimeError("confirmation cohort lock hash mismatch")
    lock = read_json(lock_path)
    if lock.get("status") != "locked" or int(lock.get("selected_count", -1)) != int(
        manifest["expected_items"]
    ):
        raise RuntimeError("confirmation cohort lock is invalid")
    output_root = Path(args.output_root).resolve()
    manifest_sha = sha256_file(manifest_path)
    gate = ensure_start_gate(
        output_root,
        revision=revision,
        execution_manifest_sha256=manifest_sha,
        cohort_lock_sha256=str(manifest["cohort_lock_sha256"]),
    )
    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one GPU device is required")
    environment = os.environ.copy()
    source_path = str(repo_root / "src")
    environment["PYTHONPATH"] = (
        source_path
        if not environment.get("PYTHONPATH")
        else source_path + os.pathsep + environment["PYTHONPATH"]
    )
    shard_count = int(manifest["shard_count"])
    protocol_dir = output_root / "protocol"
    log_dir = output_root / "orchestrator/logs"
    protocol_dir.mkdir(parents=True, exist_ok=True)

    jobs = {}
    collection_units = []
    for model_key, model in manifest["models"].items():
        base = read_yaml(repo_root / model["base_collection_config"])
        config = resolved_collection(base, manifest, model_key=model_key, lock_path=lock_path)
        config_path = protocol_dir / f"{model_key}-collection.json"
        atomic_write_json(config_path, config)
        jobs[model_key] = {"spec": model, "collection_config": config_path}
        for shard in range(shard_count):
            shard_dir = output_root / model_key / "trajectories" / f"shard-{shard}"
            if status_ok(shard_dir / "summary.json"):
                continue
            device = devices[len(collection_units) % len(devices)]
            collection_units.append(
                {
                    "name": f"collect-{model_key}-shard-{shard}",
                    "device": device,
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
                    "stdout": log_dir / f"collect-{model_key}-shard-{shard}.stdout.log",
                    "stderr": log_dir / f"collect-{model_key}-shard-{shard}.stderr.log",
                }
            )
    collection_results = parallel(collection_units, devices) if collection_units else []
    if any(row["returncode"] != 0 for row in collection_results):
        return failed_summary(
            output_root,
            status="collection_failed",
            revision=revision,
            results=collection_results,
        )

    expected = int(manifest["expected_trajectories_per_model"])
    for model_key in jobs:
        shard_paths = [
            output_root / model_key / "trajectories" / f"shard-{shard}/m1_records.jsonl"
            for shard in range(shard_count)
        ]
        merged_dir = output_root / model_key / "trajectories/merged"
        if not status_ok(
            merged_dir / "summary.json", count_key="trajectory_count", expected=expected
        ):
            merge_m1_shards(shard_paths, merged_dir)

    feature_units = []
    for model_key, resolved in jobs.items():
        base = read_yaml(repo_root / resolved["spec"]["base_feature_config"])
        base["run_id"] = f"{manifest['experiment_id']}-{model_key}-features"
        base["input_records"] = str(
            output_root / model_key / "trajectories/merged/m1_records.jsonl"
        )
        config_path = protocol_dir / f"{model_key}-features.json"
        atomic_write_json(config_path, base)
        for shard in range(shard_count):
            shard_dir = output_root / model_key / "features/raw" / f"shard-{shard}"
            if status_ok(shard_dir / "summary.json"):
                continue
            device = devices[len(feature_units) % len(devices)]
            feature_units.append(
                {
                    "name": f"features-{model_key}-shard-{shard}",
                    "device": device,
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
                    "stdout": log_dir / f"features-{model_key}-shard-{shard}.stdout.log",
                    "stderr": log_dir / f"features-{model_key}-shard-{shard}.stderr.log",
                }
            )
    feature_results = parallel(feature_units, devices) if feature_units else []
    if any(row["returncode"] != 0 for row in feature_results):
        return failed_summary(
            output_root,
            status="features_failed",
            revision=revision,
            results=feature_results,
        )

    final_jobs = {}
    for model_key in jobs:
        raw_manifests = [
            output_root / model_key / "features/raw" / f"shard-{shard}/feature_manifest.jsonl"
            for shard in range(shard_count)
        ]
        merged_dir = output_root / model_key / "features/raw/merged"
        if not (merged_dir / "summary.json").is_file():
            merge_feature_shards(raw_manifests, merged_dir)
        causal_dir = output_root / model_key / "features/causal-1024"
        causal_config = {
            "run_id": f"{manifest['experiment_id']}-{model_key}-causal-1024",
            "input_manifest": str(merged_dir / "feature_manifest.jsonl"),
            "maximum_reasoning_tokens": int(manifest["generation"]["maximum_reasoning_tokens"]),
            "output_dir": str(causal_dir),
        }
        atomic_write_json(protocol_dir / f"{model_key}-causalize.json", causal_config)
        if not (causal_dir / "summary.json").is_file():
            causalize_features(causal_config)
        records = output_root / model_key / "trajectories/merged/m1_records.jsonl"
        features = causal_dir / "feature_manifest.jsonl"
        final_jobs[model_key] = {
            "trajectory_records": str(records),
            "trajectory_sha256": sha256_file(records),
            "feature_manifest": str(features),
            "feature_manifest_sha256": sha256_file(features),
        }
    summary = {
        "status": "ok",
        "experiment_id": manifest["experiment_id"],
        "code_commit": revision,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "cohort_lock": str(lock_path),
        "cohort_lock_sha256": manifest["cohort_lock_sha256"],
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
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--gpu-devices", default="cuda:3,cuda:4,cuda:5,cuda:6,cuda:7")
    return parser


def main() -> int:
    summary = orchestrate(build_parser().parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

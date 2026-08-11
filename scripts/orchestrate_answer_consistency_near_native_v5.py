"""Run and audit the frozen near-native answer-consistency baseline."""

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

from murac.evaluation.answer_consistency import evaluate_answer_consistency
from murac.generation.m1_collect import merge_m1_shards
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, git_commit


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def ensure_start_gate(
    output_root: Path,
    *,
    revision: str,
    manifest_sha256: str,
    input_records_sha256: str,
) -> dict[str, Any]:
    gate_path = output_root / "START_GATE.json"
    expected = {
        "status": "locked_before_near_native_outcomes",
        "code_commit": revision,
        "manifest_sha256": manifest_sha256,
        "input_records_sha256": input_records_sha256,
    }
    if gate_path.is_file():
        value = read_json(gate_path)
        if any(value.get(key) != expected_value for key, expected_value in expected.items()):
            raise RuntimeError("near-native start gate mismatch")
        return value
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError("near-native output root is non-empty without a start gate")
    output_root.mkdir(parents=True, exist_ok=True)
    value = {**expected, "created_at_utc": datetime.now(UTC).isoformat()}
    atomic_write_json(gate_path, value)
    return value


def worker(unit: dict[str, Any]) -> dict[str, Any]:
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


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("near-native baseline requires a clean committed tree")
    manifest_path = Path(args.manifest).resolve()
    manifest = read_yaml(manifest_path)
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError("unsupported near-native baseline schema")
    frozen_root = Path(args.frozen_root).resolve()
    input_records = frozen_root / manifest["evaluation"]["input_records"]
    if not input_records.is_file():
        raise FileNotFoundError(input_records)
    output_root = Path(args.output_root).resolve()
    manifest_sha = sha256_file(manifest_path)
    input_sha = sha256_file(input_records)
    gate = ensure_start_gate(
        output_root,
        revision=revision,
        manifest_sha256=manifest_sha,
        input_records_sha256=input_sha,
    )
    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one GPU device is required")
    shard_count = int(manifest["evaluation"]["shard_count"])
    config = {
        "run_id": manifest["experiment_id"],
        "input_records": str(input_records),
        "model": {
            **copy.deepcopy(manifest["model"]),
            "device": devices[0],
        },
        "checkpoint_schedule": copy.deepcopy(manifest["checkpoint_schedule"]),
        "generation": copy.deepcopy(manifest["generation"]),
        "output_dir": str(output_root / "semantic/default"),
    }
    protocol_dir = output_root / "protocol"
    config_path = protocol_dir / "resolved_recheckpoint_config.json"
    atomic_write_json(config_path, config)
    if args.lock_only:
        summary = {
            "status": "locked",
            "experiment_id": manifest["experiment_id"],
            "code_commit": revision,
            "manifest": str(manifest_path),
            "manifest_sha256": manifest_sha,
            "input_records": str(input_records),
            "input_records_sha256": input_sha,
            "start_gate": gate,
            "start_gate_sha256": sha256_file(output_root / "START_GATE.json"),
            "resolved_recheckpoint_config": str(config_path),
            "resolved_recheckpoint_config_sha256": sha256_file(config_path),
            "locked_at_utc": datetime.now(UTC).isoformat(),
        }
        atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
        return summary
    environment = os.environ.copy()
    source_path = str(repo_root / "src")
    environment["PYTHONPATH"] = (
        source_path
        if not environment.get("PYTHONPATH")
        else source_path + os.pathsep + environment["PYTHONPATH"]
    )
    log_root = output_root / "orchestrator/logs"
    units = []
    skipped = []
    for shard in range(shard_count):
        shard_dir = output_root / "semantic" / f"shard-{shard}"
        summary_path = shard_dir / "summary.json"
        if summary_path.is_file() and read_json(summary_path).get("status") == "ok":
            skipped.append(shard)
            continue
        device = devices[shard % len(devices)]
        units.append(
            {
                "name": f"sentence-recheckpoint-shard-{shard}",
                "device": device,
                "command": [
                    sys.executable,
                    "-m",
                    "murac.cli",
                    "recheckpoint-m1",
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
                "stdout": log_root / f"shard-{shard}.stdout.log",
                "stderr": log_root / f"shard-{shard}.stderr.log",
            }
        )
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [executor.submit(worker, unit) for unit in units]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    failures = [row for row in results if row["returncode"] != 0]
    if failures:
        summary = {
            "status": "recheckpoint_failed",
            "code_commit": revision,
            "manifest_sha256": manifest_sha,
            "failure_count": len(failures),
            "failures": failures,
            "results": sorted(results, key=lambda row: row["unit"]),
        }
        atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
        return summary

    shard_paths = [
        output_root / "semantic" / f"shard-{shard}/m1_records.jsonl" for shard in range(shard_count)
    ]
    merged_dir = output_root / "semantic/merged"
    merged = merge_m1_shards(shard_paths, merged_dir)
    expected = int(manifest["evaluation"]["expected_trajectories"])
    if int(merged["trajectory_count"]) != expected:
        raise RuntimeError("near-native merge trajectory count mismatch")
    evaluation_config = {
        "trajectory_records": str(merged_dir / "m1_records.jsonl"),
        "evaluation_split": "final_test",
        "validation_ratio": 0.2,
        "consecutive_answer_threshold": int(manifest["policy"]["consecutive_answer_threshold"]),
        "method_name": manifest["policy"]["method_name"],
        "implementation_fidelity": manifest["implementation_fidelity"],
        "output_dir": str(output_root / "evaluation"),
    }
    atomic_write_json(protocol_dir / "resolved_evaluation_config.json", evaluation_config)
    report = evaluate_answer_consistency(evaluation_config)
    records_path = merged_dir / "m1_records.jsonl"
    report_path = output_root / "evaluation/answer_consistency_report.json"
    summary = {
        "status": "ok",
        "experiment_id": manifest["experiment_id"],
        "code_commit": revision,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "input_records": str(input_records),
        "input_records_sha256": input_sha,
        "start_gate": gate,
        "start_gate_sha256": sha256_file(output_root / "START_GATE.json"),
        "semantic_records": str(records_path),
        "semantic_records_sha256": sha256_file(records_path),
        "answer_consistency_report": str(report_path),
        "answer_consistency_report_sha256": sha256_file(report_path),
        "method_status": report["status"],
        "published_method": manifest["published_method"],
        "implementation_fidelity": manifest["implementation_fidelity"],
        "devices": devices,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "executed_shards": len(results),
        "skipped_shards": skipped,
        "results": sorted(results, key=lambda row: row["unit"]),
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
        help="Freeze provenance and write the resolved config without executing model inference.",
    )
    return parser


def main() -> int:
    result = orchestrate(build_parser().parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] in {"ok", "locked"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

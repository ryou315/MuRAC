"""Parallelize all frozen long-budget controller replays across available GPUs."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from murac.reproducibility import atomic_write_json, git_commit


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("manifest must be a mapping")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _completed_for_revision(
    unit_root: Path,
    *,
    code_commit: str,
    long_manifest_sha256: str,
    seed_manifest_sha256: str,
    long_data_code_commit: str,
    seed_experiment_code_commit: str,
) -> bool:
    for path in sorted(unit_root.glob("attempt-*/COMPLETED.json"), reverse=True):
        value = _read_json(path)
        if (
            value.get("status") == "ok"
            and value.get("code_commit") == code_commit
            and value.get("long_manifest_sha256") == long_manifest_sha256
            and value.get("seed_manifest_sha256") == seed_manifest_sha256
            and value.get("long_data_code_commit") == long_data_code_commit
            and value.get("seed_experiment_code_commit") == seed_experiment_code_commit
        ):
            return True
    return False


def _run(device: str, commands: list[tuple[str, list[str]]], root: Path) -> list[dict[str, Any]]:
    environment = os.environ.copy()
    repo_root = Path(__file__).resolve().parents[1]
    source_path = str(repo_root / "src")
    environment["PYTHONPATH"] = (
        source_path
        if not environment.get("PYTHONPATH")
        else source_path + os.pathsep + environment["PYTHONPATH"]
    )
    results = []
    for name, command in commands:
        logs = root / "orchestrator/logs"
        logs.mkdir(parents=True, exist_ok=True)
        stdout_path = logs / f"{name}.stdout.log"
        stderr_path = logs / f"{name}.stderr.log"
        with (
            stdout_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            process = subprocess.run(
                command,
                cwd=repo_root,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
                text=True,
            )
        result = {
            "unit": name,
            "device": device,
            "returncode": process.returncode,
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
        }
        results.append(result)
        if process.returncode != 0:
            break
    return results


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("long-budget replay orchestration requires a clean tree")
    long_manifest = _read_yaml(Path(args.long_manifest).resolve())
    seed_manifest = _read_yaml(Path(args.seed_manifest).resolve())
    long_manifest_sha256 = hashlib.sha256(
        Path(args.long_manifest).resolve().read_bytes()
    ).hexdigest()
    seed_manifest_sha256 = hashlib.sha256(
        Path(args.seed_manifest).resolve().read_bytes()
    ).hexdigest()
    long_summary = _read_json(
        Path(args.long_output_root).resolve() / "orchestrator/orchestration_summary.json"
    )
    seed_summary = _read_json(
        Path(args.seed_output_root).resolve() / "orchestrator/orchestration_summary.json"
    )
    if long_summary.get("status") != "ok" or seed_summary.get("status") != "ok":
        raise RuntimeError("long-budget data and seed-training pipelines must be complete")
    if long_summary.get("manifest_sha256") != long_manifest_sha256:
        raise RuntimeError("long-budget summary manifest hash mismatch")
    if seed_summary.get("manifest_sha256") != seed_manifest_sha256:
        raise RuntimeError("seed summary manifest hash mismatch")
    replay_root = Path(args.replay_output_root).resolve()
    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one GPU device is required")
    units = []
    skipped = []
    for job_name in long_manifest["jobs"]:
        for method in ("murac-full", "murac-damage-disabled"):
            for seed in seed_manifest["seeds"]:
                unit_root = replay_root / job_name / method / f"seed-{seed}"
                if _completed_for_revision(
                    unit_root,
                    code_commit=revision,
                    long_manifest_sha256=long_manifest_sha256,
                    seed_manifest_sha256=seed_manifest_sha256,
                    long_data_code_commit=str(long_summary["code_commit"]),
                    seed_experiment_code_commit=str(seed_summary["code_commit"]),
                ):
                    skipped.append(f"{job_name}__{method}__seed-{seed}")
                    continue
                name = f"{job_name}__{method}__seed-{seed}"
                units.append(
                    (
                        name,
                        [
                            sys.executable,
                            str(repo_root / "scripts/run_long_budget_replay_v5.py"),
                            "--long-manifest",
                            str(Path(args.long_manifest).resolve()),
                            "--seed-manifest",
                            str(Path(args.seed_manifest).resolve()),
                            "--long-output-root",
                            str(Path(args.long_output_root).resolve()),
                            "--seed-output-root",
                            str(Path(args.seed_output_root).resolve()),
                            "--replay-output-root",
                            str(replay_root),
                            "--job",
                            job_name,
                            "--method",
                            method,
                            "--seed",
                            str(seed),
                            "--device",
                            "DEVICE_PLACEHOLDER",
                        ],
                    )
                )
    assignments = {device: [] for device in devices}
    for index, (name, command) in enumerate(units):
        device = devices[index % len(devices)]
        command[command.index("DEVICE_PLACEHOLDER")] = device
        assignments[device].append((name, command))
    started = datetime.now(UTC).isoformat()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [
            executor.submit(_run, device, commands, replay_root)
            for device, commands in assignments.items()
            if commands
        ]
        for future in concurrent.futures.as_completed(futures):
            results.extend(future.result())
    failures = [row for row in results if row["returncode"] != 0]
    summary = {
        "status": "ok" if not failures else "failed",
        "code_commit": revision,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "long_manifest_sha256": long_manifest_sha256,
        "seed_manifest_sha256": seed_manifest_sha256,
        "long_data_code_commit": long_summary["code_commit"],
        "seed_experiment_code_commit": seed_summary["code_commit"],
        "planned_count": len(units),
        "executed_count": len(results),
        "skipped_count": len(skipped),
        "skipped_units": sorted(skipped),
        "failure_count": len(failures),
        "failures": failures,
        "results": sorted(results, key=lambda row: row["unit"]),
    }
    atomic_write_json(replay_root / "orchestrator/orchestration_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--long-manifest", required=True)
    parser.add_argument("--seed-manifest", required=True)
    parser.add_argument("--long-output-root", required=True)
    parser.add_argument("--seed-output-root", required=True)
    parser.add_argument("--replay-output-root", required=True)
    parser.add_argument("--gpu-devices", default="cuda:3,cuda:4,cuda:5,cuda:6,cuda:7")
    return parser


def main() -> int:
    summary = orchestrate(build_parser().parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

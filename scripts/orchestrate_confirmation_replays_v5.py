"""Resume-safe GPU orchestration for the prospectively locked confirmation."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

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


def completed_for_revision(unit_root: Path, expected: dict[str, Any]) -> bool:
    for path in sorted(unit_root.glob("attempt-*/COMPLETED.json"), reverse=True):
        value = read_json(path)
        if value.get("status") == "ok" and all(
            value.get(key) == expected_value for key, expected_value in expected.items()
        ):
            return True
    return False


def worker(device: str, units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    repo_root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    source_path = str(repo_root / "src")
    environment["PYTHONPATH"] = (
        source_path
        if not environment.get("PYTHONPATH")
        else source_path + os.pathsep + environment["PYTHONPATH"]
    )
    results = []
    for unit in units:
        unit["stdout"].parent.mkdir(parents=True, exist_ok=True)
        with (
            unit["stdout"].open("w", encoding="utf-8") as stdout,
            unit["stderr"].open("w", encoding="utf-8") as stderr,
        ):
            process = subprocess.run(
                unit["command"],
                cwd=repo_root,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
                text=True,
            )
        results.append(
            {
                "unit": unit["name"],
                "device": device,
                "returncode": process.returncode,
                "stdout": str(unit["stdout"]),
                "stderr": str(unit["stderr"]),
            }
        )
        if process.returncode != 0:
            break
    return results


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("confirmation replay orchestration requires a clean tree")
    execution_path = Path(args.execution_manifest).resolve()
    seed_path = Path(args.seed_manifest).resolve()
    execution = read_yaml(execution_path)
    seed_manifest = read_yaml(seed_path)
    execution_sha = sha256_file(execution_path)
    seed_sha = sha256_file(seed_path)
    confirmation_root = Path(args.confirmation_output_root).resolve()
    seed_root = Path(args.seed_output_root).resolve()
    replay_root = Path(args.replay_output_root).resolve()
    confirmation = read_json(confirmation_root / "orchestrator/orchestration_summary.json")
    seed_summary = read_json(seed_root / "orchestrator/orchestration_summary.json")
    if confirmation.get("status") != "ok" or seed_summary.get("status") != "ok":
        raise RuntimeError("confirmation data and seed training must complete first")
    if confirmation.get("code_commit") != revision:
        raise RuntimeError("confirmation replay must use the pre-outcome frozen code commit")
    if confirmation.get("manifest_sha256") != execution_sha:
        raise RuntimeError("confirmation execution manifest hash mismatch")
    if seed_summary.get("manifest_sha256") != seed_sha:
        raise RuntimeError("seed manifest hash mismatch")
    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one GPU device is required")
    expected = {
        "code_commit": revision,
        "confirmation_data_code_commit": confirmation["code_commit"],
        "seed_experiment_code_commit": seed_summary["code_commit"],
        "execution_manifest_sha256": execution_sha,
        "seed_manifest_sha256": seed_sha,
        "cohort_lock_sha256": execution["cohort_lock_sha256"],
    }
    units = []
    skipped = []
    log_root = replay_root / "orchestrator/logs"
    for model in execution["models"]:
        for method in ("murac-full", "murac-damage-disabled"):
            for seed in seed_manifest["seeds"]:
                name = f"{model}__{method}__seed-{seed}"
                unit_root = replay_root / model / method / f"seed-{seed}"
                if completed_for_revision(unit_root, expected):
                    skipped.append(name)
                    continue
                units.append(
                    {
                        "name": name,
                        "command": [
                            sys.executable,
                            str(repo_root / "scripts/run_confirmation_replay_v5.py"),
                            "--execution-manifest",
                            str(execution_path),
                            "--seed-manifest",
                            str(seed_path),
                            "--confirmation-output-root",
                            str(confirmation_root),
                            "--seed-output-root",
                            str(seed_root),
                            "--replay-output-root",
                            str(replay_root),
                            "--model",
                            str(model),
                            "--method",
                            method,
                            "--seed",
                            str(seed),
                            "--device",
                            "DEVICE_PLACEHOLDER",
                        ],
                        "stdout": log_root / f"{name}.stdout.log",
                        "stderr": log_root / f"{name}.stderr.log",
                    }
                )
    assignments = {device: [] for device in devices}
    for index, unit in enumerate(units):
        device = devices[index % len(devices)]
        unit["command"][unit["command"].index("DEVICE_PLACEHOLDER")] = device
        assignments[device].append(unit)
    started = datetime.now(UTC).isoformat()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [
            executor.submit(worker, device, rows) for device, rows in assignments.items() if rows
        ]
        for future in concurrent.futures.as_completed(futures):
            results.extend(future.result())
    failures = [row for row in results if row["returncode"] != 0]
    summary = {
        "status": "ok" if not failures else "failed",
        **expected,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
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
    parser.add_argument("--execution-manifest", required=True)
    parser.add_argument("--seed-manifest", required=True)
    parser.add_argument("--confirmation-output-root", required=True)
    parser.add_argument("--seed-output-root", required=True)
    parser.add_argument("--replay-output-root", required=True)
    parser.add_argument("--gpu-devices", default="cuda:3,cuda:4,cuda:5,cuda:6,cuda:7")
    return parser


def main() -> int:
    result = orchestrate(build_parser().parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

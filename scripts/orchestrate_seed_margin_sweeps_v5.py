"""Resume-safe GPU orchestration for frozen controller margin sweeps."""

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


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def completed_for_revision(
    unit_root: Path,
    *,
    code_commit: str,
    margin_manifest_sha256: str,
    seed_manifest_sha256: str,
    seed_experiment_code_commit: str,
) -> bool:
    for path in sorted(unit_root.glob("attempt-*/COMPLETED.json"), reverse=True):
        value = json.loads(path.read_text(encoding="utf-8"))
        if (
            value.get("status") == "ok"
            and value.get("code_commit") == code_commit
            and value.get("margin_manifest_sha256") == margin_manifest_sha256
            and value.get("seed_manifest_sha256") == seed_manifest_sha256
            and value.get("seed_experiment_code_commit") == seed_experiment_code_commit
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
        command = unit["command"]
        stdout_path = unit["stdout"]
        stderr_path = unit["stderr"]
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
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
        results.append(
            {
                "unit": unit["name"],
                "device": device,
                "returncode": process.returncode,
                "stdout": str(stdout_path),
                "stderr": str(stderr_path),
            }
        )
        if process.returncode != 0:
            break
    return results


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("margin sweep orchestration requires a clean tree")
    margin_path = Path(args.margin_manifest).resolve()
    seed_path = Path(args.seed_manifest).resolve()
    margin_manifest = read_yaml(margin_path)
    seed_manifest = read_yaml(seed_path)
    margin_sha = hashlib.sha256(margin_path.read_bytes()).hexdigest()
    seed_sha = hashlib.sha256(seed_path.read_bytes()).hexdigest()
    seed_output = Path(args.seed_output_root).resolve()
    seed_summary = json.loads(
        (seed_output / "orchestrator/orchestration_summary.json").read_text(encoding="utf-8")
    )
    if seed_summary.get("status") != "ok" or seed_summary.get("manifest_sha256") != seed_sha:
        raise RuntimeError("matching seed-training orchestration must complete first")
    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one GPU device is required")
    output_root = Path(args.output_root).resolve()
    log_root = output_root / "orchestrator/logs"
    units = []
    skipped = []
    for model in seed_manifest["models"]:
        for method in margin_manifest["methods"]:
            for seed in seed_manifest["seeds"]:
                name = f"{model}__{method}__seed-{seed}"
                unit_root = output_root / model / method / f"seed-{seed}"
                if completed_for_revision(
                    unit_root,
                    code_commit=revision,
                    margin_manifest_sha256=margin_sha,
                    seed_manifest_sha256=seed_sha,
                    seed_experiment_code_commit=str(seed_summary["code_commit"]),
                ):
                    skipped.append(name)
                    continue
                units.append(
                    {
                        "name": name,
                        "command": [
                            sys.executable,
                            str(repo_root / "scripts/run_seed_margin_sweep_v5.py"),
                            "--margin-manifest",
                            str(margin_path),
                            "--seed-manifest",
                            str(seed_path),
                            "--seed-output-root",
                            str(seed_output),
                            "--output-root",
                            str(output_root),
                            "--model",
                            str(model),
                            "--method",
                            str(method),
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
        "code_commit": revision,
        "seed_experiment_code_commit": seed_summary["code_commit"],
        "margin_manifest_sha256": margin_sha,
        "seed_manifest_sha256": seed_sha,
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
    atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin-manifest", required=True)
    parser.add_argument("--seed-manifest", required=True)
    parser.add_argument("--seed-output-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--gpu-devices", default="cuda:3,cuda:4,cuda:5,cuda:6,cuda:7")
    return parser


def main() -> int:
    result = orchestrate(build_parser().parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

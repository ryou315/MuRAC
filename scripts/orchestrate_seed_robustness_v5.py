"""Resume-safe parallel orchestration for v5 seed-robustness units."""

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

GPU_METHODS = (
    "murac-full",
    "murac-damage-disabled",
    "reforc-common-framework-adaptation",
)
CPU_METHODS = ("simple-probe",)


def read_manifest(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("seed robustness manifest must be a mapping")
    return value


def completed_for_revision(
    unit_root: Path,
    *,
    code_commit: str,
    manifest_sha256: str,
) -> bool:
    for path in sorted(unit_root.glob("attempt-*/COMPLETED.json"), reverse=True):
        value = json.loads(path.read_text(encoding="utf-8"))
        if (
            value.get("status") == "ok"
            and value.get("code_commit") == code_commit
            and value.get("manifest_sha256") == manifest_sha256
        ):
            return True
    return False


def run_unit(
    *,
    repo_root: Path,
    manifest: Path,
    model: str,
    method: str,
    seed: int,
    device: str,
    frozen_root: Path,
    output_root: Path,
    log_root: Path,
) -> dict[str, Any]:
    unit_name = f"{model}__{method}__seed-{seed}"
    started = datetime.now(UTC).isoformat()
    command = [
        sys.executable,
        str(repo_root / "scripts/run_seed_robustness_v5.py"),
        "--manifest",
        str(manifest),
        "--model",
        model,
        "--method",
        method,
        "--seed",
        str(seed),
        "--device",
        device,
        "--frozen-root",
        str(frozen_root),
        "--output-root",
        str(output_root),
    ]
    environment = os.environ.copy()
    source_path = str(repo_root / "src")
    environment["PYTHONPATH"] = (
        source_path
        if not environment.get("PYTHONPATH")
        else source_path + os.pathsep + environment["PYTHONPATH"]
    )
    log_root.mkdir(parents=True, exist_ok=True)
    stdout_path = log_root / f"{unit_name}.stdout.log"
    stderr_path = log_root / f"{unit_name}.stderr.log"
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
    return {
        "unit": unit_name,
        "model": model,
        "method": method,
        "seed": seed,
        "device": device,
        "returncode": process.returncode,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }


def _device_worker(device: str, units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for unit in units:
        results.append(run_unit(device=device, **unit))
        if results[-1]["returncode"] != 0:
            break
    return results


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = Path(args.manifest).resolve()
    frozen_root = Path(args.frozen_root).resolve()
    output_root = Path(args.output_root).resolve()
    log_root = output_root / "orchestrator" / "logs"
    manifest = read_manifest(manifest_path)
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("orchestration requires a clean committed source tree")

    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    models = list(manifest["models"])
    seeds = [int(value) for value in manifest["seeds"]]
    common = {
        "repo_root": repo_root,
        "manifest": manifest_path,
        "frozen_root": frozen_root,
        "output_root": output_root,
        "log_root": log_root,
    }
    gpu_units = []
    cpu_units = []
    skipped = []
    for model in models:
        for method in (*GPU_METHODS, *CPU_METHODS):
            for seed in seeds:
                unit_root = output_root / model / method / f"seed-{seed}"
                unit_name = f"{model}__{method}__seed-{seed}"
                if completed_for_revision(
                    unit_root,
                    code_commit=revision,
                    manifest_sha256=manifest_sha,
                ):
                    skipped.append(unit_name)
                    continue
                unit = {**common, "model": model, "method": method, "seed": seed}
                (cpu_units if method in CPU_METHODS else gpu_units).append(unit)

    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if gpu_units and not devices:
        raise ValueError("at least one GPU device is required")
    assignments = {device: [] for device in devices}
    for index, unit in enumerate(gpu_units):
        assignments[devices[index % len(devices)]].append(unit)

    started = datetime.now(UTC).isoformat()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(devices) + max(1, int(args.cpu_workers))
    ) as executor:
        futures = [
            executor.submit(_device_worker, device, units)
            for device, units in assignments.items()
            if units
        ]
        for index in range(max(1, int(args.cpu_workers))):
            shard = cpu_units[index :: max(1, int(args.cpu_workers))]
            if shard:
                futures.append(executor.submit(_device_worker, "cpu", shard))
        for future in concurrent.futures.as_completed(futures):
            results.extend(future.result())

    failures = [row for row in results if int(row["returncode"]) != 0]
    summary = {
        "status": "ok" if not failures else "failed",
        "code_commit": revision,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "gpu_devices": devices,
        "cpu_workers": int(args.cpu_workers),
        "scheduled_count": len(results),
        "skipped_count": len(skipped),
        "skipped_units": skipped,
        "failure_count": len(failures),
        "failures": failures,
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
    parser.add_argument("--cpu-workers", type=int, default=2)
    return parser


def main() -> int:
    summary = orchestrate(build_parser().parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the frozen controller-only V6 horizon-frontier score replays."""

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

from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, git_commit
from scripts.run_oracle_damage_replay_v6 import read_json, read_yaml


def _run_device_queue(
    *,
    device: str,
    jobs: list[tuple[str, int, int]],
    protocol: Path,
    protocol_sha256: str,
    horizon_root: Path,
    output_root: Path,
    repo_root: Path,
) -> list[dict[str, Any]]:
    results = []
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = device
    for model, horizon, seed in jobs:
        unit = output_root / model / f"horizon-{horizon}" / f"seed-{seed}"
        report_path = unit / "horizon_frontier_unit_report.json"
        if report_path.is_file():
            report = read_json(report_path)
            if (
                report.get("status") == "ok"
                and report.get("protocol_sha256") == protocol_sha256
                and report.get("restricted_content_exported") is False
            ):
                results.append(report)
                continue
        command = [
            sys.executable,
            "scripts/run_horizon_frontier_replay_v6.py",
            "--protocol",
            str(protocol),
            "--protocol-sha256",
            protocol_sha256,
            "--model",
            model,
            "--horizon",
            str(horizon),
            "--seed",
            str(seed),
            "--device",
            "cuda:0",
            "--horizon-root",
            str(horizon_root),
            "--output-root",
            str(output_root),
        ]
        completed = subprocess.run(
            command,
            cwd=repo_root,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"horizon-frontier unit failed for {model}/{horizon}/{seed}:\n"
                f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )
        report = read_json(report_path)
        if report.get("status") != "ok":
            raise RuntimeError(f"horizon-frontier unit did not seal: {report_path}")
        results.append(report)
    return results


def run(args: argparse.Namespace) -> dict[str, Any]:
    protocol_path = args.protocol.resolve()
    protocol = read_yaml(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    if protocol_hash != args.protocol_sha256.lower():
        raise RuntimeError("horizon-frontier orchestration protocol hash mismatch")
    repo_root = protocol_path.parents[3]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("horizon-frontier orchestration requires clean committed code")
    horizon_root = args.horizon_root.resolve()
    horizon_summary = horizon_root / "orchestrator/orchestration_summary.json"
    accepted_horizon = read_json(horizon_summary)
    if (
        accepted_horizon.get("status") != "ok"
        or accepted_horizon.get("manifest_sha256")
        != str(protocol["horizon_protocol_sha256"])
        or accepted_horizon.get("code_commit") != str(protocol["horizon_code_commit"])
    ):
        raise RuntimeError("formal horizon output is not accepted")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    start_gate = {
        "status": "locked_before_horizon_frontier_outcome_analysis",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "code_commit": revision,
        "protocol": str(protocol_path),
        "protocol_sha256": protocol_hash,
        "horizon_orchestration": str(horizon_summary),
        "horizon_orchestration_sha256": sha256_file(horizon_summary),
        "base_model_generation_allowed": False,
        "interpolation_allowed": False,
        "extrapolation_allowed": False,
    }
    gate_path = output_root / "START_GATE.json"
    if gate_path.is_file():
        existing = read_json(gate_path)
        for key in (
            "code_commit",
            "protocol_sha256",
            "horizon_orchestration_sha256",
            "base_model_generation_allowed",
            "interpolation_allowed",
            "extrapolation_allowed",
        ):
            if existing.get(key) != start_gate.get(key):
                raise RuntimeError(f"horizon-frontier start gate changed for {key}")
        start_gate = existing
    else:
        atomic_write_json(gate_path, start_gate)

    jobs = [
        (str(model), int(horizon), int(seed))
        for model in protocol["models"]
        for horizon in protocol["horizons"]
        for seed in protocol["controller_training_seeds"]
    ]
    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one GPU device is required")
    queues = [jobs[index:: len(devices)] for index in range(len(devices))]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [
            executor.submit(
                _run_device_queue,
                device=device,
                jobs=queue,
                protocol=protocol_path,
                protocol_sha256=protocol_hash,
                horizon_root=horizon_root,
                output_root=output_root,
                repo_root=repo_root,
            )
            for device, queue in zip(devices, queues, strict=True)
            if queue
        ]
        for future in concurrent.futures.as_completed(futures):
            results.extend(future.result())
    if len(results) != len(jobs):
        raise RuntimeError("horizon-frontier orchestration did not complete every unit")
    observed = {
        (str(row["model"]), int(row["horizon"]), int(row["training_seed"]))
        for row in results
    }
    if observed != set(jobs):
        raise RuntimeError("horizon-frontier completed unit set is not exact")
    summary = {
        "status": "ok",
        "code_commit": revision,
        "protocol_sha256": protocol_hash,
        "start_gate_sha256": sha256_file(gate_path),
        "horizon_orchestration_sha256": sha256_file(horizon_summary),
        "expected_unit_count": len(jobs),
        "completed_unit_count": len(results),
        "base_model_generation_invoked": False,
        "units": sorted(
            results,
            key=lambda row: (
                str(row["model"]),
                int(row["horizon"]),
                int(row["training_seed"]),
            ),
        ),
    }
    atomic_write_json(output_root / "orchestration_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--horizon-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--gpu-devices", required=True)
    return parser


def main() -> int:
    result = run(build_parser().parse_args())
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

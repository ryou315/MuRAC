"""Fail-closed parallel orchestration for the V6 controller-only oracle export."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("oracle protocol must be a mapping")
    return value


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def run_unit(
    *,
    script: Path,
    protocol: Path,
    protocol_hash: str,
    model: str,
    cohort: str,
    seed: int,
    v5_root: Path,
    output_root: Path,
    log_root: Path,
    device: str,
    torch_threads: int,
) -> dict[str, Any]:
    unit_name = f"{cohort}--{model}--seed-{seed}"
    command = [
        sys.executable,
        str(script),
        "--protocol",
        str(protocol),
        "--protocol-sha256",
        protocol_hash,
        "--model",
        model,
        "--cohort",
        cohort,
        "--seed",
        str(seed),
        "--v5-root",
        str(v5_root),
        "--output-root",
        str(output_root),
        "--device",
        device,
        "--torch-threads",
        str(torch_threads),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    atomic_write_text(log_root / f"{unit_name}.stdout.log", completed.stdout)
    atomic_write_text(log_root / f"{unit_name}.stderr.log", completed.stderr)
    report_path = output_root / cohort / model / f"seed-{seed}" / "oracle_damage_report.json"
    if completed.returncode != 0 or not report_path.exists():
        return {
            "status": "failed",
            "unit": unit_name,
            "returncode": completed.returncode,
            "report": str(report_path),
        }
    report = read_json(report_path)
    if report.get("status") != "ok":
        return {"status": "failed", "unit": unit_name, "report": str(report_path)}
    return {
        "status": "ok",
        "unit": unit_name,
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "item_count": report["item_count"],
        "trajectory_count": report["trajectory_count"],
        "checkpoint_score_count": report["checkpoint_score_count"],
        "operating_point_count": report["operating_point_count"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--v5-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args()
    if args.workers <= 0 or args.torch_threads <= 0:
        raise ValueError("workers and torch_threads must be positive")
    protocol_path = args.protocol.resolve()
    protocol = read_yaml(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    if protocol_hash != args.protocol_sha256.lower():
        raise RuntimeError("oracle protocol hash mismatch")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    orchestrator_root = output_root / "orchestrator"
    log_root = orchestrator_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    summary_path = orchestrator_root / "orchestration_summary.json"
    if summary_path.exists():
        raise RuntimeError("refusing to overwrite an existing V6 orchestration summary")
    units = [
        (str(cohort), str(model), int(seed))
        for cohort in protocol["cohorts"]
        for model in protocol["models"]
        for seed in protocol["controller_training_seeds"]
    ]
    code_commit = git_commit(Path(__file__).resolve().parents[1])
    start_gate = {
        "status": "armed",
        "analysis_role": protocol["analysis_role"],
        "protocol": str(protocol_path),
        "protocol_sha256": protocol_hash,
        "code_commit": code_commit,
        "base_model_generation_invoked": False,
        "expected_unit_count": len(units),
        "workers": args.workers,
        "device": args.device,
        "torch_threads_per_worker": args.torch_threads,
        "v5_root": str(args.v5_root.resolve()),
        "output_root": str(output_root),
        "units": [
            {"cohort": cohort, "model": model, "training_seed": seed}
            for cohort, model, seed in units
        ],
    }
    start_gate_path = orchestrator_root / "start_gate.json"
    atomic_write_json(start_gate_path, start_gate)
    script = Path(__file__).resolve().with_name("run_oracle_damage_replay_v6.py")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                run_unit,
                script=script,
                protocol=protocol_path,
                protocol_hash=protocol_hash,
                model=model,
                cohort=cohort,
                seed=seed,
                v5_root=args.v5_root.resolve(),
                output_root=output_root,
                log_root=log_root,
                device=args.device,
                torch_threads=args.torch_threads,
            )
            for cohort, model, seed in units
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: row["unit"])
    failures = [row for row in results if row["status"] != "ok"]
    summary = {
        "status": "ok" if not failures else "failed",
        "protocol_sha256": protocol_hash,
        "code_commit": code_commit,
        "start_gate_sha256": sha256_file(start_gate_path),
        "expected_unit_count": len(units),
        "completed_unit_count": len(results) - len(failures),
        "failure_count": len(failures),
        "total_item_units": sum(int(row.get("item_count", 0)) for row in results),
        "total_trajectories": sum(
            int(row.get("trajectory_count", 0)) for row in results
        ),
        "total_checkpoint_scores": sum(
            int(row.get("checkpoint_score_count", 0)) for row in results
        ),
        "base_model_generation_invoked": False,
        "units": results,
    }
    atomic_write_json(summary_path, summary)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

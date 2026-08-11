"""Replay one frozen seed-trained controller on one extended-horizon cohort."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from murac.evaluation.replay import evaluate_replay
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, environment_fingerprint, git_commit

METHODS = {"murac-full", "murac-damage-disabled"}


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(os.path.expandvars(path.read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise TypeError(f"configuration must be a mapping: {path}")
    return value


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def completed_seed_attempt(
    seed_root: Path,
    *,
    code_commit: str,
    manifest_sha256: str,
) -> Path:
    matches = []
    for path in seed_root.glob("attempt-*/COMPLETED.json"):
        value = read_json(path)
        if (
            value.get("status") == "ok"
            and value.get("code_commit") == code_commit
            and value.get("manifest_sha256") == manifest_sha256
        ):
            matches.append(path.parent)
    if len(matches) != 1:
        raise RuntimeError(f"expected one frozen seed attempt under {seed_root}")
    return matches[0]


def attempt_directory(output_root: Path, job: str, method: str, seed: int) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return output_root / job / method / f"seed-{seed}" / f"attempt-{stamp}-{os.getpid()}"


def run(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("long-budget replay requires a clean committed tree")
    long_manifest_path = Path(args.long_manifest).resolve()
    seed_manifest_path = Path(args.seed_manifest).resolve()
    long_manifest = read_yaml(long_manifest_path)
    seed_manifest = read_yaml(seed_manifest_path)
    if args.method not in METHODS:
        raise ValueError(f"unsupported controller method: {args.method}")
    if int(args.seed) not in [int(value) for value in seed_manifest["seeds"]]:
        raise ValueError("training seed was not frozen")
    job = long_manifest["jobs"].get(args.job)
    if not isinstance(job, dict):
        raise ValueError("long-budget job was not frozen")
    model_key = str(job["seed_model_key"])

    long_output = Path(args.long_output_root).resolve()
    seed_output = Path(args.seed_output_root).resolve()
    long_summary = read_json(long_output / "orchestrator/orchestration_summary.json")
    seed_summary = read_json(seed_output / "orchestrator/orchestration_summary.json")
    if long_summary.get("status") != "ok":
        raise RuntimeError("long-budget data pipeline is incomplete")
    if seed_summary.get("status") != "ok":
        raise RuntimeError("seed-robustness training pipeline is incomplete")
    long_manifest_sha256 = sha256_file(long_manifest_path)
    seed_manifest_sha256 = sha256_file(seed_manifest_path)
    if long_summary.get("manifest_sha256") != long_manifest_sha256:
        raise RuntimeError("long-budget output does not match the supplied manifest")
    if seed_summary.get("manifest_sha256") != seed_manifest_sha256:
        raise RuntimeError("seed output does not match the supplied manifest")
    long_job = long_summary["jobs"][args.job]
    if long_job["prefix_audit"]["status"] != "ok":
        raise RuntimeError("long-budget common-prefix audit did not pass")
    if sha256_file(long_job["trajectory_records"]) != long_job["trajectory_sha256"]:
        raise RuntimeError("long-budget trajectory hash changed after orchestration")
    if sha256_file(long_job["feature_manifest"]) != long_job["feature_manifest_sha256"]:
        raise RuntimeError("long-budget feature-manifest hash changed after orchestration")
    seed_attempt = completed_seed_attempt(
        seed_output / model_key / args.method / f"seed-{args.seed}",
        code_commit=str(seed_summary["code_commit"]),
        manifest_sha256=str(seed_summary["manifest_sha256"]),
    )

    model_spec = seed_manifest["models"][model_key]
    config = read_yaml(repo_root / model_spec["controller_evaluation_config"])
    config["run_id"] = f"{long_manifest['experiment_id']}-{args.job}-{args.method}-seed-{args.seed}"
    config["trajectory_records"] = str(long_job["trajectory_records"])
    config["feature_manifest"] = str(long_job["feature_manifest"])
    config["training_report"] = str(seed_attempt / "training/training_report.json")
    config["controller_weights"] = str(seed_attempt / "training/controller.safetensors")
    config["stop_margin"] = float(model_spec["selected_stop_margin"])
    config["calibration"] = {"enabled": False}
    config["operating_curve"] = {"stop_margins": [float(model_spec["selected_stop_margin"])]}
    config["fixed_budgets"] = [int(value) for value in long_manifest["reported_full_budgets"]]
    config["device"] = args.device
    output_dir = attempt_directory(
        Path(args.replay_output_root).resolve(),
        args.job,
        args.method,
        int(args.seed),
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    config["output_dir"] = str(output_dir / "evaluation")
    atomic_write_json(output_dir / "resolved_evaluation_config.json", config)
    started = datetime.now(UTC).isoformat()
    report = evaluate_replay(config)
    completed = {
        "status": "ok" if report.get("status") == "ok" else "failed",
        "code_commit": revision,
        "seed_experiment_code_commit": seed_summary["code_commit"],
        "long_data_code_commit": long_summary["code_commit"],
        "job": args.job,
        "model_key": model_key,
        "method": args.method,
        "training_seed": int(args.seed),
        "device": args.device,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "seed_attempt": str(seed_attempt),
        "long_manifest_sha256": long_manifest_sha256,
        "seed_manifest_sha256": seed_manifest_sha256,
        "trajectory_sha256": long_job["trajectory_sha256"],
        "feature_manifest_sha256": long_job["feature_manifest_sha256"],
        "resolved_evaluation_config_sha256": sha256_file(
            output_dir / "resolved_evaluation_config.json"
        ),
        "replay_report_sha256": sha256_file(output_dir / "evaluation/replay_report.json"),
        "environment": environment_fingerprint(),
    }
    atomic_write_json(output_dir / "COMPLETED.json", completed)
    return completed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--long-manifest", required=True)
    parser.add_argument("--seed-manifest", required=True)
    parser.add_argument("--long-output-root", required=True)
    parser.add_argument("--seed-output-root", required=True)
    parser.add_argument("--replay-output-root", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    return parser


def main() -> int:
    result = run(build_parser().parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

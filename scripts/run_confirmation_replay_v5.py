"""Replay one frozen controller on the prospectively locked confirmation cohort."""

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


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def completed_seed_attempt(unit_root: Path, *, code_commit: str, manifest_sha256: str) -> Path:
    matches = []
    for path in unit_root.glob("attempt-*/COMPLETED.json"):
        value = read_json(path)
        if (
            value.get("status") == "ok"
            and value.get("code_commit") == code_commit
            and value.get("manifest_sha256") == manifest_sha256
        ):
            matches.append(path.parent)
    if len(matches) != 1:
        raise RuntimeError(f"expected one matching seed attempt under {unit_root}")
    return matches[0]


def run(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("confirmation replay requires a clean committed tree")
    execution_path = Path(args.execution_manifest).resolve()
    seed_path = Path(args.seed_manifest).resolve()
    execution = read_yaml(execution_path)
    seed_manifest = read_yaml(seed_path)
    if args.method not in METHODS or args.method not in execution["methods"]:
        raise ValueError("method is absent from the frozen confirmation protocol")
    if int(args.seed) not in [int(value) for value in seed_manifest["seeds"]]:
        raise ValueError("training seed is absent from the frozen seed protocol")
    model_spec = seed_manifest["models"].get(args.model)
    if not isinstance(model_spec, dict) or args.model not in execution["models"]:
        raise ValueError("model is absent from the frozen protocols")

    confirmation_root = Path(args.confirmation_output_root).resolve()
    seed_root = Path(args.seed_output_root).resolve()
    confirmation = read_json(confirmation_root / "orchestrator/orchestration_summary.json")
    seed_summary = read_json(seed_root / "orchestrator/orchestration_summary.json")
    execution_sha = sha256_file(execution_path)
    seed_sha = sha256_file(seed_path)
    if confirmation.get("status") != "ok" or seed_summary.get("status") != "ok":
        raise RuntimeError("confirmation data and seed training must complete first")
    if confirmation.get("code_commit") != revision:
        raise RuntimeError("confirmation replay must use the pre-outcome frozen code commit")
    if confirmation.get("manifest_sha256") != execution_sha:
        raise RuntimeError("confirmation data manifest hash mismatch")
    if seed_summary.get("manifest_sha256") != seed_sha:
        raise RuntimeError("seed training manifest hash mismatch")
    confirmation_job = confirmation["jobs"][args.model]
    if sha256_file(confirmation_job["trajectory_records"]) != confirmation_job["trajectory_sha256"]:
        raise RuntimeError("confirmation trajectory hash changed")
    if (
        sha256_file(confirmation_job["feature_manifest"])
        != confirmation_job["feature_manifest_sha256"]
    ):
        raise RuntimeError("confirmation feature manifest hash changed")
    seed_attempt = completed_seed_attempt(
        seed_root / args.model / args.method / f"seed-{args.seed}",
        code_commit=str(seed_summary["code_commit"]),
        manifest_sha256=seed_sha,
    )

    config = read_yaml(repo_root / model_spec["controller_evaluation_config"])
    config["run_id"] = f"{execution['experiment_id']}-{args.model}-{args.method}-seed-{args.seed}"
    config["trajectory_records"] = str(confirmation_job["trajectory_records"])
    config["feature_manifest"] = str(confirmation_job["feature_manifest"])
    config["training_report"] = str(seed_attempt / "training/training_report.json")
    config["controller_weights"] = str(seed_attempt / "training/controller.safetensors")
    config["stop_margin"] = float(model_spec["selected_stop_margin"])
    config["calibration"] = {"enabled": False}
    config["operating_curve"] = {"stop_margins": [float(model_spec["selected_stop_margin"])]}
    config["fixed_budgets"] = [int(value) for value in execution["generation"]["checkpoints"]]
    config["device"] = args.device
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    attempt = (
        Path(args.replay_output_root).resolve()
        / args.model
        / args.method
        / f"seed-{args.seed}"
        / f"attempt-{stamp}-{os.getpid()}"
    )
    attempt.mkdir(parents=True, exist_ok=False)
    config["output_dir"] = str(attempt / "evaluation")
    atomic_write_json(attempt / "resolved_evaluation_config.json", config)
    started = datetime.now(UTC).isoformat()
    report = evaluate_replay(config)
    completed = {
        "status": "ok" if report.get("status") == "ok" else "failed",
        "code_commit": revision,
        "confirmation_data_code_commit": confirmation["code_commit"],
        "seed_experiment_code_commit": seed_summary["code_commit"],
        "execution_manifest_sha256": execution_sha,
        "seed_manifest_sha256": seed_sha,
        "cohort_lock_sha256": execution["cohort_lock_sha256"],
        "model": args.model,
        "method": args.method,
        "training_seed": int(args.seed),
        "device": args.device,
        "seed_attempt": str(seed_attempt),
        "trajectory_sha256": confirmation_job["trajectory_sha256"],
        "feature_manifest_sha256": confirmation_job["feature_manifest_sha256"],
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "replay_report_sha256": sha256_file(attempt / "evaluation/replay_report.json"),
        "environment": environment_fingerprint(),
    }
    atomic_write_json(attempt / "COMPLETED.json", completed)
    return completed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-manifest", required=True)
    parser.add_argument("--seed-manifest", required=True)
    parser.add_argument("--confirmation-output-root", required=True)
    parser.add_argument("--seed-output-root", required=True)
    parser.add_argument("--replay-output-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    return parser


def main() -> int:
    result = run(build_parser().parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

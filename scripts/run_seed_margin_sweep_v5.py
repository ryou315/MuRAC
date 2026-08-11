"""Replay one frozen seed-trained controller over a predeclared margin grid."""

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
    value = yaml.safe_load(os.path.expandvars(path.read_text(encoding="utf-8")))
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
        raise RuntimeError("margin sweep requires a clean committed tree")
    margin_manifest_path = Path(args.margin_manifest).resolve()
    seed_manifest_path = Path(args.seed_manifest).resolve()
    margin_manifest = read_yaml(margin_manifest_path)
    seed_manifest = read_yaml(seed_manifest_path)
    if args.method not in METHODS:
        raise ValueError(f"unsupported method: {args.method}")
    if args.method not in margin_manifest["methods"]:
        raise ValueError("method is absent from the frozen margin protocol")
    if int(args.seed) not in [int(value) for value in seed_manifest["seeds"]]:
        raise ValueError("training seed is absent from the frozen seed protocol")
    model_spec = seed_manifest["models"].get(args.model)
    if not isinstance(model_spec, dict):
        raise ValueError("model is absent from the frozen seed protocol")

    seed_output_root = Path(args.seed_output_root).resolve()
    seed_summary = read_json(seed_output_root / "orchestrator/orchestration_summary.json")
    seed_manifest_sha256 = sha256_file(seed_manifest_path)
    if seed_summary.get("status") != "ok":
        raise RuntimeError("seed-training orchestration is incomplete")
    if seed_summary.get("manifest_sha256") != seed_manifest_sha256:
        raise RuntimeError("seed-training output does not match the supplied manifest")
    seed_attempt = completed_seed_attempt(
        seed_output_root / args.model / args.method / f"seed-{args.seed}",
        code_commit=str(seed_summary["code_commit"]),
        manifest_sha256=seed_manifest_sha256,
    )

    config = read_json(seed_attempt / "resolved_evaluation_config.json")
    config["run_id"] = (
        f"{margin_manifest['experiment_id']}-{args.model}-{args.method}-seed-{args.seed}"
    )
    config["device"] = args.device
    config["calibration"] = {"enabled": False}
    config["stop_margin"] = float(model_spec["selected_stop_margin"])
    config["operating_curve"] = {
        "stop_margins": [float(value) for value in margin_manifest["stop_margins"]]
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    attempt = (
        Path(args.output_root).resolve()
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
        "seed_experiment_code_commit": seed_summary["code_commit"],
        "margin_manifest_sha256": sha256_file(margin_manifest_path),
        "seed_manifest_sha256": seed_manifest_sha256,
        "model": args.model,
        "method": args.method,
        "training_seed": int(args.seed),
        "device": args.device,
        "seed_attempt": str(seed_attempt),
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "resolved_evaluation_config_sha256": sha256_file(
            attempt / "resolved_evaluation_config.json"
        ),
        "replay_report_sha256": sha256_file(attempt / "evaluation/replay_report.json"),
        "environment": environment_fingerprint(),
    }
    atomic_write_json(attempt / "COMPLETED.json", completed)
    return completed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin-manifest", required=True)
    parser.add_argument("--seed-manifest", required=True)
    parser.add_argument("--seed-output-root", required=True)
    parser.add_argument("--output-root", required=True)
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

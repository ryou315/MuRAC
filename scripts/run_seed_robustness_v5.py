"""Run one frozen MuRAC v5 training-seed robustness unit.

Each invocation owns one model/method/seed tuple. The orchestration layer may
place independent units on separate GPUs, while this script guarantees that
all units reuse the same archived trajectories, labels, features, split, epoch
budget, and selected operating point.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import socket
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from murac.evaluation.baselines import evaluate_pilot_baselines
from murac.evaluation.reforc import evaluate_reforc
from murac.evaluation.replay import evaluate_replay
from murac.reproducibility import (
    atomic_write_json,
    atomic_write_text,
    environment_fingerprint,
    git_commit,
)
from murac.training.reforc import train_reforc
from murac.training.train import train_controller

METHODS = {
    "murac-full",
    "murac-damage-disabled",
    "reforc-common-framework-adaptation",
    "simple-probe",
}
FEATURE_KEYS = {"feature_manifest", "evaluation_feature_manifest"}
INPUT_KEYS = {
    "trajectory_records",
    "evaluation_trajectory_records",
    "reliability_records",
}


def read_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(os.path.expandvars(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise TypeError(f"configuration root must be a mapping: {path}")
    return value


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _absolute_frozen(path: str | Path, frozen_root: Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else frozen_root / value


def resolve_feature_manifest(
    source: str | Path,
    *,
    frozen_root: Path,
    destination: Path,
) -> tuple[Path, dict[str, Any]]:
    """Create a path-only derivative of a frozen feature manifest."""

    source_path = _absolute_frozen(source, frozen_root)
    rows = []
    array_hashes = []
    for line in source_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        feature_file = _absolute_frozen(row["feature_file"], frozen_root)
        if not feature_file.is_file():
            raise FileNotFoundError(feature_file)
        row["feature_file"] = str(feature_file)
        row["v5_derivation"] = "absolute-path-resolution-only"
        rows.append(row)
        array_hashes.append(
            str(row.get("source_feature_sha256") or row.get("input_hash") or "missing")
        )
    if not rows:
        raise RuntimeError(f"feature manifest is empty: {source_path}")
    atomic_write_text(
        destination,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )
    aggregate = hashlib.sha256("\n".join(array_hashes).encode("utf-8")).hexdigest()
    return destination, {
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "resolved_path": str(destination),
        "resolved_sha256": sha256_file(destination),
        "record_count": len(rows),
        "declared_array_hash_aggregate": aggregate,
        "derivation": "only feature_file was resolved against frozen_root",
    }


def resolve_inputs(
    config: dict[str, Any],
    *,
    frozen_root: Path,
    input_dir: Path,
    label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    resolved = copy.deepcopy(config)
    provenance = []
    for key in sorted(INPUT_KEYS):
        value = resolved.get(key)
        if value is None:
            continue
        path = _absolute_frozen(value, frozen_root)
        if not path.is_file():
            raise FileNotFoundError(path)
        resolved[key] = str(path)
        provenance.append({"key": key, "path": str(path), "sha256": sha256_file(path)})
    for key in sorted(FEATURE_KEYS):
        value = resolved.get(key)
        if value is None:
            continue
        destination = input_dir / f"{label}-{key}.jsonl"
        manifest, manifest_provenance = resolve_feature_manifest(
            value,
            frozen_root=frozen_root,
            destination=destination,
        )
        resolved[key] = str(manifest)
        provenance.append({"key": key, **manifest_provenance})
    targets = resolved.get("targets")
    if isinstance(targets, dict) and targets.get("reliability_records"):
        path = _absolute_frozen(targets["reliability_records"], frozen_root)
        if not path.is_file():
            raise FileNotFoundError(path)
        targets["reliability_records"] = str(path)
        provenance.append(
            {
                "key": "targets.reliability_records",
                "path": str(path),
                "sha256": sha256_file(path),
            }
        )
    return resolved, provenance


def _load_base(repo_root: Path, relative: str) -> dict[str, Any]:
    path = repo_root / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return read_yaml(path)


def _attempt_directory(output_root: Path, model: str, method: str, seed: int) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return output_root / model / method / f"seed-{seed}" / f"attempt-{stamp}-{os.getpid()}"


def _write_resolved(path: Path, value: dict[str, Any]) -> None:
    atomic_write_json(path, value)


def run_unit(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest).resolve()
    manifest = read_yaml(manifest_path)
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError("unsupported seed robustness manifest schema")
    if args.method not in METHODS:
        raise ValueError(f"unknown method: {args.method}")
    seeds = [int(value) for value in manifest["seeds"]]
    if int(args.seed) not in seeds:
        raise ValueError(f"seed {args.seed} is not frozen in {manifest_path}")
    model_spec = manifest["models"].get(args.model)
    if not isinstance(model_spec, dict):
        raise ValueError(f"model is not frozen in the manifest: {args.model}")

    repo_root = Path(__file__).resolve().parents[1]
    frozen_root = Path(args.frozen_root).resolve()
    output_root = Path(args.output_root).resolve()
    if not frozen_root.is_dir():
        raise NotADirectoryError(frozen_root)
    attempt_dir = _attempt_directory(output_root, args.model, args.method, int(args.seed))
    input_dir = attempt_dir / "resolved_inputs"
    attempt_dir.mkdir(parents=True, exist_ok=False)

    started = datetime.now(UTC).isoformat()
    code_revision = git_commit(repo_root)
    if code_revision.endswith("-dirty"):
        raise RuntimeError("seed robustness runs require a clean committed source tree")
    base_provenance = {
        "status": "running",
        "experiment_id": manifest["experiment_id"],
        "model": args.model,
        "method": args.method,
        "training_seed": int(args.seed),
        "device": args.device,
        "started_at_utc": started,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "code_commit": code_revision,
        "frozen_root": str(frozen_root),
        "attempt_dir": str(attempt_dir),
        "environment": environment_fingerprint(),
    }
    atomic_write_json(attempt_dir / "RUNNING.json", base_provenance)

    input_provenance: list[dict[str, Any]] = []
    reports: dict[str, Any] = {}
    resolved_hashes: dict[str, str] = {}
    training_override = manifest.get("training_overrides", {})
    deterministic = bool(training_override.get("deterministic", True))

    if args.method in {"murac-full", "murac-damage-disabled"}:
        training = _load_base(repo_root, model_spec["controller_training_config"])
        training, inputs = resolve_inputs(
            training,
            frozen_root=frozen_root,
            input_dir=input_dir,
            label="controller-training",
        )
        input_provenance.extend(inputs)
        training["run_id"] = (
            f"{manifest['experiment_id']}-{args.model}-{args.method}-seed-{args.seed}"
        )
        training["training"]["seed"] = int(args.seed)
        training["training"]["device"] = args.device
        training["training"]["deterministic"] = deterministic
        if args.method == "murac-damage-disabled":
            training["utility"]["lambda_damage"] = 0.0
            training["loss_weights"]["damage"] = 0.0
        training["output_dir"] = str(attempt_dir / "training")
        _write_resolved(attempt_dir / "resolved_training_config.json", training)
        resolved_hashes["training"] = canonical_hash(training)
        reports["training"] = train_controller(training)

        evaluation = _load_base(repo_root, model_spec["controller_evaluation_config"])
        evaluation, inputs = resolve_inputs(
            evaluation,
            frozen_root=frozen_root,
            input_dir=input_dir,
            label="controller-evaluation",
        )
        input_provenance.extend(inputs)
        evaluation["run_id"] = (
            f"{manifest['experiment_id']}-{args.model}-{args.method}-evaluation-seed-{args.seed}"
        )
        evaluation["training_report"] = str(attempt_dir / "training/training_report.json")
        evaluation["controller_weights"] = str(attempt_dir / "training/controller.safetensors")
        evaluation["stop_margin"] = float(model_spec["selected_stop_margin"])
        evaluation["calibration"] = {"enabled": False}
        evaluation["operating_curve"] = {
            "stop_margins": [float(model_spec["selected_stop_margin"])]
        }
        evaluation["device"] = args.device
        evaluation["output_dir"] = str(attempt_dir / "evaluation")
        _write_resolved(attempt_dir / "resolved_evaluation_config.json", evaluation)
        resolved_hashes["evaluation"] = canonical_hash(evaluation)
        reports["evaluation"] = evaluate_replay(evaluation)

    elif args.method == "reforc-common-framework-adaptation":
        training = _load_base(repo_root, model_spec["adapted_training_config"])
        training, inputs = resolve_inputs(
            training,
            frozen_root=frozen_root,
            input_dir=input_dir,
            label="adapted-training",
        )
        input_provenance.extend(inputs)
        training["run_id"] = (
            f"{manifest['experiment_id']}-{args.model}-{args.method}-seed-{args.seed}"
        )
        training["training"]["seed"] = int(args.seed)
        training["training"]["device"] = args.device
        training["training"]["deterministic"] = deterministic
        training["output_dir"] = str(attempt_dir / "training")
        _write_resolved(attempt_dir / "resolved_training_config.json", training)
        resolved_hashes["training"] = canonical_hash(training)
        reports["training"] = train_reforc(training)

        evaluation = _load_base(repo_root, model_spec["adapted_evaluation_config"])
        evaluation, inputs = resolve_inputs(
            evaluation,
            frozen_root=frozen_root,
            input_dir=input_dir,
            label="adapted-evaluation",
        )
        input_provenance.extend(inputs)
        evaluation["run_id"] = (
            f"{manifest['experiment_id']}-{args.model}-{args.method}-evaluation-seed-{args.seed}"
        )
        evaluation["training_report"] = str(attempt_dir / "training/training_report.json")
        evaluation["weights"] = str(attempt_dir / "training/reforc.safetensors")
        evaluation["lambda_cost"] = [float(model_spec["selected_adapted_cost"])]
        evaluation["device"] = args.device
        evaluation["output_dir"] = str(attempt_dir / "evaluation")
        _write_resolved(attempt_dir / "resolved_evaluation_config.json", evaluation)
        resolved_hashes["evaluation"] = canonical_hash(evaluation)
        reports["evaluation"] = evaluate_reforc(evaluation)

    else:
        evaluation = _load_base(repo_root, model_spec["simple_baseline_config"])
        evaluation, inputs = resolve_inputs(
            evaluation,
            frozen_root=frozen_root,
            input_dir=input_dir,
            label="simple-evaluation",
        )
        input_provenance.extend(inputs)
        evaluation["run_id"] = (
            f"{manifest['experiment_id']}-{args.model}-{args.method}-seed-{args.seed}"
        )
        evaluation["seed"] = int(args.seed)
        evaluation["output_dir"] = str(attempt_dir / "evaluation")
        _write_resolved(attempt_dir / "resolved_evaluation_config.json", evaluation)
        resolved_hashes["evaluation"] = canonical_hash(evaluation)
        reports["evaluation"] = evaluate_pilot_baselines(evaluation)

    completed = {
        **base_provenance,
        "status": "ok",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "resolved_config_hashes": resolved_hashes,
        "input_provenance": input_provenance,
        "report_statuses": {name: value.get("status") for name, value in reports.items()},
    }
    atomic_write_json(attempt_dir / "COMPLETED.json", completed)
    return completed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--frozen-root", required=True)
    parser.add_argument("--output-root", required=True)
    return parser


def main() -> int:
    completed = run_unit(build_parser().parse_args())
    print(json.dumps(completed, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

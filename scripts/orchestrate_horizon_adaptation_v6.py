"""Resume-safe end-to-end V6 horizon-adaptation orchestration."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from murac.data.registry import load_final_evaluation_items, load_training_items
from murac.features.extract import merge_feature_shards
from murac.features.horizon_views import derive_horizon_view
from murac.generation.m1_collect import merge_m1_shards
from murac.generation.reliability import merge_reliability_shards
from murac.hashing import sha256_file, sha256_text
from murac.reproducibility import atomic_write_json, git_commit
from murac.schemas import SplitName
from murac.training.dataset import controller_item_role


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("horizon manifest must be a mapping")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _status_ok(path: Path, *, field: str | None = None, expected: int | None = None) -> bool:
    if not path.is_file():
        return False
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "ok":
        return False
    return field is None or int(value.get(field, -1)) == expected


def _completed_for_revision(path: Path, revision: str, manifest_sha256: str) -> bool:
    if not path.is_file():
        return False
    value = json.loads(path.read_text(encoding="utf-8"))
    return (
        value.get("status") == "ok"
        and value.get("code_commit") == revision
        and value.get("manifest_sha256") == manifest_sha256
    )


def audit_development_cohort(manifest: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    spec = manifest["development_cohort"]
    all_train = load_training_items(
        str(spec["dataset_key"]), derived_split=SplitName.TRAIN, limit=None
    )
    if len(all_train) != int(spec["expected_stable_train_count"]):
        raise RuntimeError("stable MATH-train count changed")
    selected = all_train[: int(spec["limit"])]
    validation_ratio = float(manifest["training"]["validation_ratio"])
    role_counts = Counter(
        controller_item_role(item.item_id, validation_ratio=validation_ratio) for item in selected
    )
    expected_roles = {str(key): int(value) for key, value in spec["expected_role_counts"].items()}
    if dict(sorted(role_counts.items())) != dict(sorted(expected_roles.items())):
        raise RuntimeError("prospectively locked development role counts changed")

    selected_hashes = {sha256_text(item.question.strip()) for item in selected}
    math500 = load_final_evaluation_items("math500", limit=None)
    math500_hashes = {sha256_text(item.question.strip()) for item in math500}
    lock_path = repo_root / manifest["frozen_final_test"]["locked_confirmation_file"]
    if sha256_file(lock_path) != str(manifest["frozen_final_test"]["locked_confirmation_sha256"]):
        raise RuntimeError("locked confirmation file hash changed")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    confirmation_hashes = {str(row["question_sha256"]) for row in lock["items"]}
    math500_overlap = selected_hashes & math500_hashes
    confirmation_overlap = selected_hashes & confirmation_hashes
    if math500_overlap or confirmation_overlap:
        raise RuntimeError("development cohort overlaps a frozen final-test cohort")
    selected_item_hash = sha256_text("\n".join(item.item_id for item in selected))
    selected_question_hash = sha256_text("\n".join(sorted(selected_hashes)))
    if selected_item_hash != str(spec["selected_item_id_sha256"]):
        raise RuntimeError("prospectively locked development item identities changed")
    if selected_question_hash != str(spec["selected_question_hash_aggregate"]):
        raise RuntimeError("prospectively locked development question hashes changed")
    return {
        "status": "ok",
        "dataset_revision": str(spec["revision"]),
        "stable_train_count": len(all_train),
        "selected_item_count": len(selected),
        "selected_item_id_sha256": selected_item_hash,
        "selected_question_hash_aggregate": selected_question_hash,
        "role_counts": dict(sorted(role_counts.items())),
        "math500_question_overlap_count": len(math500_overlap),
        "confirmation_question_overlap_count": len(confirmation_overlap),
        "question_text_exported": False,
    }


def ensure_start_gate(
    output_root: Path,
    *,
    revision: str,
    manifest_path: Path,
    manifest: dict[str, Any],
    final_long_root: Path,
    cohort_audit: dict[str, Any],
) -> dict[str, Any]:
    final_inputs = {}
    for model, model_spec in manifest["models"].items():
        trajectory = final_long_root / model_spec["final_trajectory_records"]
        features = final_long_root / model_spec["final_feature_manifest"]
        observed = {
            "trajectory_records": str(trajectory),
            "trajectory_sha256": sha256_file(trajectory),
            "feature_manifest": str(features),
            "feature_manifest_sha256": sha256_file(features),
        }
        if observed["trajectory_sha256"] != model_spec["final_trajectory_sha256"]:
            raise RuntimeError(f"frozen final trajectory hash changed: {model}")
        if observed["feature_manifest_sha256"] != model_spec["final_feature_manifest_sha256"]:
            raise RuntimeError(f"frozen final feature hash changed: {model}")
        final_inputs[model] = observed
    expected = {
        "status": "locked_before_horizon_adaptation_outcomes",
        "code_commit": revision,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "cohort_audit": cohort_audit,
        "frozen_final_inputs": final_inputs,
    }
    gate_path = output_root / "START_GATE.json"
    if gate_path.is_file():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if any(gate.get(key) != value for key, value in expected.items()):
            raise RuntimeError("horizon-adaptation start gate mismatch")
        return gate
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError("output root is non-empty without a horizon start gate")
    output_root.mkdir(parents=True, exist_ok=True)
    gate = {**expected, "created_at_utc": datetime.now(UTC).isoformat()}
    atomic_write_json(gate_path, gate)
    return gate


def _run_logged(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    unit: str,
) -> dict[str, Any]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        process = subprocess.run(
            command,
            cwd=cwd,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            check=False,
            text=True,
        )
    return {
        "unit": unit,
        "command": command,
        "returncode": process.returncode,
        "started_at_utc": started,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }


def _device_worker(device: str, units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for unit in units:
        result = _run_logged(**unit)
        result["device"] = device
        results.append(result)
        if result["returncode"] != 0:
            break
    return results


def _parallel(units: list[dict[str, Any]], devices: list[str]) -> list[dict[str, Any]]:
    if not units:
        return []
    assignments = {device: [] for device in devices}
    for index, unit in enumerate(units):
        assignments[devices[index % len(devices)]].append(unit)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [
            executor.submit(_device_worker, device, rows)
            for device, rows in assignments.items()
            if rows
        ]
        for future in concurrent.futures.as_completed(futures):
            results.extend(future.result())
    return sorted(results, key=lambda row: row["unit"])


def _base_environment(repo_root: Path) -> dict[str, str]:
    environment = os.environ.copy()
    source = str(repo_root / "src")
    environment["PYTHONPATH"] = (
        source
        if not environment.get("PYTHONPATH")
        else source + os.pathsep + environment["PYTHONPATH"]
    )
    environment["OMP_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    return environment


def _unit(
    command: list[str],
    *,
    name: str,
    repo_root: Path,
    environment: dict[str, str],
    log_dir: Path,
) -> dict[str, Any]:
    return {
        "command": command,
        "cwd": repo_root,
        "environment": environment,
        "stdout_path": log_dir / f"{name}.stdout.log",
        "stderr_path": log_dir / f"{name}.stderr.log",
        "unit": name,
    }


def _write_protocol(path: Path, value: dict[str, Any]) -> Path:
    atomic_write_json(path, value)
    return path


def _fail_summary(
    output_root: Path,
    stage: str,
    revision: str,
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    failures = [row for row in results if row["returncode"] != 0]
    summary = {
        "status": f"{stage}_failed",
        "code_commit": revision,
        "stage": stage,
        "failure_count": len(failures),
        "failures": failures,
        "results": results,
    }
    atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
    return summary


def orchestrate(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = args.manifest.resolve()
    manifest = read_yaml(manifest_path)
    output_root = args.output_root.resolve()
    final_long_root = args.final_long_root.resolve()
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("horizon adaptation requires clean committed code")
    manifest_sha = sha256_file(manifest_path)
    devices = [value.strip() for value in args.gpu_devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("at least one GPU device is required")
    cohort_audit = audit_development_cohort(manifest, repo_root)
    gate = ensure_start_gate(
        output_root,
        revision=revision,
        manifest_path=manifest_path,
        manifest=manifest,
        final_long_root=final_long_root,
        cohort_audit=cohort_audit,
    )
    if args.lock_only:
        summary = {
            "status": "locked",
            "code_commit": revision,
            "manifest_sha256": manifest_sha,
            "start_gate_sha256": sha256_file(output_root / "START_GATE.json"),
            "start_gate": gate,
        }
        atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
        return summary

    environment = _base_environment(repo_root)
    protocol_dir = output_root / "protocol"
    log_dir = output_root / "orchestrator/logs"
    shard_count = int(manifest["shard_count"])
    models = list(manifest["models"])
    checkpoints = [int(value) for value in manifest["checkpoint_budgets"]]

    collection_units = []
    for model_index, (model, model_spec) in enumerate(manifest["models"].items()):
        config = {
            "run_id": f"{manifest['experiment_id']}-{model}-development-4096",
            "dataset": {
                "key": manifest["development_cohort"]["dataset_key"],
                "derived_split": manifest["development_cohort"]["derived_split"],
                "limit": int(manifest["development_cohort"]["limit"]),
            },
            "model": {
                "id": model_spec["id"],
                "revision": model_spec["revision"],
                "device": devices[model_index % len(devices)],
                "dtype": model_spec["dtype"],
                "local_files_only": bool(model_spec["local_files_only"]),
            },
            "generation": {
                "checkpoints": checkpoints,
                "max_reasoning_tokens": int(manifest["generation"]["max_reasoning_tokens"]),
                "max_finalization_tokens": int(manifest["generation"]["max_finalization_tokens"]),
                "trajectory_seeds": [int(value) for value in manifest["trajectory_seeds"]],
                "finalization_seed": int(manifest["generation"]["finalization_seed"]),
                "do_sample": bool(manifest["generation"]["do_sample"]),
                "temperature": float(manifest["generation"]["temperature"]),
                "top_p": float(manifest["generation"]["top_p"]),
            },
            "output_dir": "overridden-by-orchestrator",
        }
        config_path = _write_protocol(protocol_dir / f"{model}-collection.json", config)
        for shard in range(shard_count):
            shard_dir = output_root / "development" / model / "trajectories" / f"shard-{shard}"
            if _status_ok(shard_dir / "summary.json"):
                continue
            device = devices[len(collection_units) % len(devices)]
            name = f"collect-{model}-shard-{shard}"
            collection_units.append(
                _unit(
                    [
                        sys.executable,
                        "-m",
                        "murac.cli",
                        "collect-m1",
                        "--config",
                        str(config_path),
                        "--shard-index",
                        str(shard),
                        "--shard-count",
                        str(shard_count),
                        "--device",
                        device,
                        "--output-dir",
                        str(shard_dir),
                    ],
                    name=name,
                    repo_root=repo_root,
                    environment=environment,
                    log_dir=log_dir,
                )
            )
    collection_results = _parallel(collection_units, devices)
    if any(row["returncode"] != 0 for row in collection_results):
        return _fail_summary(output_root, "collection", revision, collection_results)

    expected_trajectories = int(manifest["development_cohort"]["limit"]) * len(
        manifest["trajectory_seeds"]
    )
    for model in models:
        merged = output_root / "development" / model / "trajectories/merged"
        if not _status_ok(
            merged / "summary.json", field="trajectory_count", expected=expected_trajectories
        ):
            merge_m1_shards(
                [
                    output_root
                    / "development"
                    / model
                    / "trajectories"
                    / f"shard-{shard}/m1_records.jsonl"
                    for shard in range(shard_count)
                ],
                merged,
            )

    feature_units = []
    for model_index, (model, model_spec) in enumerate(manifest["models"].items()):
        records = output_root / "development" / model / "trajectories/merged/m1_records.jsonl"
        config = {
            "run_id": f"{manifest['experiment_id']}-{model}-features-4096",
            "input_records": str(records),
            "model": {
                "id": model_spec["id"],
                "revision": model_spec["revision"],
                "device": devices[model_index % len(devices)],
                "dtype": model_spec["dtype"],
                "local_files_only": bool(model_spec["local_files_only"]),
            },
            "output_dir": "overridden-by-orchestrator",
        }
        config_path = _write_protocol(protocol_dir / f"{model}-features.json", config)
        for shard in range(shard_count):
            shard_dir = output_root / "development" / model / "features/raw" / f"shard-{shard}"
            if _status_ok(shard_dir / "summary.json"):
                continue
            device = devices[len(feature_units) % len(devices)]
            name = f"features-{model}-shard-{shard}"
            feature_units.append(
                _unit(
                    [
                        sys.executable,
                        "-m",
                        "murac.cli",
                        "extract-features",
                        "--config",
                        str(config_path),
                        "--shard-index",
                        str(shard),
                        "--shard-count",
                        str(shard_count),
                        "--device",
                        device,
                        "--output-dir",
                        str(shard_dir),
                    ],
                    name=name,
                    repo_root=repo_root,
                    environment=environment,
                    log_dir=log_dir,
                )
            )
    feature_results = _parallel(feature_units, devices)
    if any(row["returncode"] != 0 for row in feature_results):
        return _fail_summary(output_root, "features", revision, feature_results)
    for model in models:
        merged = output_root / "development" / model / "features/raw/merged"
        if not _status_ok(
            merged / "summary.json", field="trajectory_count", expected=expected_trajectories
        ):
            merge_feature_shards(
                [
                    output_root
                    / "development"
                    / model
                    / "features/raw"
                    / f"shard-{shard}/feature_manifest.jsonl"
                    for shard in range(shard_count)
                ],
                merged,
            )

    reliability_units = []
    for model_index, (model, model_spec) in enumerate(manifest["models"].items()):
        records = output_root / "development" / model / "trajectories/merged/m1_records.jsonl"
        config = {
            "run_id": f"{manifest['experiment_id']}-{model}-reliability-4096",
            "input_records": str(records),
            "model": {
                "id": model_spec["id"],
                "revision": model_spec["revision"],
                "device": devices[model_index % len(devices)],
                "dtype": model_spec["dtype"],
                "local_files_only": bool(model_spec["local_files_only"]),
            },
            "generation": {
                "max_finalization_tokens": int(manifest["generation"]["max_finalization_tokens"]),
                "finalization_seed": int(manifest["generation"]["finalization_seed"]),
                "temperature": float(manifest["generation"]["temperature"]),
                "top_p": float(manifest["generation"]["top_p"]),
            },
            "reliability": {
                "prefix_limit": int(manifest["reliability"]["prefix_limit"]),
                "rollout_seeds": [int(value) for value in manifest["reliability"]["rollout_seeds"]],
            },
            "output_dir": "overridden-by-orchestrator",
        }
        config_path = _write_protocol(protocol_dir / f"{model}-reliability.json", config)
        for shard in range(shard_count):
            shard_dir = output_root / "development" / model / "reliability" / f"shard-{shard}"
            if _status_ok(shard_dir / "summary.json"):
                continue
            device = devices[len(reliability_units) % len(devices)]
            name = f"reliability-{model}-shard-{shard}"
            reliability_units.append(
                _unit(
                    [
                        sys.executable,
                        "-m",
                        "murac.cli",
                        "reliability-pilot",
                        "--config",
                        str(config_path),
                        "--shard-index",
                        str(shard),
                        "--shard-count",
                        str(shard_count),
                        "--device",
                        device,
                        "--output-dir",
                        str(shard_dir),
                    ],
                    name=name,
                    repo_root=repo_root,
                    environment=environment,
                    log_dir=log_dir,
                )
            )
    reliability_results = _parallel(reliability_units, devices)
    if any(row["returncode"] != 0 for row in reliability_results):
        return _fail_summary(output_root, "reliability", revision, reliability_results)
    reliability_audits = {}
    for model in models:
        merged = output_root / "development" / model / "reliability/merged"
        if not _status_ok(merged / "summary.json"):
            summary = merge_reliability_shards(
                [
                    output_root
                    / "development"
                    / model
                    / "reliability"
                    / f"shard-{shard}/reliability_records.jsonl"
                    for shard in range(shard_count)
                ],
                merged,
            )
        else:
            summary = json.loads((merged / "summary.json").read_text(encoding="utf-8"))
        trajectories = read_jsonl(
            output_root / "development" / model / "trajectories/merged/m1_records.jsonl"
        )
        expected_prefixes = sum(max(0, len(row["checkpoints"]) - 1) for row in trajectories)
        if int(summary["audit"]["prefix_count"]) != expected_prefixes:
            raise RuntimeError(f"reliability does not cover every actionable prefix: {model}")
        reliability_audits[model] = summary["audit"]

    view_summaries: dict[str, dict[str, Any]] = {"development": {}, "final": {}}
    for model, model_spec in manifest["models"].items():
        development_source = output_root / "development" / model
        final_trajectory = final_long_root / model_spec["final_trajectory_records"]
        final_features = final_long_root / model_spec["final_feature_manifest"]
        for horizon in [int(value) for value in manifest["horizons"]]:
            development_view = output_root / "views/development" / model / f"horizon-{horizon}"
            if not _status_ok(development_view / "summary.json"):
                derive_horizon_view(
                    {
                        "maximum_reasoning_tokens": horizon,
                        "trajectory_records": str(
                            development_source / "trajectories/merged/m1_records.jsonl"
                        ),
                        "feature_manifest": str(
                            development_source / "features/raw/merged/feature_manifest.jsonl"
                        ),
                        "reliability_records": str(
                            development_source / "reliability/merged/reliability_records.jsonl"
                        ),
                        "output_dir": str(development_view),
                    }
                )
            final_view = output_root / "views/final" / model / f"horizon-{horizon}"
            if not _status_ok(final_view / "summary.json"):
                derive_horizon_view(
                    {
                        "maximum_reasoning_tokens": horizon,
                        "trajectory_records": str(final_trajectory),
                        "feature_manifest": str(final_features),
                        "output_dir": str(final_view),
                    }
                )
            view_summaries["development"][f"{model}/{horizon}"] = json.loads(
                (development_view / "summary.json").read_text(encoding="utf-8")
            )
            view_summaries["final"][f"{model}/{horizon}"] = json.loads(
                (final_view / "summary.json").read_text(encoding="utf-8")
            )

    variants = ["murac-full", "murac-damage-disabled"]
    seeds = [int(value) for value in manifest["controller_training_seeds"]]
    horizons = [int(value) for value in manifest["horizons"]]
    training_units = []
    for model in models:
        for horizon in horizons:
            for variant in variants:
                for seed in seeds:
                    completed = (
                        output_root
                        / "controllers"
                        / model
                        / f"horizon-{horizon}"
                        / variant
                        / f"seed-{seed}/TRAIN_COMPLETED.json"
                    )
                    if _completed_for_revision(completed, revision, manifest_sha):
                        continue
                    device = devices[len(training_units) % len(devices)]
                    name = f"train-{model}-h{horizon}-{variant}-seed-{seed}"
                    training_units.append(
                        _unit(
                            [
                                sys.executable,
                                str(repo_root / "scripts/run_horizon_adapted_unit_v6.py"),
                                "--manifest",
                                str(manifest_path),
                                "--stage",
                                "train",
                                "--model",
                                model,
                                "--horizon",
                                str(horizon),
                                "--variant",
                                variant,
                                "--seed",
                                str(seed),
                                "--device",
                                device,
                                "--output-root",
                                str(output_root),
                            ],
                            name=name,
                            repo_root=repo_root,
                            environment=environment,
                            log_dir=log_dir,
                        )
                    )
    training_results = _parallel(training_units, devices)
    if any(row["returncode"] != 0 for row in training_results):
        return _fail_summary(output_root, "training", revision, training_results)

    margin_units = []
    reference_seed = int(manifest["reference_margin_seed"])
    for model in models:
        for horizon in horizons:
            margin_root = output_root / "margins" / model / f"horizon-{horizon}"
            report_path = margin_root / "common_margin_report.json"
            if _status_ok(report_path):
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if report.get("code_commit") == revision:
                    continue
            controller_root = output_root / "controllers" / model / f"horizon-{horizon}"
            view = output_root / "views/development" / model / f"horizon-{horizon}"
            device = devices[len(margin_units) % len(devices)]
            name = f"margin-{model}-h{horizon}"
            margin_units.append(
                _unit(
                    [
                        sys.executable,
                        str(repo_root / "scripts/select_common_margin_horizon_v6.py"),
                        "--trajectory-records",
                        str(view / "trajectories/m1_records.jsonl"),
                        "--feature-manifest",
                        str(view / "features/feature_manifest.jsonl"),
                        "--full-training-report",
                        str(
                            controller_root
                            / f"murac-full/seed-{reference_seed}/training/training_report.json"
                        ),
                        "--full-weights",
                        str(
                            controller_root
                            / f"murac-full/seed-{reference_seed}/training/controller.safetensors"
                        ),
                        "--disabled-training-report",
                        str(
                            controller_root
                            / "murac-damage-disabled"
                            / f"seed-{reference_seed}/training/training_report.json"
                        ),
                        "--disabled-weights",
                        str(
                            controller_root
                            / "murac-damage-disabled"
                            / f"seed-{reference_seed}/training/controller.safetensors"
                        ),
                        "--device",
                        device,
                        "--output-dir",
                        str(margin_root),
                    ],
                    name=name,
                    repo_root=repo_root,
                    environment=environment,
                    log_dir=log_dir,
                )
            )
    margin_results = _parallel(margin_units, devices)
    if any(row["returncode"] != 0 for row in margin_results):
        return _fail_summary(output_root, "margin", revision, margin_results)

    evaluation_units = []
    for model in models:
        for horizon in horizons:
            for variant in variants:
                for seed in seeds:
                    completed = (
                        output_root
                        / "controllers"
                        / model
                        / f"horizon-{horizon}"
                        / variant
                        / f"seed-{seed}/EVALUATE_COMPLETED.json"
                    )
                    if _completed_for_revision(completed, revision, manifest_sha):
                        continue
                    device = devices[len(evaluation_units) % len(devices)]
                    name = f"evaluate-{model}-h{horizon}-{variant}-seed-{seed}"
                    evaluation_units.append(
                        _unit(
                            [
                                sys.executable,
                                str(repo_root / "scripts/run_horizon_adapted_unit_v6.py"),
                                "--manifest",
                                str(manifest_path),
                                "--stage",
                                "evaluate",
                                "--model",
                                model,
                                "--horizon",
                                str(horizon),
                                "--variant",
                                variant,
                                "--seed",
                                str(seed),
                                "--device",
                                device,
                                "--output-root",
                                str(output_root),
                            ],
                            name=name,
                            repo_root=repo_root,
                            environment=environment,
                            log_dir=log_dir,
                        )
                    )
    evaluation_results = _parallel(evaluation_units, devices)
    if any(row["returncode"] != 0 for row in evaluation_results):
        return _fail_summary(output_root, "evaluation", revision, evaluation_results)

    summary = {
        "status": "ok",
        "experiment_id": manifest["experiment_id"],
        "code_commit": revision,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "start_gate_sha256": sha256_file(output_root / "START_GATE.json"),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "devices": devices,
        "cohort_audit": cohort_audit,
        "reliability_audits": reliability_audits,
        "view_summaries": view_summaries,
        "expected_controller_units": len(models) * len(horizons) * len(variants) * len(seeds),
        "collection_results": collection_results,
        "feature_results": feature_results,
        "reliability_results": reliability_results,
        "training_results": training_results,
        "margin_results": margin_results,
        "evaluation_results": evaluation_results,
        "base_model_generation_invoked": True,
        "final_test_margin_calibration_invoked": False,
    }
    atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--final-long-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--gpu-devices", default="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7"
    )
    parser.add_argument("--lock-only", action="store_true")
    return parser


def main() -> int:
    summary = orchestrate(build_parser().parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] in {"ok", "locked"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

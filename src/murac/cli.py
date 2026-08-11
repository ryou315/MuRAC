"""Unified command-line entry point."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml

from murac.analysis.checkpoint_schedule import compare_checkpoint_schedules
from murac.analysis.expected_oracle import analyze_expected_oracle
from murac.analysis.oracle_feasibility import analyze_m2
from murac.analysis.trajectory_structure import analyze_trajectory_structure
from murac.evaluation.baselines import evaluate_pilot_baselines
from murac.evaluation.conformal_thinking import evaluate_conformal_thinking
from murac.evaluation.learnstop import evaluate_learnstop
from murac.evaluation.lynx import evaluate_lynx
from murac.evaluation.reforc import evaluate_reforc
from murac.evaluation.replay import evaluate_replay
from murac.evaluation.terminator import evaluate_terminator
from murac.features.causalize import causalize_features
from murac.features.extract import extract_features, merge_feature_shards
from murac.generation.checkpoints import validate_checkpoints
from murac.generation.m1_collect import collect_m1, merge_m1_shards
from murac.generation.recheckpoint import recheckpoint_m1
from murac.generation.reliability import merge_reliability_shards, run_reliability_pilot
from murac.inference.online import benchmark_serving
from murac.labels.oracle import bellman_oracle
from murac.reproducibility import environment_fingerprint
from murac.statistics.comparison import compare_policy_family
from murac.training.ablation import run_controller_ablation_matrix
from murac.training.learnstop import train_learnstop
from murac.training.lynx import train_lynx
from murac.training.reforc import train_reforc
from murac.training.terminator import train_terminator
from murac.training.train import train_controller


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        value = yaml.safe_load(os.path.expandvars(handle.read()))
    if not isinstance(value, dict):
        raise TypeError("configuration root must be a mapping")
    return value


def _doctor(_: argparse.Namespace) -> int:
    print(json.dumps(environment_fingerprint(), indent=2, sort_keys=True))
    return 0


def _smoke(args: argparse.Namespace) -> int:
    config = _read_yaml(args.config)
    checkpoints = validate_checkpoints(config["checkpoints"])
    result = bellman_oracle(
        tuple(config["smoke_correctness"]),
        checkpoints,
        lambda_cost=float(config["lambda_cost"]),
        lambda_damage=float(config["lambda_damage"]),
        token_cost_denominator=float(config.get("fixed_budget_tokens", 1024.0)),
        controller_overhead=float(config.get("controller_overhead", 0.0)),
    )
    payload = {
        "status": "ok",
        "oracle_value": result.value,
        "actions": [step.action.value for step in result.steps],
    }
    print(json.dumps(payload, indent=2))
    return 0


def _config_with_overrides(args: argparse.Namespace) -> dict[str, Any]:
    config = copy.deepcopy(_read_yaml(args.config))
    if getattr(args, "shard_index", None) is not None:
        config["execution"] = {
            "shard_index": int(args.shard_index),
            "shard_count": int(args.shard_count),
        }
    if getattr(args, "device", None) is not None:
        config["model"]["device"] = str(args.device)
    if getattr(args, "output_dir", None) is not None:
        config["output_dir"] = str(args.output_dir)
    return config


def _collect_m1(args: argparse.Namespace) -> int:
    summary = collect_m1(_config_with_overrides(args))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _reliability(args: argparse.Namespace) -> int:
    summary = run_reliability_pilot(_config_with_overrides(args))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _recheckpoint_m1(args: argparse.Namespace) -> int:
    summary = recheckpoint_m1(_config_with_overrides(args))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _merge_m1(args: argparse.Namespace) -> int:
    summary = merge_m1_shards(args.inputs, args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _merge_reliability(args: argparse.Namespace) -> int:
    summary = merge_reliability_shards(args.inputs, args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _analyze_m2(args: argparse.Namespace) -> int:
    report = analyze_m2(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _analyze_expected_oracle(args: argparse.Namespace) -> int:
    report = analyze_expected_oracle(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _analyze_trajectory_structure(args: argparse.Namespace) -> int:
    report = analyze_trajectory_structure(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _compare_checkpoint_schedules(args: argparse.Namespace) -> int:
    report = compare_checkpoint_schedules(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _extract_features(args: argparse.Namespace) -> int:
    report = extract_features(_config_with_overrides(args))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _merge_features(args: argparse.Namespace) -> int:
    report = merge_feature_shards(args.inputs, args.output_dir)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _causalize_features(args: argparse.Namespace) -> int:
    report = causalize_features(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_controller(args: argparse.Namespace) -> int:
    report = train_controller(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _run_ablation_matrix(args: argparse.Namespace) -> int:
    report = run_controller_ablation_matrix(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _benchmark_serving(args: argparse.Namespace) -> int:
    report = benchmark_serving(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_reforc(args: argparse.Namespace) -> int:
    report = train_reforc(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_lynx(args: argparse.Namespace) -> int:
    report = train_lynx(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_learnstop(args: argparse.Namespace) -> int:
    report = train_learnstop(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _train_terminator(args: argparse.Namespace) -> int:
    report = train_terminator(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _evaluate_replay(args: argparse.Namespace) -> int:
    report = evaluate_replay(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _evaluate_reforc(args: argparse.Namespace) -> int:
    report = evaluate_reforc(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _evaluate_lynx(args: argparse.Namespace) -> int:
    report = evaluate_lynx(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _evaluate_learnstop(args: argparse.Namespace) -> int:
    report = evaluate_learnstop(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _evaluate_terminator(args: argparse.Namespace) -> int:
    report = evaluate_terminator(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _evaluate_conformal_thinking(args: argparse.Namespace) -> int:
    report = evaluate_conformal_thinking(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _evaluate_baselines(args: argparse.Namespace) -> int:
    report = evaluate_pilot_baselines(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _compare_policies(args: argparse.Namespace) -> int:
    report = compare_policy_family(_read_yaml(args.config))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _add_execution_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--device")
    parser.add_argument("--output-dir")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="murac")
    subparsers = parser.add_subparsers(dest="command", required=True)
    doctor = subparsers.add_parser("doctor")
    doctor.set_defaults(handler=_doctor)
    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--config", required=True)
    smoke.set_defaults(handler=_smoke)
    collect = subparsers.add_parser("collect-m1")
    collect.add_argument("--config", required=True)
    _add_execution_arguments(collect)
    collect.set_defaults(handler=_collect_m1)
    reliability = subparsers.add_parser("reliability-pilot")
    reliability.add_argument("--config", required=True)
    _add_execution_arguments(reliability)
    reliability.set_defaults(handler=_reliability)
    recheckpoint = subparsers.add_parser("recheckpoint-m1")
    recheckpoint.add_argument("--config", required=True)
    _add_execution_arguments(recheckpoint)
    recheckpoint.set_defaults(handler=_recheckpoint_m1)
    merge_m1 = subparsers.add_parser("merge-m1")
    merge_m1.add_argument("--inputs", nargs="+", required=True)
    merge_m1.add_argument("--output-dir", required=True)
    merge_m1.set_defaults(handler=_merge_m1)
    merge_reliability = subparsers.add_parser("merge-reliability")
    merge_reliability.add_argument("--inputs", nargs="+", required=True)
    merge_reliability.add_argument("--output-dir", required=True)
    merge_reliability.set_defaults(handler=_merge_reliability)
    m2 = subparsers.add_parser("analyze-m2")
    m2.add_argument("--config", required=True)
    m2.set_defaults(handler=_analyze_m2)
    expected_oracle = subparsers.add_parser("analyze-expected-oracle")
    expected_oracle.add_argument("--config", required=True)
    expected_oracle.set_defaults(handler=_analyze_expected_oracle)
    trajectory_structure = subparsers.add_parser("analyze-trajectory-structure")
    trajectory_structure.add_argument("--config", required=True)
    trajectory_structure.set_defaults(handler=_analyze_trajectory_structure)
    schedule_comparison = subparsers.add_parser("compare-checkpoint-schedules")
    schedule_comparison.add_argument("--config", required=True)
    schedule_comparison.set_defaults(handler=_compare_checkpoint_schedules)
    features = subparsers.add_parser("extract-features")
    features.add_argument("--config", required=True)
    _add_execution_arguments(features)
    features.set_defaults(handler=_extract_features)
    merge_features = subparsers.add_parser("merge-features")
    merge_features.add_argument("--inputs", nargs="+", required=True)
    merge_features.add_argument("--output-dir", required=True)
    merge_features.set_defaults(handler=_merge_features)
    causal_features = subparsers.add_parser("causalize-features")
    causal_features.add_argument("--config", required=True)
    causal_features.set_defaults(handler=_causalize_features)
    train = subparsers.add_parser("train-controller")
    train.add_argument("--config", required=True)
    train.set_defaults(handler=_train_controller)
    ablation = subparsers.add_parser("run-ablation-matrix")
    ablation.add_argument("--config", required=True)
    ablation.set_defaults(handler=_run_ablation_matrix)
    reforc = subparsers.add_parser("train-reforc")
    reforc.add_argument("--config", required=True)
    reforc.set_defaults(handler=_train_reforc)
    lynx = subparsers.add_parser("train-lynx")
    lynx.add_argument("--config", required=True)
    lynx.set_defaults(handler=_train_lynx)
    learnstop = subparsers.add_parser("train-learnstop")
    learnstop.add_argument("--config", required=True)
    learnstop.set_defaults(handler=_train_learnstop)
    terminator = subparsers.add_parser("train-terminator")
    terminator.add_argument("--config", required=True)
    terminator.set_defaults(handler=_train_terminator)
    replay = subparsers.add_parser("evaluate-replay")
    replay.add_argument("--config", required=True)
    replay.set_defaults(handler=_evaluate_replay)
    reforc_evaluation = subparsers.add_parser("evaluate-reforc")
    reforc_evaluation.add_argument("--config", required=True)
    reforc_evaluation.set_defaults(handler=_evaluate_reforc)
    lynx_evaluation = subparsers.add_parser("evaluate-lynx")
    lynx_evaluation.add_argument("--config", required=True)
    lynx_evaluation.set_defaults(handler=_evaluate_lynx)
    learnstop_evaluation = subparsers.add_parser("evaluate-learnstop")
    learnstop_evaluation.add_argument("--config", required=True)
    learnstop_evaluation.set_defaults(handler=_evaluate_learnstop)
    terminator_evaluation = subparsers.add_parser("evaluate-terminator")
    terminator_evaluation.add_argument("--config", required=True)
    terminator_evaluation.set_defaults(handler=_evaluate_terminator)
    conformal_evaluation = subparsers.add_parser("evaluate-conformal-thinking")
    conformal_evaluation.add_argument("--config", required=True)
    conformal_evaluation.set_defaults(handler=_evaluate_conformal_thinking)
    baselines = subparsers.add_parser("evaluate-baselines")
    baselines.add_argument("--config", required=True)
    baselines.set_defaults(handler=_evaluate_baselines)
    comparison = subparsers.add_parser("compare-policies")
    comparison.add_argument("--config", required=True)
    comparison.set_defaults(handler=_compare_policies)
    systems = subparsers.add_parser("benchmark-serving")
    systems.add_argument("--config", required=True)
    systems.set_defaults(handler=_benchmark_serving)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

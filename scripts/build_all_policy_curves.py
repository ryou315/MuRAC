"""Build complete learned-policy curves from archived row-level outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, NoReturn

from murac.evaluation.selection_resolver import (
    SelectionRequest,
    resolve_frozen_selection,
)
from murac.statistics.curve_reaggregation import summarize_curve_method_rows

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260804
COMPARATOR_FREEZE_COMMIT = "9a446a338bd47a0be6fdf9cbc9f4fd56eee94a6a"

MODELS = {
    "qwen3-8b": {
        "display": "Qwen3-8B",
        "config": "qwen",
        "development": "development-qwen",
    },
    "deepseek-r1-distill-llama-8b": {
        "display": "DeepSeek-R1-Distill-Llama-8B",
        "config": "deepseek_llama",
        "development": "development-deepseek",
    },
}

DATASETS = {
    "math500": {"display": "MATH-500", "config": "math500"},
    "aime-2024-2025": {"display": "AIME 2024--2025", "config": "aime"},
}

FAMILIES = (
    {
        "id": "murac_open_loop",
        "display": "MuRAC open-loop surrogate",
        "adaptation": "development-trained open-loop surrogate; frozen at final evaluation",
        "directory": "murac-open-loop-v4",
        "report": "replay_report.json",
        "rows": "operating_curve_rows.jsonl",
        "report_key": "operating_curve",
        "expected_points": 15,
        "parameter": "stop_margin",
    },
    {
        "id": "reforc_shared_forecaster",
        "display": "Re-FORC-style shared-framework forecaster",
        "adaptation": "shared-framework forecaster fitted before final evaluation",
        "directory": "reforc",
        "report": "reforc_report.json",
        "rows": "policy_rows.jsonl",
        "report_key": "methods",
        "expected_points": 6,
        "parameter": "cost_coefficient",
    },
    {
        "id": "lynx_fixed_probe",
        "display": "LYNX-style fixed-checkpoint probe",
        "adaptation": "fixed checkpoint probe with development-only threshold calibration",
        "directory": "lynx",
        "report": "lynx_report.json",
        "rows": "policy_rows.jsonl",
        "report_key": "methods",
        "expected_points": 3,
        "parameter": "confidence",
    },
    {
        "id": "terminator_checkpoint_adaptation",
        "display": "TERMINATOR-style checkpoint adaptation",
        "adaptation": "learned checkpoint adapter frozen before final evaluation",
        "directory": "terminator",
        "report": "terminator_report.json",
        "rows": "policy_rows.jsonl",
        "report_key": "methods",
        "expected_points": 6,
        "parameter": "threshold,persistence_window",
    },
    {
        "id": "conformal_fixed_probe",
        "display": "Conformal-Thinking-style fixed-checkpoint risk rule",
        "adaptation": "fixed probe with development-only conformal risk calibration",
        "directory": "conformal-thinking",
        "report": "conformal_thinking_report.json",
        "rows": "policy_rows.jsonl",
        "report_key": "methods",
        "expected_points": 2,
        "parameter": "risk_profile",
    },
    {
        "id": "learnstop_scalar",
        "display": "LearnStop-style scalar-feature stopper",
        "adaptation": "scalar-feature stopper fitted before final evaluation",
        "directory": "learnstop",
        "report": "learnstop_report.json",
        "rows": "policy_rows.jsonl",
        "report_key": "methods",
        "expected_points": 2,
        "parameter": "risk_alpha",
    },
)

EVENTS = {
    "negative_flip": "negative_flip_incident",
    "positive_flip": "positive_flip_capture",
    "premature_stop": "premature_stop_error",
    "prevented_damage": "prevented_full_budget_damage",
}


def reject_constant(value: str) -> NoReturn:
    raise ValueError(f"non-standard JSON constant: {value}")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def parameter(method: str, family_id: str, metrics: dict[str, Any]) -> tuple[Any, ...]:
    if family_id == "murac_open_loop":
        value = float(metrics["stop_margin"])
        return (value, None, None)
    if family_id == "reforc_shared_forecaster":
        return (float(method.removeprefix("reforc-c")), None, None)
    if family_id == "lynx_fixed_probe":
        return (float(method.removeprefix("lynx-c")), None, None)
    if family_id == "terminator_checkpoint_adaptation":
        match = re.fullmatch(r"terminator-t([0-9.]+)-w([0-9]+)", method)
        if match is None:
            raise ValueError(f"unexpected TERMINATOR method: {method}")
        threshold, window = float(match.group(1)), int(match.group(2))
        return (f"{threshold:g}|{window}", threshold, window)
    if family_id == "conformal_fixed_probe":
        return (method.removeprefix("conformal-thinking-"), None, None)
    if family_id == "learnstop_scalar":
        return (float(method.removeprefix("learnstop-a")), None, None)
    raise ValueError(family_id)


def config_path(root: Path, dataset: str, model: str, family_id: str) -> Path:
    group = f"{dataset}-{model}"
    if family_id == "murac_open_loop":
        return (
            root
            / "04_SOURCE_DATA_AND_AUDIT/source_data/accepted_numeric_artifacts_v4"
            / "final_replays/evaluation"
            / group
            / "murac-open-loop-v4/resolved_config.json"
        )
    prefix = {
        "reforc_shared_forecaster": "reforc",
        "lynx_fixed_probe": "lynx",
        "terminator_checkpoint_adaptation": "terminator",
        "conformal_fixed_probe": "conformal_thinking",
        "learnstop_scalar": "learnstop",
    }[family_id]
    filename = (
        f"m4_{prefix}_final_{DATASETS[dataset]['config']}_"
        f"{MODELS[model]['config']}_causal_v3.yaml"
    )
    return (
        root
        / "05_REPRODUCIBILITY/source/configs/experiment/corrective_v3"
        / filename
    )


def comparison_config(root: Path, dataset: str, model: str) -> Path:
    filename = (
        f"m4_compare_final_{DATASETS[dataset]['config']}_"
        f"{MODELS[model]['config']}_causal_v3.yaml"
    )
    return (
        root
        / "05_REPRODUCIBILITY/source/configs/experiment/corrective_v3"
        / filename
    )


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def metric_columns(metrics: dict[str, Any]) -> dict[str, Any]:
    output = {
        "accuracy": metrics["accuracy"]["estimate"],
        "accuracy_ci95_low": metrics["accuracy"]["lower"],
        "accuracy_ci95_high": metrics["accuracy"]["upper"],
        "mean_reasoning_tokens": metrics["reasoning_tokens"]["estimate"],
        "reasoning_tokens_ci95_low": metrics["reasoning_tokens"]["lower"],
        "reasoning_tokens_ci95_high": metrics["reasoning_tokens"]["upper"],
        "mean_total_tokens": metrics["total_tokens"]["estimate"],
        "tokens_ci95_low": metrics["total_tokens"]["lower"],
        "tokens_ci95_high": metrics["total_tokens"]["upper"],
    }
    for prefix, source in EVENTS.items():
        interval = metrics[f"{source}_rate"]
        exact = metrics["sparse_event_item_sensitivity"][source]
        degenerate = (
            float(interval["estimate"]) == 0.0
            and float(interval["lower"]) == 0.0
            and float(interval["upper"]) == 0.0
        )
        output.update(
            {
                f"{prefix}_rate": interval["estimate"],
                f"{prefix}_ci95_low": interval["lower"],
                f"{prefix}_ci95_high": interval["upper"],
                f"{prefix}_interval_character": (
                    "degenerate_descriptive_percentile_interval"
                    if degenerate
                    else "item_cluster_bootstrap"
                ),
                f"{prefix}_item_exact_estimate": exact["estimate"],
                f"{prefix}_item_exact_ci95_low": exact["lower"],
                f"{prefix}_item_exact_ci95_high": exact["upper"],
                f"{prefix}_item_event_count": exact["event_items"],
                f"{prefix}_item_exact_method": exact["method"],
            }
        )
    return output


def assert_report_matches_rows(
    reported: dict[str, Any],
    rebuilt: dict[str, Any],
    *,
    context: str,
    tolerance: float = 1e-12,
) -> None:
    """Fail closed if an archived report is not supported by its row file."""

    if int(reported["trajectory_count"]) != int(rebuilt["trajectory_count"]):
        raise ValueError(f"{context}: trajectory count differs from row reconstruction")
    if int(reported["item_count"]) != int(rebuilt["item_count"]):
        raise ValueError(f"{context}: item count differs from row reconstruction")
    metric_names = (
        "accuracy",
        "reasoning_tokens",
        "total_tokens",
        *[f"{source}_rate" for source in EVENTS.values()],
    )
    for metric_name in metric_names:
        for field in ("estimate", "lower", "upper"):
            difference = abs(
                float(reported[metric_name][field]) - float(rebuilt[metric_name][field])
            )
            if difference > tolerance:
                raise ValueError(
                    f"{context}: {metric_name}.{field} row/report mismatch {difference:.3g}"
                )


def selection_freeze_commit(
    *, family_id: str, dataset: str, report: dict[str, Any]
) -> tuple[str, str]:
    if family_id == "murac_open_loop":
        commit = str(report.get("code_commit", ""))
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("MuRAC report lacks a full development/final replay code commit")
        return commit, "archived development-selection/replay implementation"
    return COMPARATOR_FREEZE_COMMIT, "MATH/AIME comparator and causal-grid freeze"


def build(args: argparse.Namespace) -> dict[str, Any]:
    root = args.package_root.resolve()
    output_dir = args.output_dir.resolve()
    analysis_root = (
        root
        / "04_SOURCE_DATA_AND_AUDIT/source_data/accepted_numeric_artifacts_v4/analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "all_learned_policy_operating_curves_v5.csv"
    rows_path = output_dir / "all_learned_policy_rows_v5.jsonl"
    selection_path = output_dir / "frozen_operating_point_selections_v5.json"
    manifest_path = output_dir / "all_policy_curve_build_manifest_v5.json"
    aggregate: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    input_snapshots: list[dict[str, Any]] = []
    protocol_path = (
        root / "05_REPRODUCIBILITY/source/docs/FROZEN_OPERATING_POINTS.md"
    )

    with rows_path.open("w", encoding="utf-8", newline="\n") as combined_rows:
        for model, model_spec in MODELS.items():
            for dataset, dataset_spec in DATASETS.items():
                group = f"{dataset}-{model}"
                for family in FAMILIES:
                    source_dir = analysis_root / group / str(family["directory"])
                    report_path = source_dir / str(family["report"])
                    source_rows_path = source_dir / str(family["rows"])
                    source_config = config_path(root, dataset, model, str(family["id"]))
                    compare_config = comparison_config(root, dataset, model)
                    development_report = (
                        analysis_root.parent
                        / "accepted_development"
                        / str(model_spec["development"])
                        / "damage-matrix/damage-full/evaluation/replay_report.json"
                    )
                    if family["id"] == "murac_open_loop":
                        evidence_files = [development_report]
                    else:
                        evidence_files = [protocol_path, source_config, compare_config]
                    for source in (
                        report_path,
                        source_rows_path,
                        source_config,
                        compare_config,
                        *evidence_files,
                    ):
                        if not source.is_file():
                            raise FileNotFoundError(source)
                    resolution = resolve_frozen_selection(
                        root,
                        SelectionRequest(
                            model_id=model,
                            dataset_id=dataset,
                            method_family=str(family["id"]),
                            evidence_files=tuple(
                                relative(path, root) for path in evidence_files
                            ),
                        ),
                    )
                    selected = resolution.selected_method_id
                    role = resolution.selection_role
                    rule = resolution.selection_rule
                    evidence_scope = resolution.selection_evidence_scope
                    report = load_json(report_path)
                    methods = report[str(family["report_key"])]
                    if len(methods) != int(family["expected_points"]):
                        raise ValueError(
                            f"{group}/{family['id']}: expected {family['expected_points']} "
                            f"points, found {len(methods)}"
                        )
                    if selected not in methods:
                        raise ValueError(f"missing selected method {selected}")
                    report_hash = sha256(report_path)
                    rows_hash = sha256(source_rows_path)
                    config_hash = sha256(source_config)
                    compare_hash = sha256(compare_config)
                    ordered = sorted(
                        methods.items(),
                        key=lambda item: parameter(
                            item[0], str(family["id"]), item[1]
                        )[1:]
                        if family["id"] == "terminator_checkpoint_adaptation"
                        else parameter(item[0], str(family["id"]), item[1])[0],
                    )
                    point_map: dict[str, dict[str, Any]] = {}
                    for point_index, (method, metrics) in enumerate(ordered):
                        value, threshold, window = parameter(
                            method, str(family["id"]), metrics
                        )
                        is_selected = method == selected
                        snapshot = hashlib.sha256(
                            f"{report_hash}:{rows_hash}:{config_hash}:{method}".encode()
                        ).hexdigest()
                        point = {
                            "model": model_spec["display"],
                            "model_id": model,
                            "dataset": dataset_spec["display"],
                            "dataset_id": dataset,
                            "method_family": family["id"],
                            "method_id": method,
                            "method_display_name": family["display"],
                            "adaptation_scope": family["adaptation"],
                            "tuning_parameter_name": family["parameter"],
                            "tuning_parameter_value": value,
                            "threshold": threshold,
                            "persistence_window": window,
                            "point_index": point_index,
                            "selected": is_selected,
                            "selection_role": role if is_selected else "curve_candidate",
                            "selection_rule": rule if is_selected else "not selected",
                            "selection_evidence_scope": evidence_scope if is_selected else "n/a",
                            "final_test_outcomes_consulted_for_selection": False,
                            "item_count": metrics["item_count"],
                            "trajectory_count": metrics["trajectory_count"],
                            "decoder_seed_count": None,
                            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                            "bootstrap_seed": BOOTSTRAP_SEED,
                            "bootstrap_unit": "item; decoder seeds nested within item",
                            "confidence_level": 0.95,
                            "positive_flip_applicable": True,
                            "source_config": relative(source_config, root),
                            "source_config_sha256": config_hash,
                            "source_report": relative(report_path, root),
                            "source_report_sha256": report_hash,
                            "source_rows": relative(source_rows_path, root),
                            "source_rows_sha256": rows_hash,
                            "method_rows_sha256": None,
                            "comparison_config": relative(compare_config, root),
                            "comparison_config_sha256": compare_hash,
                            "source_code_commit": report.get("code_commit"),
                            "snapshot_sha256": snapshot,
                            **metric_columns(metrics),
                        }
                        aggregate.append(point)
                        point_map[method] = point

                    method_counts = {method: 0 for method in methods}
                    item_ids = {method: set() for method in methods}
                    decoder_seeds = {method: set() for method in methods}
                    method_digests = {method: hashlib.sha256() for method in methods}
                    source_method_rows: dict[str, list[dict[str, Any]]] = {
                        method: [] for method in methods
                    }
                    with source_rows_path.open(encoding="utf-8") as source_rows:
                        for line_number, line in enumerate(source_rows, start=1):
                            if not line.strip():
                                continue
                            row = json.loads(line, parse_constant=reject_constant)
                            method = str(row["method"])
                            if method not in point_map:
                                raise ValueError(
                                    f"{source_rows_path}:{line_number}: unknown method {method}"
                                )
                            point = point_map[method]
                            source_method_rows[method].append(row)
                            method_counts[method] += 1
                            item_ids[method].add(str(row["item_id"]))
                            decoder_seeds[method].add(int(row["trajectory_seed"]))
                            method_digests[method].update(
                                (
                                    json.dumps(
                                        row,
                                        ensure_ascii=False,
                                        sort_keys=True,
                                        allow_nan=False,
                                    )
                                    + "\n"
                                ).encode("utf-8")
                            )
                            normalized = {
                                "model_id": model,
                                "dataset_id": dataset,
                                "method_family": family["id"],
                                "method_id": method,
                                "tuning_parameter_name": family["parameter"],
                                "tuning_parameter_value": point["tuning_parameter_value"],
                                "point_index": point["point_index"],
                                "selected": point["selected"],
                                "selection_role": point["selection_role"],
                                "source_rows": point["source_rows"],
                                "source_rows_sha256": rows_hash,
                                "snapshot_sha256": point["snapshot_sha256"],
                                **{key: value for key, value in row.items() if key != "method"},
                            }
                            combined_rows.write(
                                json.dumps(
                                    normalized,
                                    ensure_ascii=False,
                                    sort_keys=True,
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                    for method, point in point_map.items():
                        rebuilt = summarize_curve_method_rows(
                            source_method_rows[method],
                            resamples=BOOTSTRAP_RESAMPLES,
                            seed=BOOTSTRAP_SEED,
                        )
                        assert_report_matches_rows(
                            methods[method],
                            rebuilt,
                            context=f"{group}/{family['id']}/{method}",
                        )
                        point.update(metric_columns(rebuilt))
                        if method_counts[method] != int(point["trajectory_count"]):
                            raise ValueError(f"trajectory count mismatch for {group}/{method}")
                        if len(item_ids[method]) != int(point["item_count"]):
                            raise ValueError(f"item count mismatch for {group}/{method}")
                        point["decoder_seed_count"] = len(decoder_seeds[method])
                        point["method_rows_sha256"] = method_digests[method].hexdigest()

                    selection_commit_report = report
                    if family["id"] == "murac_open_loop":
                        selection_commit_report = load_json(development_report)
                    selection_point = point_map[selected]
                    freeze_commit, freeze_basis = selection_freeze_commit(
                        family_id=str(family["id"]),
                        dataset=dataset,
                        report=selection_commit_report,
                    )
                    selections.append(
                        {
                            "model_id": model,
                            "dataset_id": dataset,
                            "method_family": family["id"],
                            "selected_method_id": selected,
                            "tuning_parameter_name": family["parameter"],
                            "tuning_parameter_value": selection_point[
                                "tuning_parameter_value"
                            ],
                            "selection_role": role,
                            "selection_rule": rule,
                            "selection_evidence_scope": evidence_scope,
                            "final_test_outcomes_consulted": False,
                            "selection_freeze_commit": freeze_commit,
                            "selection_freeze_basis": freeze_basis,
                            "selection_evidence": [
                                {
                                    "file": relative(path, root),
                                    "sha256": sha256(path),
                                }
                                for path in evidence_files
                            ],
                            "selection_resolver_accessed_paths": list(
                                resolution.accessed_paths
                            ),
                            "selection_resolver_final_outcome_paths_accessed": list(
                                resolution.final_outcome_paths_accessed
                            ),
                            "expected_selections_used_as_answer_source": (
                                resolution.expected_selections_used_as_answer_source
                            ),
                            "source_config": selection_point["source_config"],
                            "source_config_sha256": config_hash,
                            "snapshot_sha256": selection_point["snapshot_sha256"],
                        }
                    )
                    input_snapshots.append(
                        {
                            "model_id": model,
                            "dataset_id": dataset,
                            "method_family": family["id"],
                            "report_sha256": report_hash,
                            "rows_sha256": rows_hash,
                            "config_sha256": config_hash,
                        }
                    )

    fieldnames = list(aggregate[0])
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(aggregate)
    write_json(
        selection_path,
        {
            "status": "frozen",
            "protocol": "REVISION_CONTROL/OPERATING_CURVE_PROTOCOL.md",
            "comparator_freeze_commit": COMPARATOR_FREEZE_COMMIT,
            "record_count": len(selections),
            "records": selections,
        },
    )
    manifest = {
        "status": "ok",
        "curve_group_count": len(MODELS) * len(DATASETS) * len(FAMILIES),
        "point_count": len(aggregate),
        "selected_point_count": sum(bool(point["selected"]) for point in aggregate),
        "row_count": sum(int(point["trajectory_count"]) for point in aggregate),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "outputs": {
            relative(csv_path, root): sha256(csv_path),
            relative(rows_path, root): sha256(rows_path),
            relative(selection_path, root): sha256(selection_path),
        },
        "input_snapshots": input_snapshots,
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = build(args)
    print(json.dumps(manifest, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

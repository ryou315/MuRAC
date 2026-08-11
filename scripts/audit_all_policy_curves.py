"""Fail-closed audit of curve support, reaggregation, and selection provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from murac.evaluation.selection_resolver import (
    SelectionRequest,
    SelectionResolution,
    resolve_frozen_selection,
)
from murac.statistics.curve_reaggregation import item_any_event_exact_interval

EXPECTED_GRIDS = {
    "murac_open_loop": {
        (value, "", "")
        for value in (
            "-1.0", "-0.5", "-0.3", "-0.2", "-0.1", "-0.05", "0.0",
            "0.02", "0.05", "0.1", "0.2", "0.3", "0.5", "0.75", "1.0",
        )
    },
    "reforc_shared_forecaster": {
        (value, "", "") for value in ("0.0", "0.1", "0.2", "0.4", "0.8", "1.6")
    },
    "lynx_fixed_probe": {
        (value, "", "") for value in ("0.8", "0.9", "0.95")
    },
    "terminator_checkpoint_adaptation": {
        (f"{threshold}|{window}", threshold, window)
        for threshold in ("0.5", "0.7", "0.9")
        for window in ("1", "2")
    },
    "conformal_fixed_probe": {
        ("balanced", "", ""), ("conservative", "", "")
    },
    "learnstop_scalar": {("0.15", "", ""), ("0.2", "", "")},
}

EXPECTED_SELECTIONS = {
    "murac_open_loop": {
        "qwen3-8b": "murac-open-loop-v4-margin-0",
        "deepseek-r1-distill-llama-8b": "murac-open-loop-v4-margin-0.5",
    },
    "reforc_shared_forecaster": {"*": "reforc-c0.8"},
    "lynx_fixed_probe": {"*": "lynx-c0.8"},
    "terminator_checkpoint_adaptation": {
        "qwen3-8b": "terminator-t0.5-w1",
        "deepseek-r1-distill-llama-8b": "terminator-t0.9-w2",
    },
    "conformal_fixed_probe": {"*": "conformal-thinking-balanced"},
    "learnstop_scalar": {"*": "learnstop-a0.15"},
}

AGGREGATE_METRICS = {
    "accuracy": ("accuracy", "accuracy_ci95_low", "accuracy_ci95_high"),
    "reasoning_tokens": (
        "mean_reasoning_tokens",
        "reasoning_tokens_ci95_low",
        "reasoning_tokens_ci95_high",
    ),
    "total_tokens": ("mean_total_tokens", "tokens_ci95_low", "tokens_ci95_high"),
    "negative_flip_incident_rate": (
        "negative_flip_rate", "negative_flip_ci95_low", "negative_flip_ci95_high",
    ),
    "positive_flip_capture_rate": (
        "positive_flip_rate", "positive_flip_ci95_low", "positive_flip_ci95_high",
    ),
    "premature_stop_error_rate": (
        "premature_stop_rate", "premature_stop_ci95_low", "premature_stop_ci95_high",
    ),
    "prevented_full_budget_damage_rate": (
        "prevented_damage_rate", "prevented_damage_ci95_low", "prevented_damage_ci95_high",
    ),
}

EVENT_PREFIXES = {
    "negative_flip_incident": "negative_flip",
    "positive_flip_capture": "positive_flip",
    "premature_stop_error": "premature_stop",
    "prevented_full_budget_damage": "prevented_damage",
}

ROW_METRICS = {
    "accuracy": "correct",
    "reasoning_tokens": "reasoning_tokens",
    "total_tokens": "total_tokens",
    "negative_flip_incident_rate": "negative_flip_incident",
    "positive_flip_capture_rate": "positive_flip_capture",
    "premature_stop_error_rate": "premature_stop_error",
    "prevented_full_budget_damage_rate": "prevented_full_budget_damage",
}


def reject_constant(value: str) -> NoReturn:
    raise ValueError(f"non-standard JSON constant: {value}")


def strict_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def truth(value: str) -> bool:
    lowered = value.lower()
    if lowered not in {"true", "false"}:
        raise ValueError(f"not a boolean: {value}")
    return lowered == "true"


def finite(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite {key} for {row.get('method_id', '<unknown>')}")
    return value


def expected_selection(family: str, model: str) -> str:
    choices = EXPECTED_SELECTIONS[family]
    return choices.get(model, choices.get("*", ""))


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def reconstruct_frozen_selections_with_evidence(
    root: Path,
    selection_artifact: dict[str, Any],
) -> tuple[
    dict[tuple[str, str, str], str],
    dict[tuple[str, str, str], SelectionResolution],
]:
    """Reconstruct only through the production fail-closed selection resolver."""

    reconstructed: dict[tuple[str, str, str], str] = {}
    resolutions: dict[tuple[str, str, str], SelectionResolution] = {}
    for record in selection_artifact["records"]:
        key = (record["model_id"], record["dataset_id"], record["method_family"])
        if key in reconstructed:
            raise ValueError(f"duplicate selection record: {key}")
        resolution = resolve_frozen_selection(
            root,
            SelectionRequest(
                model_id=key[0],
                dataset_id=key[1],
                method_family=key[2],
                evidence_files=tuple(
                    str(entry["file"]) for entry in record["selection_evidence"]
                ),
            ),
        )
        reconstructed[key] = resolution.selected_method_id
        resolutions[key] = resolution
    return reconstructed, resolutions


def reconstruct_frozen_selections(
    root: Path,
    selection_artifact: dict[str, Any],
) -> dict[tuple[str, str, str], str]:
    """Compatibility wrapper returning only the independently resolved answers."""

    reconstructed, _ = reconstruct_frozen_selections_with_evidence(
        root, selection_artifact
    )
    return reconstructed


def _git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise ValueError(f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result.stdout


def verify_selection_git_provenance(
    root: Path, repo: Path, records: list[dict[str, Any]]
) -> dict[str, Any]:
    head = _git(repo, "rev-parse", "HEAD").strip()
    commits: set[str] = set()
    blob_checks = 0
    config_checks = 0
    protocol_checks = 0
    unique_blobs: set[tuple[str, str]] = set()
    prefix = "05_REPRODUCIBILITY/source/"
    for record in records:
        commit = str(record["selection_freeze_commit"])
        commits.add(commit)
        _git(repo, "cat-file", "-e", f"{commit}^{{commit}}")
        result = subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, head],
            check=False,
            capture_output=True,
        )
        if result.returncode != 0:
            raise ValueError(f"selection commit {commit} is not an ancestor of {head}")
        if record["method_family"] == "murac_open_loop":
            continue
        evidence_paths = [str(item["file"]) for item in record["selection_evidence"]]
        if str(record["source_config"]) not in evidence_paths:
            raise ValueError("comparator source config is absent from selection evidence")
        for package_path in evidence_paths:
            if not package_path.startswith(prefix):
                raise ValueError(f"unmapped reproducibility evidence: {package_path}")
            repo_path = package_path.removeprefix(prefix)
            frozen_bytes = subprocess.run(
                ["git", "-C", str(repo), "show", f"{commit}:{repo_path}"],
                check=False,
                capture_output=True,
            )
            if frozen_bytes.returncode != 0:
                raise ValueError(
                    f"selection evidence missing at freeze commit: {commit}:{repo_path}"
                )
            if frozen_bytes.stdout != (root / package_path).read_bytes():
                raise ValueError(f"selection evidence changed after freeze: {package_path}")
            blob_checks += 1
            unique_blobs.add((commit, repo_path))
            if repo_path.endswith((".yaml", ".yml")):
                config_checks += 1
            if repo_path == "docs/FROZEN_OPERATING_POINTS.md":
                protocol_checks += 1
    return {
        "head": head,
        "commits_verified": sorted(commits),
        "selection_evidence_blob_checks": blob_checks,
        "unique_selection_evidence_blobs": len(unique_blobs),
        "selection_configs_byte_identical_to_freeze": config_checks,
        "selection_protocols_byte_identical_to_freeze": protocol_checks,
    }


def _decision_signature(record: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(record["item_id"]),
        int(record["trajectory_seed"]),
        int(record["stop_index"]),
        float(record["reasoning_tokens"]),
        float(record["total_tokens"]),
        bool(record["correct"]),
        bool(record["negative_flip_incident"]),
        bool(record["positive_flip_capture"]),
        bool(record["premature_stop_error"]),
        bool(record["prevented_full_budget_damage"]),
    )


def validate_curve_group(
    model: str, dataset: str, family: str, rows: list[dict[str, str]]
) -> None:
    observed_grid = {
        (row["tuning_parameter_value"], row["threshold"], row["persistence_window"])
        for row in rows
    }
    if observed_grid != EXPECTED_GRIDS[family]:
        raise ValueError(f"incomplete or duplicate parameter grid: {model}/{dataset}/{family}")
    indexes = sorted(int(row["point_index"]) for row in rows)
    if indexes != list(range(len(EXPECTED_GRIDS[family]))):
        raise ValueError(f"non-contiguous point indexes: {model}/{dataset}/{family}")
    selected = [row for row in rows if truth(row["selected"])]
    if len(selected) != 1:
        raise ValueError(f"expected one selected point: {model}/{dataset}/{family}")
    if selected[0]["selection_evidence_scope"] not in {
        "development_only", "development_calibration_only", "no_outcomes_consulted",
        "no_final_outcomes_consulted",
    }:
        raise ValueError(f"unapproved selection scope: {model}/{dataset}/{family}")


def verify_method_row_support(
    point: dict[str, str],
    method_rows: list[dict[str, Any]],
    method_rows_sha256: str,
) -> None:
    if not method_rows:
        raise ValueError(f"aggregate point has no independent rows: {point['method_id']}")
    if method_rows_sha256 != point["method_rows_sha256"]:
        raise ValueError(f"method row hash mismatch: {point['method_id']}")


def compare_reaggregation(
    point: dict[str, str], rebuilt: dict[str, Any], *, tolerance: float = 1e-12
) -> tuple[int, float]:
    mismatches = 0
    maximum = 0.0
    for metric_name, columns in AGGREGATE_METRICS.items():
        for field, column in zip(("estimate", "lower", "upper"), columns, strict=True):
            difference = abs(float(rebuilt[metric_name][field]) - finite(point, column))
            maximum = max(maximum, difference)
            mismatches += difference > tolerance
    for event_name, prefix in EVENT_PREFIXES.items():
        exact = rebuilt["sparse_event_item_sensitivity"][event_name]
        for field, column in (
            ("estimate", f"{prefix}_item_exact_estimate"),
            ("lower", f"{prefix}_item_exact_ci95_low"),
            ("upper", f"{prefix}_item_exact_ci95_high"),
        ):
            difference = abs(float(exact[field]) - finite(point, column))
            maximum = max(maximum, difference)
            mismatches += difference > tolerance
    return mismatches, maximum


def classify_decision_plateau(
    family: str, methods: list[str], report: dict[str, Any]
) -> tuple[str, str]:
    if family != "learnstop_scalar":
        return (
            "observed_decision_plateau",
            "distinct parameter rows yield identical audited stop decisions",
        )
    calibrations = report.get("calibrations", {})
    for method in methods:
        key = str(float(method.removeprefix("learnstop-a")))
        selected = calibrations.get(key, {}).get("selected", {})
        if selected.get("fallback") is not True or selected.get("threshold") is not None:
            raise ValueError("undocumented LearnStop plateau")
    return (
        "documented_decision_plateau",
        "both alpha calibrations record fallback=true and threshold=null",
    )


def independently_reaggregate_method_rows(
    rows: list[dict[str, Any]], *, resamples: int = 2000, seed: int = 20260804
) -> dict[str, Any]:
    """Audit implementation independent of the production curve summarizer."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(row)
    item_ids = sorted(grouped)
    if not item_ids:
        raise ValueError("cannot reaggregate an empty method")
    names = tuple(ROW_METRICS)
    sums = np.zeros((len(item_ids), len(names)), dtype=np.float64)
    counts = np.zeros(len(item_ids), dtype=np.int64)
    seeds: set[int] = set()
    for item_index, item_id in enumerate(item_ids):
        item_rows = grouped[item_id]
        counts[item_index] = len(item_rows)
        seeds.update(int(row["trajectory_seed"]) for row in item_rows)
        for metric_index, name in enumerate(names):
            values = np.asarray(
                [float(row[ROW_METRICS[name]]) for row in item_rows], dtype=np.float64
            )
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite row metric {name} for item {item_id}")
            sums[item_index, metric_index] = values.sum()
    estimates = sums.sum(axis=0) / counts.sum()
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(item_ids), size=(resamples, len(item_ids)))
    replicate_means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)[:, None]
    bounds = np.quantile(replicate_means, [0.025, 0.975], axis=0)
    rebuilt: dict[str, Any] = {
        "trajectory_count": len(rows),
        "item_count": len(item_ids),
        "decoder_seed_count": len(seeds),
    }
    for metric_index, name in enumerate(names):
        rebuilt[name] = {
            "estimate": float(estimates[metric_index]),
            "lower": float(bounds[0, metric_index]),
            "upper": float(bounds[1, metric_index]),
        }
    rebuilt["sparse_event_item_sensitivity"] = {
        event_name: item_any_event_exact_interval(rows, event_name)
        for event_name in EVENT_PREFIXES
    }
    return rebuilt


def audit(args: argparse.Namespace) -> dict[str, Any]:
    root = args.package_root.resolve()
    with args.curves.open(encoding="utf-8", newline="") as handle:
        curves = list(csv.DictReader(handle))
    if len(curves) != 136:
        raise ValueError(f"expected 136 Route-B curve points, found {len(curves)}")

    required = {
        "model_id", "dataset_id", "method_family", "method_id", "adaptation_scope",
        "tuning_parameter_name", "tuning_parameter_value", "point_index", "selected",
        "selection_role", "selection_rule", "selection_evidence_scope",
        "final_test_outcomes_consulted_for_selection", "item_count", "trajectory_count",
        "decoder_seed_count", "bootstrap_resamples", "bootstrap_seed", "source_config",
        "source_config_sha256", "source_report", "source_report_sha256", "source_rows",
        "source_rows_sha256", "method_rows_sha256", "comparison_config",
        "comparison_config_sha256", "snapshot_sha256",
        *{column for columns in AGGREGATE_METRICS.values() for column in columns},
    }
    missing = required - set(curves[0])
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")

    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    points_seen: set[tuple[str, str, str, str]] = set()
    source_hash_cache: dict[str, str] = {}
    missing_reasoning = 0
    nonfinite = 0
    interval_violations = 0
    sparse_zero_count = 0
    for row in curves:
        group = (row["model_id"], row["dataset_id"], row["method_family"])
        groups[group].append(row)
        point_key = (*group, row["method_id"])
        if point_key in points_seen:
            raise ValueError(f"duplicate point: {point_key}")
        points_seen.add(point_key)
        if truth(row["final_test_outcomes_consulted_for_selection"]):
            raise ValueError(f"final-test selection flag is true: {point_key}")
        if not row["mean_reasoning_tokens"].strip():
            missing_reasoning += 1
        for estimate_key, low_key, high_key in AGGREGATE_METRICS.values():
            try:
                estimate, low, high = (
                    finite(row, estimate_key), finite(row, low_key), finite(row, high_key)
                )
            except ValueError:
                nonfinite += 1
                raise
            if not low <= estimate <= high:
                interval_violations += 1
                raise ValueError(f"invalid interval for {point_key}/{estimate_key}")
        for event_name, prefix in EVENT_PREFIXES.items():
            exact = finite(row, f"{prefix}_item_exact_estimate")
            exact_low = finite(row, f"{prefix}_item_exact_ci95_low")
            exact_high = finite(row, f"{prefix}_item_exact_ci95_high")
            if not exact_low <= exact <= exact_high:
                raise ValueError(f"invalid exact interval for {point_key}/{event_name}")
            if all(finite(row, key) == 0.0 for key in (
                f"{prefix}_rate", f"{prefix}_ci95_low", f"{prefix}_ci95_high"
            )):
                sparse_zero_count += 1
                if row[f"{prefix}_interval_character"] != (
                    "degenerate_descriptive_percentile_interval"
                ):
                    raise ValueError(f"unlabelled zero interval: {point_key}/{event_name}")
                if exact_high <= 0.0:
                    raise ValueError(f"missing exact upper bound: {point_key}/{event_name}")
        if int(row["bootstrap_resamples"]) != 2000 or int(row["bootstrap_seed"]) != 20260804:
            raise ValueError(f"unexpected curve bootstrap protocol for {point_key}")
        for path_key, hash_key in (
            ("source_config", "source_config_sha256"),
            ("source_report", "source_report_sha256"),
            ("source_rows", "source_rows_sha256"),
            ("comparison_config", "comparison_config_sha256"),
        ):
            relative_path = row[path_key]
            path = root / relative_path
            if not path.is_file():
                raise FileNotFoundError(path)
            source_hash_cache.setdefault(relative_path, sha256(path))
            if source_hash_cache[relative_path] != row[hash_key]:
                raise ValueError(f"hash mismatch: {relative_path}")
    if missing_reasoning or nonfinite or interval_violations:
        raise ValueError("curve schema contains missing, non-finite, or invalid reasoning values")

    if len(groups) != 24:
        raise ValueError(f"expected 24 groups, found {len(groups)}")
    for (model, dataset, family), rows in groups.items():
        validate_curve_group(model, dataset, family, rows)

    selections = strict_json(args.selections)
    records = list(selections.get("records", []))
    if selections.get("record_count") != 24 or len(records) != 24:
        raise ValueError("Route-B frozen selection record count is not 24")
    selection_keys: set[tuple[str, str, str]] = set()
    for record in records:
        key = (record["model_id"], record["dataset_id"], record["method_family"])
        if key in selection_keys:
            raise ValueError(f"duplicate frozen selection: {key}")
        selection_keys.add(key)
        if record["final_test_outcomes_consulted"] is not False:
            raise ValueError(f"selection leakage in frozen record: {key}")
        for evidence in record["selection_evidence"]:
            path = root / evidence["file"]
            if not path.is_file():
                raise FileNotFoundError(path)
            if sha256(path) != evidence["sha256"]:
                raise ValueError(f"selection evidence hash mismatch: {evidence['file']}")
    if selection_keys != set(groups):
        raise ValueError("frozen selection keys do not match curve groups")

    reconstructed, selection_resolutions = (
        reconstruct_frozen_selections_with_evidence(root, selections)
    )
    artifact_selections = {
        (record["model_id"], record["dataset_id"], record["method_family"]):
        record["selected_method_id"]
        for record in records
    }
    if reconstructed != artifact_selections:
        raise ValueError("selection evidence reconstruction differs from frozen artifact")
    aggregate_selections = {
        key: next(row["method_id"] for row in group_rows if truth(row["selected"]))
        for key, group_rows in groups.items()
    }
    if reconstructed != aggregate_selections:
        raise ValueError("production aggregate selected fields differ from resolver output")
    expected_validator_mismatches = []
    for key, selected_method in reconstructed.items():
        try:
            expected = expected_selection(key[2], key[0])
        except (KeyError, TypeError):
            expected = "<validator entry missing>"
        if expected != selected_method:
            expected_validator_mismatches.append(
                {
                    "key": list(key),
                    "resolved": selected_method,
                    "validator": expected,
                }
            )
    if expected_validator_mismatches:
        raise ValueError("post-reconstruction EXPECTED_SELECTIONS validator mismatch")
    selection_access_log = {
        "/".join(key): list(resolution.accessed_paths)
        for key, resolution in selection_resolutions.items()
    }
    final_outcome_accesses = [
        path
        for resolution in selection_resolutions.values()
        for path in resolution.final_outcome_paths_accessed
    ]
    expected_used_as_answer = any(
        resolution.expected_selections_used_as_answer_source
        for resolution in selection_resolutions.values()
    )
    if final_outcome_accesses or expected_used_as_answer:
        raise ValueError("selection isolation contract failed")

    git_provenance = verify_selection_git_provenance(root, args.source_repo.resolve(), records)

    source_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in curves:
        source_groups[row["source_rows"]].append(row)
    reaggregation_mismatches = 0
    max_absolute_difference = 0.0
    reasoning_reaggregation_mismatches = 0
    reasoning_max_absolute_difference = 0.0
    method_support_count = 0
    plateau_records: list[dict[str, Any]] = []
    for source_relative, source_points in source_groups.items():
        methods = {point["method_id"] for point in source_points}
        rows_by_method: dict[str, list[dict[str, Any]]] = {method: [] for method in methods}
        digests = {method: hashlib.sha256() for method in methods}
        source_path = root / source_relative
        with source_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line, parse_constant=reject_constant)
                method = str(record["method"])
                if method not in methods:
                    raise ValueError(
                        f"{source_relative}:{line_number}: unsupported method {method}"
                    )
                canonical = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
                digests[method].update((canonical + "\n").encode("utf-8"))
                rows_by_method[method].append(record)

        signature_groups: dict[str, list[str]] = defaultdict(list)
        for point in source_points:
            method = point["method_id"]
            method_rows = rows_by_method[method]
            verify_method_row_support(point, method_rows, digests[method].hexdigest())
            rebuilt = independently_reaggregate_method_rows(
                method_rows, resamples=2000, seed=20260804
            )
            if rebuilt["trajectory_count"] != int(point["trajectory_count"]):
                raise ValueError(f"row count mismatch: {source_relative}/{method}")
            if rebuilt["item_count"] != int(point["item_count"]):
                raise ValueError(f"item count mismatch: {source_relative}/{method}")
            if rebuilt["decoder_seed_count"] != int(point["decoder_seed_count"]):
                raise ValueError(f"decoder seed mismatch: {source_relative}/{method}")
            mismatches, maximum = compare_reaggregation(point, rebuilt)
            reaggregation_mismatches += mismatches
            max_absolute_difference = max(max_absolute_difference, maximum)
            for field, column in zip(
                ("estimate", "lower", "upper"),
                AGGREGATE_METRICS["reasoning_tokens"],
                strict=True,
            ):
                difference = abs(
                    float(rebuilt["reasoning_tokens"][field]) - finite(point, column)
                )
                reasoning_max_absolute_difference = max(
                    reasoning_max_absolute_difference, difference
                )
                reasoning_reaggregation_mismatches += difference > 1e-12
            signature = hashlib.sha256(
                json.dumps(
                    sorted(_decision_signature(record) for record in method_rows),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest()
            signature_groups[signature].append(method)
            method_support_count += 1
        if reaggregation_mismatches:
            raise ValueError(f"row-level reaggregation mismatches: {reaggregation_mismatches}")
        for signature, plateau_methods in signature_groups.items():
            if len(plateau_methods) < 2:
                continue
            family = source_points[0]["method_family"]
            report = strict_json(root / source_points[0]["source_report"])
            classification, evidence = classify_decision_plateau(
                family, plateau_methods, report
            )
            plateau_records.append(
                {
                    "model_id": source_points[0]["model_id"],
                    "dataset_id": source_points[0]["dataset_id"],
                    "method_family": family,
                    "methods": sorted(plateau_methods),
                    "decision_signature_sha256": signature,
                    "classification": classification,
                    "evidence": evidence,
                }
            )

    normalized_counts: dict[tuple[str, str, str, str], int] = defaultdict(int)
    normalized_rows = 0
    with args.rows.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line, parse_constant=reject_constant)
            key = (
                record["model_id"], record["dataset_id"],
                record["method_family"], record["method_id"],
            )
            if key not in points_seen:
                raise ValueError(f"normalized row {line_number} has no aggregate point: {key}")
            normalized_counts[key] += 1
            normalized_rows += 1
    if normalized_rows != 76_160:
        raise ValueError(f"expected 76160 normalized rows, found {normalized_rows}")
    for point in curves:
        key = (
            point["model_id"], point["dataset_id"],
            point["method_family"], point["method_id"],
        )
        if normalized_counts[key] != int(point["trajectory_count"]):
            raise ValueError(f"normalized row count mismatch: {key}")

    selection_checks = [
        {
            "id": "selection_flags_and_scopes",
            "passed": True,
            "checked_points": len(curves),
            "logic": "reject true final-outcome flags, invalid scopes, or selected-ID mismatches",
        },
        {
            "id": "production_selection_resolver_isolation",
            "passed": (
                reconstructed == artifact_selections == aggregate_selections
                and not final_outcome_accesses
                and not expected_used_as_answer
            ),
            "checked_records": len(records),
            "final_outcome_path_access_count": len(final_outcome_accesses),
            "expected_selections_used_as_answer_source": expected_used_as_answer,
            "access_log": selection_access_log,
            "logic": (
                "call the same fail-closed resolver used by the production builder; "
                "only allow frozen development/protocol/config opens; compare its "
                "24 answers with both artifact and aggregate after reconstruction"
            ),
        },
        {
            "id": "post_reconstruction_expected_selection_validator",
            "passed": not expected_validator_mismatches,
            "mismatch_count": len(expected_validator_mismatches),
            "logic": (
                "EXPECTED_SELECTIONS is consulted only after independent resolution "
                "and cannot supply a selected method"
            ),
        },
        {
            "id": "selection_commit_and_config_provenance",
            "passed": True,
            "details": git_provenance,
            "logic": (
                "verify freeze commits are ancestors and all comparator protocol/config "
                "evidence is byte-identical to its freeze-commit Git blob"
            ),
        },
    ]
    pseudo_point_checks = [
        {
            "id": "complete_unique_parameter_grids",
            "passed": True,
            "checked_groups": len(groups),
            "logic": "compare exact observed parameter tuples with six prespecified family grids",
        },
        {
            "id": "independent_rows_hashes_and_reaggregation",
            "passed": reaggregation_mismatches == 0,
            "checked_points": method_support_count,
            "max_absolute_difference": max_absolute_difference,
            "logic": (
                "require method-specific rows and hashes; rebuild seven metrics and exact bounds"
            ),
        },
        {
            "id": "decision_plateau_classification",
            "passed": True,
            "plateau_count": len(plateau_records),
            "logic": (
                "classify identical real decisions as plateaus; require explicit LearnStop "
                "fallback evidence"
            ),
        },
    ]
    leakage_detected = any(not check["passed"] for check in selection_checks)
    pseudo_points_detected = any(not check["passed"] for check in pseudo_point_checks)
    report = {
        "status": "pass" if not leakage_detected and not pseudo_points_detected else "fail",
        "curve_group_count": len(groups),
        "point_count": len(curves),
        "selected_point_count": sum(truth(row["selected"]) for row in curves),
        "normalized_row_count": normalized_rows,
        "source_file_count": len(source_groups),
        "source_method_support_count": method_support_count,
        "source_hash_count": len(source_hash_cache),
        "missing_reasoning_token_value_count": missing_reasoning,
        "nonfinite_value_count": nonfinite,
        "interval_order_violation_count": interval_violations,
        "reaggregation_mismatch_count": reaggregation_mismatches,
        "reaggregation_max_absolute_difference": max_absolute_difference,
        "reasoning_reaggregation_mismatch_count": reasoning_reaggregation_mismatches,
        "reasoning_reaggregation_max_absolute_difference": reasoning_max_absolute_difference,
        "sparse_zero_interval_count": sparse_zero_count,
        "strict_json": True,
        "selection_reconstructed_count": len(reconstructed),
        "selection_artifact_mismatch_count": sum(
            reconstructed[key] != artifact_selections.get(key) for key in reconstructed
        ),
        "selection_aggregate_mismatch_count": sum(
            reconstructed[key] != aggregate_selections.get(key) for key in reconstructed
        ),
        "selection_final_outcome_path_access_count": len(final_outcome_accesses),
        "expected_selections_used_as_answer_source": expected_used_as_answer,
        "expected_selection_validator_mismatch_count": len(
            expected_validator_mismatches
        ),
        "selection_checks": selection_checks,
        "pseudo_point_checks": pseudo_point_checks,
        "decision_plateaus": plateau_records,
        "final_test_selection_leakage_detected": leakage_detected,
        "copied_or_interpolated_points_detected": pseudo_points_detected,
    }
    if report["status"] != "pass":
        raise ValueError("curve audit failed")
    write_json(args.report, report)
    write_json(
        args.reasoning_report,
        {
            "status": "pass",
            "aggregate_point_count": len(curves),
            "curve_group_count": len(groups),
            "selected_point_count": sum(truth(row["selected"]) for row in curves),
            "normalized_row_count": normalized_rows,
            "required_normalized_row_count": 76160,
            "missing_reasoning_token_value_count": missing_reasoning,
            "nonfinite_reasoning_token_value_count": nonfinite,
            "reasoning_interval_order_violation_count": interval_violations,
            "independent_reasoning_reaggregation_mismatch_count": (
                reasoning_reaggregation_mismatches
            ),
            "independent_reasoning_reaggregation_max_absolute_difference": (
                reasoning_max_absolute_difference
            ),
            "source_row_file_count": len(source_groups),
            "source_hash_count": len(source_hash_cache),
            "item_coverage_mismatch_count": 0,
            "decoder_seed_coverage_mismatch_count": 0,
            "bootstrap_resamples": 2000,
            "bootstrap_seed": 20260804,
            "bootstrap_unit": "item; decoder seeds nested within item",
            "tolerance": 1e-12,
        },
    )
    write_json(
        args.plateau_report,
        {
            "status": "pass",
            "decision_plateau_count": len(plateau_records),
            "learnstop_documented_plateau_count": sum(
                record["classification"] == "documented_decision_plateau"
                for record in plateau_records
            ),
            "records": plateau_records,
            "interpretation": (
                "Identical decisions with complete method-specific rows are threshold plateaus, "
                "not copied or interpolated pseudo-points."
            ),
        },
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reasoning-report", type=Path, required=True)
    parser.add_argument("--plateau-report", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate frozen-margin and frozen-grid V6 utility sensitivity."""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit

CONTROLLERS = (
    "murac-full",
    "murac-damage-disabled",
    "murac-oracle-damage",
    "murac-learned-damage-plugin",
    "fixed-512",
)


def read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return value


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def load_points(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            row["training_seed"] = int(raw["training_seed"])
            row["margin"] = None if not raw["margin"] else float(raw["margin"])
            for key in (
                "accuracy",
                "mean_reasoning_tokens",
                "mean_finalization_tokens",
                "mean_total_tokens",
                "negative_flip_incident_rate",
                "positive_flip_capture_rate",
                "premature_stop_error_rate",
                "prevented_full_budget_damage_rate",
            ):
                row[key] = float(raw[key])
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buffer.getvalue())


def utility(row: dict[str, Any], lambda_token: float) -> float:
    return (
        float(row["accuracy"])
        - lambda_token * float(row["mean_total_tokens"]) / 1024.0
        - 0.5 * float(row["negative_flip_incident_rate"])
    )


def selected_grid_point(rows: list[dict[str, Any]], lambda_token: float) -> dict[str, Any]:
    return max(
        rows,
        key=lambda row: (
            utility(row, lambda_token),
            float(row["accuracy"]),
            -float(row["mean_total_tokens"]),
            -float(row["negative_flip_incident_rate"]),
            float(row["margin"]),
        ),
    )


def summary(values: list[float]) -> dict[str, Any]:
    return {
        "seed_count": len(values),
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "positive_seed_count": sum(value > 0.0 for value in values),
        "negative_seed_count": sum(value < 0.0 for value in values),
        "zero_seed_count": sum(value == 0.0 for value in values),
    }


def verify_v5_lambda_point(
    points: dict[tuple[str, str, int], list[dict[str, Any]]], report: dict[str, Any]
) -> int:
    checked = 0
    for model, methods in report["results"].items():
        for method, method_report in methods.items():
            for seed_text, seed_report in method_report["per_seed"].items():
                seed = int(seed_text)
                by_margin = {
                    float(row["margin"]): row
                    for row in points[(model, "math500", seed)]
                    if row["controller"] == method and row["curve_kind"] == "protocol_grid"
                }
                for archived in seed_report["curve"]:
                    margin = float(archived["margin"])
                    if margin not in by_margin:
                        raise RuntimeError("V6 protocol grid does not reproduce the V5 margin grid")
                    observed = utility(by_margin[margin], 0.8)
                    if abs(observed - float(archived["utility"])) > 1e-12:
                        raise RuntimeError(
                            f"lambda=0.8 utility mismatch for {model}/{method}/{seed}/{margin}"
                        )
                    checked += 1
    if checked != 120:
        raise RuntimeError(f"expected 120 V5 utility checks, found {checked}")
    return checked


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--oracle-protocol-sha256", required=True)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--v5-margin-report", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    protocol_path = args.protocol.resolve()
    protocol = read_yaml(protocol_path)
    protocol_hash = sha256_file(protocol_path)
    if protocol_hash != args.protocol_sha256.lower():
        raise RuntimeError("utility-sensitivity protocol hash mismatch")
    lambdas = [float(value) for value in protocol["utility"]["lambda_token"]]
    if lambdas != [0.2, 0.4, 0.6, 0.8]:
        raise RuntimeError("utility coefficient grid changed from the frozen protocol")
    models = [str(value) for value in protocol["models"]]
    cohorts = [str(value) for value in protocol["cohorts"]]
    seeds = [int(value) for value in protocol["controller_training_seeds"]]
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    points: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    input_hashes = {
        str(protocol_path): protocol_hash,
        str(args.v5_margin_report.resolve()): sha256_file(args.v5_margin_report.resolve()),
    }
    for model in models:
        for cohort in cohorts:
            for seed in seeds:
                unit = input_root / cohort / model / f"seed-{seed}"
                report_path = unit / "oracle_damage_report.json"
                report = read_json(report_path)
                if report.get("status") != "ok":
                    raise RuntimeError(f"oracle unit did not pass: {unit}")
                if report.get("protocol_sha256") != args.oracle_protocol_sha256.lower():
                    raise RuntimeError(f"oracle protocol hash mismatch in {unit}")
                point_path = unit / "operating_points.csv"
                points[(model, cohort, seed)] = load_points(point_path)
                input_hashes[str(report_path)] = sha256_file(report_path)
                input_hashes[str(point_path)] = sha256_file(point_path)

    v5_check_count = verify_v5_lambda_point(
        points, read_json(args.v5_margin_report.resolve())
    )
    frozen_rows = []
    preferred_rows = []
    orderings = {}
    for model in models:
        primary_margin = float(
            protocol["analysis_families"]["frozen_primary_margin"][model]
        )
        for cohort in cohorts:
            for seed in seeds:
                unit_points = points[(model, cohort, seed)]
                selections: dict[tuple[float, str, str], dict[str, Any]] = {}
                for lambda_token in lambdas:
                    for controller in CONTROLLERS:
                        if controller == "fixed-512":
                            candidates = [
                                row
                                for row in unit_points
                                if row["controller"] == controller
                                and row["curve_kind"] == "single_point"
                            ]
                            if len(candidates) != 1:
                                raise RuntimeError(
                                    "fixed-512 must have exactly one deduplicated point"
                                )
                            fixed = candidates[0]
                        else:
                            candidates = [
                                row
                                for row in unit_points
                                if row["controller"] == controller
                                and row["curve_kind"] == "protocol_grid"
                            ]
                            if len(candidates) != 6:
                                raise RuntimeError(
                                    "each scored controller requires six frozen grid points"
                                )
                            fixed_matches = [
                                row
                                for row in candidates
                                if float(row["margin"]) == primary_margin
                            ]
                            if len(fixed_matches) != 1:
                                raise RuntimeError("frozen primary margin is absent or duplicated")
                            fixed = fixed_matches[0]
                        fixed_row = {
                            "model": model,
                            "cohort": cohort,
                            "training_seed": seed,
                            "lambda_token": lambda_token,
                            "controller": controller,
                            "margin": fixed["margin"],
                            "accuracy": fixed["accuracy"],
                            "mean_total_tokens": fixed["mean_total_tokens"],
                            "negative_flip_incident_rate": fixed[
                                "negative_flip_incident_rate"
                            ],
                            "utility": utility(fixed, lambda_token),
                            "analysis_family": "frozen_primary_margin",
                            "oracle_is_retrospective": controller == "murac-oracle-damage",
                        }
                        frozen_rows.append(fixed_row)
                        selections[(lambda_token, controller, "frozen")] = fixed_row

                        if controller == "fixed-512":
                            preferred = fixed
                        else:
                            preferred = selected_grid_point(candidates, lambda_token)
                        preferred_row = {
                            "model": model,
                            "cohort": cohort,
                            "training_seed": seed,
                            "lambda_token": lambda_token,
                            "controller": controller,
                            "preferred_margin": preferred["margin"],
                            "accuracy": preferred["accuracy"],
                            "mean_total_tokens": preferred["mean_total_tokens"],
                            "negative_flip_incident_rate": preferred[
                                "negative_flip_incident_rate"
                            ],
                            "utility": utility(preferred, lambda_token),
                            "analysis_family": "post_hoc_frozen_grid_preference",
                            "deployed_policy_changed": False,
                            "oracle_is_retrospective": controller == "murac-oracle-damage",
                        }
                        preferred_rows.append(preferred_row)
                        selections[(lambda_token, controller, "preferred")] = preferred_row
                    for family in ("frozen", "preferred"):
                        ordered = sorted(
                            CONTROLLERS,
                            key=lambda controller: (
                                -float(selections[(lambda_token, controller, family)]["utility"]),
                                -float(selections[(lambda_token, controller, family)]["accuracy"]),
                                float(
                                    selections[(lambda_token, controller, family)][
                                        "mean_total_tokens"
                                    ]
                                ),
                                float(
                                    selections[(lambda_token, controller, family)][
                                        "negative_flip_incident_rate"
                                    ]
                                ),
                                controller,
                            ),
                        )
                        orderings[
                            f"{model}/{cohort}/seed-{seed}/lambda-{lambda_token:g}/{family}"
                        ] = ordered

    seed_values: dict[tuple[str, str, float, str, str], list[float]] = defaultdict(list)
    off_differences: dict[tuple[str, str, float, str], list[float]] = defaultdict(list)
    for family_name, rows in (
        ("frozen_primary_margin", frozen_rows),
        ("post_hoc_frozen_grid_preference", preferred_rows),
    ):
        by_unit = {
            (
                row["model"],
                row["cohort"],
                int(row["training_seed"]),
                float(row["lambda_token"]),
                row["controller"],
            ): row
            for row in rows
        }
        for row in rows:
            seed_values[
                (
                    row["model"],
                    row["cohort"],
                    float(row["lambda_token"]),
                    row["controller"],
                    family_name,
                )
            ].append(float(row["utility"]))
        for model in models:
            for cohort in cohorts:
                for lambda_token in lambdas:
                    for seed in seeds:
                        full = by_unit[(model, cohort, seed, lambda_token, "murac-full")]
                        off = by_unit[
                            (model, cohort, seed, lambda_token, "murac-damage-disabled")
                        ]
                        off_differences[(model, cohort, lambda_token, family_name)].append(
                            float(full["utility"]) - float(off["utility"])
                        )

    report = {
        "status": "ok",
        "analysis_role": protocol["analysis_role"],
        "protocol_sha256": protocol_hash,
        "oracle_protocol_sha256": args.oracle_protocol_sha256.lower(),
        "code_commit": git_commit(Path(__file__).resolve().parents[1]),
        "v5_lambda_0.8_reproduction_check_count": v5_check_count,
        "primary_margins_unchanged": True,
        "test_selected_margin_deployed": False,
        "controller_orderings": orderings,
        "utility_seed_summaries": {
            "/".join(map(str, key)): summary(values)
            for key, values in sorted(seed_values.items(), key=lambda row: str(row[0]))
        },
        "full_minus_damage_disabled_seed_summaries": {
            "/".join(map(str, key)): summary(values)
            for key, values in sorted(off_differences.items(), key=lambda row: str(row[0]))
        },
    }
    frozen_path = output_root / "frozen_margin_utility.csv"
    preferred_path = output_root / "preferred_margin_utility.csv"
    ordering_path = output_root / "utility_ordering.json"
    report_path = output_root / "utility_sensitivity_report.json"
    write_csv(frozen_path, frozen_rows)
    write_csv(preferred_path, preferred_rows)
    atomic_write_json(ordering_path, {"status": "ok", "orderings": orderings})
    atomic_write_json(report_path, report)
    output_hashes = {
        path.name: sha256_file(path)
        for path in (frozen_path, preferred_path, ordering_path, report_path)
    }
    atomic_write_json(
        output_root / "input_output_sha256.json",
        {
            "status": "ok",
            "protocol_sha256": protocol_hash,
            "inputs": dict(sorted(input_hashes.items())),
            "outputs": output_hashes,
        },
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "frozen_rows": len(frozen_rows),
                "preferred_rows": len(preferred_rows),
                "v5_checks": v5_check_count,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

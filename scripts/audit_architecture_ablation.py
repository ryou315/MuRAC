"""Fail-closed audit for the frozen last-layer-only development diagnostic."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml

from murac.reproducibility import atomic_write_json

ROOT = Path("artifacts/architecture-ablation-v1")
VARIANT = "last-layer-only"


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected an object in {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a mapping in {path}")
    return value


def audit(args: argparse.Namespace) -> dict[str, Any]:
    variant_root = ROOT / VARIANT
    report = _json(ROOT / "ablation_matrix_report.json")
    training = _json(variant_root / "training" / "training_report.json")
    evaluation = _json(variant_root / "evaluation" / "replay_report.json")
    resolved = _json(variant_root / "resolved_training_config.json")
    expected_commit = args.expected_commit
    for name, value in (
        ("matrix", report),
        ("training", training),
        ("evaluation", evaluation),
    ):
        if value.get("status") != "ok" or value.get("code_commit") != expected_commit:
            raise ValueError(f"{name} status or commit mismatch")
    if set(report.get("variants", {})) != {VARIANT}:
        raise ValueError("architecture matrix must contain exactly last-layer-only")
    if evaluation.get("evaluation_split") != "validation":
        raise ValueError("architecture diagnostic must use only the development validation role")
    controller = training.get("controller_config", {})
    if controller.get("layer_pooling") != "last":
        raise ValueError("training report did not record last-layer pooling")

    base = _yaml(
        Path("configs/experiment/corrective_v3/m3_controller_minimal_qwen_causal_v3.yaml")
    )
    observed = copy.deepcopy(resolved)
    observed.pop("run_id")
    observed.pop("output_dir")
    expected = copy.deepcopy(base)
    expected.pop("run_id")
    expected.pop("output_dir")
    observed_controller = observed["controller"]
    if observed_controller.pop("layer_pooling", None) != "last" or observed != expected:
        raise ValueError("last-layer cell changed fields beyond the declared pooling override")

    variant_rows = [
        row
        for row in _jsonl(variant_root / "evaluation" / "policy_rows.jsonl")
        if row["method"] == "murac-action-value"
    ]
    full_rows = [
        row
        for row in _jsonl(
            Path(
                "artifacts/corrective-v3/ablation-matrix-qwen3-8b/"
                "full/evaluation/policy_rows.jsonl"
            )
        )
        if row["method"] == "murac-action-value"
    ]
    for name, rows in ((VARIANT, variant_rows), ("full", full_rows)):
        identities = {(str(row["item_id"]), int(row["trajectory_seed"])) for row in rows}
        if len(rows) != 80 or len(identities) != 80:
            raise ValueError(f"{name} does not contain 80 unique development trajectories")
    variant_ids = {
        (str(row["item_id"]), int(row["trajectory_seed"])) for row in variant_rows
    }
    full_ids = {(str(row["item_id"]), int(row["trajectory_seed"])) for row in full_rows}
    if variant_ids != full_ids:
        raise ValueError("last-layer and full cells are not exactly paired")

    result = {
        "status": "pass",
        "expected_commit": expected_commit,
        "variant": VARIANT,
        "item_count": len({row["item_id"] for row in variant_rows}),
        "trajectory_count": len(variant_rows),
        "paired_identity_count": len(variant_ids),
        "evaluation_split": "validation",
        "layer_pooling": "last",
    }
    atomic_write_json(ROOT / "architecture_ablation_audit.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Fail-closed audit for the frozen external damage-attribution extension."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from murac.reproducibility import atomic_write_json

VARIANTS = {
    "damage-full",
    "damage-head-off",
    "damage-penalty-off",
    "damage-both-off",
}
MODEL_CONTRACTS = {
    "qwen3-8b": {
        "margins": {
            "damage-full": 0.10,
            "damage-head-off": 0.20,
            "damage-penalty-off": 0.00,
            "damage-both-off": 0.05,
        },
        "training_root": Path("artifacts/corrective-v3/ablation-matrix-qwen3-8b"),
        "training_variants": {"damage-full": "full"},
    },
    "deepseek-r1-distill-llama-8b": {
        "margins": {
            "damage-full": 0.50,
            "damage-head-off": 0.30,
            "damage-penalty-off": 0.50,
            "damage-both-off": 0.20,
        },
        "training_root": Path("artifacts/external-damage-v1/development-deepseek"),
    },
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected an object in {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def audit(args: argparse.Namespace) -> dict[str, Any]:
    root = Path("artifacts/external-damage-v1")
    model_results: dict[str, Any] = {}
    for model, contract in MODEL_CONTRACTS.items():
        expected_training = (
            args.expected_qwen_training_commit
            if model == "qwen3-8b"
            else args.expected_deepseek_training_commit
        )
        identities: set[tuple[str, int]] | None = None
        variant_results: dict[str, Any] = {}
        for variant in sorted(VARIANTS):
            training_variant = contract.get("training_variants", {}).get(
                variant, variant
            )
            training = _read_json(
                contract["training_root"]
                / training_variant
                / "training"
                / "training_report.json"
            )
            if training.get("code_commit") != expected_training:
                raise ValueError(f"{model}/{variant} training commit mismatch")
            output = root / model / variant
            report = _read_json(output / "replay_report.json")
            if report.get("status") != "ok" or report.get("evaluation_split") != "final_test":
                raise ValueError(f"{model}/{variant} replay did not pass final_test")
            if report.get("code_commit") != args.expected_evaluation_commit:
                raise ValueError(f"{model}/{variant} evaluation commit mismatch")
            if float(report["stop_margin"]) != float(contract["margins"][variant]):
                raise ValueError(f"{model}/{variant} stop margin mismatch")
            rows = _read_jsonl(output / "policy_rows.jsonl")
            if len(rows) != 1000 or {str(row["method"]) for row in rows} != {variant}:
                raise ValueError(f"{model}/{variant} row coverage mismatch")
            current = {
                (str(row["item_id"]), int(row["trajectory_seed"])) for row in rows
            }
            if len(current) != 1000:
                raise ValueError(f"{model}/{variant} row identities are not unique")
            if identities is None:
                identities = current
            elif current != identities:
                raise ValueError(f"{model}/{variant} paired identities differ")
            variant_results[variant] = {
                "rows": len(rows),
                "stop_margin": report["stop_margin"],
                "accuracy": report["methods"][variant]["accuracy"]["estimate"],
                "total_tokens": report["methods"][variant]["total_tokens"]["estimate"],
            }
        comparison = _read_json(root / model / "comparison.json")
        if comparison.get("status") != "ok":
            raise ValueError(f"{model} comparison failed")
        if comparison.get("code_commit") != args.expected_evaluation_commit:
            raise ValueError(f"{model} comparison commit mismatch")
        if set(comparison.get("baseline_methods", [])) != VARIANTS - {"damage-full"}:
            raise ValueError(f"{model} comparison family mismatch")
        model_results[model] = {
            "paired_identities": len(identities or set()),
            "variants": variant_results,
        }
    result = {
        "status": "pass",
        "expected_evaluation_commit": args.expected_evaluation_commit,
        "models": model_results,
    }
    atomic_write_json(root / "external_damage_audit.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-evaluation-commit", required=True)
    parser.add_argument("--expected-qwen-training-commit", required=True)
    parser.add_argument("--expected-deepseek-training-commit", required=True)
    print(json.dumps(audit(parser.parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

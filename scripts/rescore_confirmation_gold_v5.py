"""Recover frozen confirmation labels after a raw-solution gold-adapter error."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from murac.evaluation.confirmation_rescore import rescore_confirmation_trajectory
from murac.hashing import sha256_file
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not all(isinstance(row, dict) for row in rows):
        raise TypeError(f"JSONL rows must be objects: {path}")
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )


def rescore(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    revision = git_commit(repo_root)
    if revision.endswith("-dirty"):
        raise RuntimeError("confirmation rescoring requires a clean committed tree")
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    manifest_path = Path(args.execution_manifest).resolve()
    input_summary_path = input_root / "orchestrator/orchestration_summary.json"
    input_summary = read_json(input_summary_path)
    manifest = read_yaml(manifest_path)
    manifest_sha256 = sha256_file(manifest_path)
    if input_summary.get("status") != "ok":
        raise RuntimeError("original confirmation data did not complete")
    if input_summary.get("code_commit") != args.expected_input_code_commit:
        raise RuntimeError("original confirmation code commit mismatch")
    if input_summary.get("manifest_sha256") != manifest_sha256:
        raise RuntimeError("original confirmation manifest hash mismatch")
    if output_root.exists() and any(output_root.iterdir()):
        raise RuntimeError("rescored confirmation output root must be empty")
    output_root.mkdir(parents=True, exist_ok=True)

    invalidated_report = Path(args.invalidated_report).resolve()
    gate = {
        "status": "post_outcome_scoring_correction_gate",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "code_commit": revision,
        "input_data_code_commit": input_summary["code_commit"],
        "input_summary_sha256": sha256_file(input_summary_path),
        "execution_manifest_sha256": manifest_sha256,
        "cohort_lock_sha256": manifest["cohort_lock_sha256"],
        "invalidated_zero_score_report_sha256": sha256_file(invalidated_report),
        "correction_reason": (
            "math_test_confirmation stored the complete worked solution as gold instead of "
            "the final balanced boxed answer"
        ),
        "permitted_changes": [
            "gold_answer",
            "checkpoint scoring annotations",
            "derived short/long transition annotations",
        ],
        "forbidden_changes": [
            "cohort membership",
            "model output",
            "trajectory tokens or text",
            "checkpoint prefixes or finalization text",
            "controller weights or margins",
        ],
        "outcome_handling": (
            "correction defined after the all-zero scoring anomaly; no model generation, "
            "controller, threshold, or inclusion rule changed"
        ),
    }
    gate_path = output_root / "RESCORING_GATE.json"
    atomic_write_json(gate_path, gate)

    jobs: dict[str, Any] = {}
    total_rows = 0
    for model in manifest["models"]:
        source_job = input_summary["jobs"][model]
        source_trajectories = Path(source_job["trajectory_records"])
        source_features = Path(source_job["feature_manifest"])
        if sha256_file(source_trajectories) != source_job["trajectory_sha256"]:
            raise RuntimeError(f"original trajectory hash mismatch: {model}")
        if sha256_file(source_features) != source_job["feature_manifest_sha256"]:
            raise RuntimeError(f"original feature manifest hash mismatch: {model}")
        source_rows = read_jsonl(source_trajectories)
        if len(source_rows) != int(manifest["expected_trajectories_per_model"]):
            raise RuntimeError(f"unexpected original trajectory count: {model}")
        corrected_rows = []
        audits = []
        for row in source_rows:
            corrected, audit = rescore_confirmation_trajectory(row)
            corrected_rows.append(corrected)
            audits.append(audit)
        destination = output_root / model / "trajectories/merged/m1_records.jsonl"
        audit_path = output_root / model / "rescoring_audit.json"
        write_jsonl(destination, corrected_rows)
        audit_summary = {
            "status": "ok",
            "trajectory_count": len(audits),
            "old_correct_checkpoint_count": sum(
                int(row["old_correct_checkpoint_count"]) for row in audits
            ),
            "new_correct_checkpoint_count": sum(
                int(row["new_correct_checkpoint_count"]) for row in audits
            ),
            "all_generation_payloads_unchanged": True,
            "records": audits,
        }
        atomic_write_json(audit_path, audit_summary)
        jobs[model] = {
            "trajectory_records": str(destination),
            "trajectory_sha256": sha256_file(destination),
            "input_trajectory_records": str(source_trajectories),
            "input_trajectory_sha256": source_job["trajectory_sha256"],
            "feature_manifest": str(source_features),
            "feature_manifest_sha256": source_job["feature_manifest_sha256"],
            "rescoring_audit": str(audit_path),
            "rescoring_audit_sha256": sha256_file(audit_path),
            "trajectory_count": len(audits),
            "old_correct_checkpoint_count": audit_summary["old_correct_checkpoint_count"],
            "new_correct_checkpoint_count": audit_summary["new_correct_checkpoint_count"],
        }
        total_rows += len(audits)

    summary = {
        "status": "ok",
        "experiment_id": f"{manifest['experiment_id']}-gold-rescored",
        "code_commit": revision,
        "input_data_code_commit": input_summary["code_commit"],
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "cohort_lock_sha256": manifest["cohort_lock_sha256"],
        "rescoring_gate": gate,
        "rescoring_gate_sha256": sha256_file(gate_path),
        "trajectory_count": total_rows,
        "jobs": jobs,
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }
    atomic_write_json(output_root / "orchestrator/orchestration_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-manifest", required=True)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--expected-input-code-commit", required=True)
    parser.add_argument("--invalidated-report", required=True)
    return parser


def main() -> int:
    result = rescore(build_parser().parse_args())
    print(json.dumps({"status": result["status"], "jobs": list(result["jobs"])}, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

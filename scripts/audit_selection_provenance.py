"""Audit production selection isolation and execute RR3 fault injections."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn
from unittest import mock

import audit_all_policy_curves as curve_audit

import murac.evaluation.selection_resolver as resolver_module
from murac.evaluation.selection_resolver import (
    EvidenceOpenGuard,
    SelectionIsolationError,
    SelectionRequest,
    SelectionResolutionError,
    resolve_frozen_selection,
)

FINAL_AGGREGATE = (
    "04_SOURCE_DATA_AND_AUDIT/source_data/"
    "all_learned_policy_operating_curves_v5.csv"
)


def reject_constant(value: str) -> NoReturn:
    raise ValueError(f"non-standard JSON constant: {value}")


def strict_json(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(encoding="utf-8"), parse_constant=reject_constant
    )
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON mapping: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def request_from_record(record: dict[str, Any]) -> SelectionRequest:
    return SelectionRequest(
        model_id=str(record["model_id"]),
        dataset_id=str(record["dataset_id"]),
        method_family=str(record["method_family"]),
        evidence_files=tuple(
            str(item["file"]) for item in record["selection_evidence"]
        ),
    )


def resolve_records(
    root: Path, records: list[dict[str, Any]]
) -> tuple[
    dict[tuple[str, str, str], str],
    dict[tuple[str, str, str], Any],
]:
    answers: dict[tuple[str, str, str], str] = {}
    resolutions: dict[tuple[str, str, str], Any] = {}
    for record in records:
        request = request_from_record(record)
        key = (request.model_id, request.dataset_id, request.method_family)
        if key in answers:
            raise ValueError(f"duplicate selection key: {key}")
        resolution = resolve_frozen_selection(root, request)
        answers[key] = resolution.selected_method_id
        resolutions[key] = resolution
    return answers, resolutions


def _copy_request_evidence(
    source_root: Path, target_root: Path, request: SelectionRequest
) -> None:
    for relative in request.evidence_files:
        source = source_root / relative
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _raises(exception: type[BaseException], action: Callable[[], Any]) -> bool:
    try:
        action()
    except exception:
        return True
    return False


def run_fault_tests(
    root: Path,
    selections: dict[str, Any],
    baseline_answers: dict[tuple[str, str, str], str],
) -> list[dict[str, Any]]:
    records = list(selections["records"])
    exemplar = next(
        record
        for record in records
        if record["model_id"] == "qwen3-8b"
        and record["dataset_id"] == "math500"
        and record["method_family"] == "lynx_fixed_probe"
    )
    request = request_from_record(exemplar)
    expected = baseline_answers[
        (request.model_id, request.dataset_id, request.method_family)
    ]
    tests: list[dict[str, Any]] = []

    def record(test_id: str, description: str, action: Callable[[], bool]) -> None:
        error = None
        try:
            passed = bool(action())
        except Exception as caught:  # report unexpected fault-harness failures
            passed = False
            error = f"{type(caught).__name__}: {caught}"
        tests.append(
            {
                "id": test_id,
                "description": description,
                "passed": passed,
                "error": error,
            }
        )

    def production_tripwire() -> bool:
        original = resolver_module._resolve_inside_guard

        def injected(package_root: Path, guarded_request: SelectionRequest) -> Any:
            (package_root / FINAL_AGGREGATE).read_text(encoding="utf-8")
            return original(package_root, guarded_request)

        with mock.patch.object(
            resolver_module, "_resolve_inside_guard", side_effect=injected
        ):
            return _raises(
                SelectionIsolationError,
                lambda: resolve_frozen_selection(root, request),
            )

    record(
        "final_results_tripwire_real_production_path",
        "inject a final aggregate open inside the production resolver call",
        production_tripwire,
    )

    def direct_final_open() -> bool:
        guard = EvidenceOpenGuard(root, request.evidence_files, request.method_family)

        def action() -> None:
            with guard:
                (root / FINAL_AGGREGATE).read_text(encoding="utf-8")

        return _raises(SelectionIsolationError, action) and bool(guard.denied_paths)

    record(
        "any_final_path_read_fails",
        "the real open guard rejects a final aggregate path and records the denial",
        direct_final_open,
    )

    def tampered_final_aggregate_is_irrelevant() -> bool:
        with tempfile.TemporaryDirectory(prefix="murac-selection-final-tamper-") as tmp:
            temp_root = Path(tmp)
            _copy_request_evidence(root, temp_root, request)
            aggregate = temp_root / FINAL_AGGREGATE
            aggregate.parent.mkdir(parents=True, exist_ok=True)
            aggregate.write_text(
                (root / FINAL_AGGREGATE).read_text(encoding="utf-8")
                + "\nTAMPERED_BETTER_FINAL_POINT\n",
                encoding="utf-8",
            )
            resolution = resolve_frozen_selection(temp_root, request)
            return resolution.selected_method_id == expected

    record(
        "tamper_final_aggregate_selection_unchanged",
        "a better/tampered final aggregate cannot enter the resolver dependency set",
        tampered_final_aggregate_is_irrelevant,
    )

    def frozen_config_tamper_fails() -> bool:
        with tempfile.TemporaryDirectory(prefix="murac-selection-config-tamper-") as tmp:
            temp_root = Path(tmp)
            _copy_request_evidence(root, temp_root, request)
            source_relative = next(
                path
                for path in request.evidence_files
                if "m4_lynx_final_" in path and "m4_compare_" not in path
            )
            config = temp_root / source_relative
            original = config.read_text(encoding="utf-8")
            changed = original.replace("- 0.8", "- 0.81", 1)
            if changed == original:
                raise AssertionError("fault harness could not modify the source grid")
            config.write_text(changed, encoding="utf-8")
            return _raises(
                SelectionResolutionError,
                lambda: resolve_frozen_selection(temp_root, request),
            )

    record(
        "frozen_config_tamper_fails",
        "removing the protocol-selected value from the frozen source grid fails",
        frozen_config_tamper_fails,
    )

    def missing_evidence_category_fails() -> bool:
        incomplete = SelectionRequest(
            model_id=request.model_id,
            dataset_id=request.dataset_id,
            method_family=request.method_family,
            evidence_files=tuple(
                path
                for path in request.evidence_files
                if not path.endswith("FROZEN_OPERATING_POINTS.md")
            ),
        )
        return _raises(
            SelectionResolutionError,
            lambda: resolve_frozen_selection(root, incomplete),
        )

    record(
        "missing_required_evidence_fails",
        "omitting the frozen protocol evidence fails closed",
        missing_evidence_category_fails,
    )

    def expected_table_not_answer_source() -> bool:
        with mock.patch.object(curve_audit, "EXPECTED_SELECTIONS", {}):
            reconstructed = curve_audit.reconstruct_frozen_selections(root, selections)
        return reconstructed == baseline_answers

    record(
        "wrong_or_removed_expected_table_does_not_change_reconstruction",
        "removing EXPECTED_SELECTIONS leaves all production-resolver answers unchanged",
        expected_table_not_answer_source,
    )

    record(
        "all_36_tuples_match_frozen_artifact",
        "all model/dataset/family tuples reconstruct independently and match",
        lambda: len(baseline_answers) == 36
        and all(
            baseline_answers[
                (record["model_id"], record["dataset_id"], record["method_family"])
            ]
            == record["selected_method_id"]
            for record in records
        ),
    )

    def missing_referenced_path_fails() -> bool:
        with tempfile.TemporaryDirectory(prefix="murac-selection-missing-path-") as tmp:
            temp_root = Path(tmp)
            _copy_request_evidence(root, temp_root, request)
            missing = temp_root / request.evidence_files[-1]
            missing.unlink()
            return _raises(
                FileNotFoundError,
                lambda: resolve_frozen_selection(temp_root, request),
            )

    record(
        "missing_referenced_path_fails",
        "a declared but absent evidence file fails before selection",
        missing_referenced_path_fails,
    )

    def frozen_protocol_tamper_fails() -> bool:
        with tempfile.TemporaryDirectory(prefix="murac-selection-protocol-tamper-") as tmp:
            temp_root = Path(tmp)
            _copy_request_evidence(root, temp_root, request)
            protocol_relative = next(
                path
                for path in request.evidence_files
                if path.endswith("FROZEN_OPERATING_POINTS.md")
            )
            protocol = temp_root / protocol_relative
            original = protocol.read_text(encoding="utf-8")
            protocol.write_text(
                original.replace("confidence `0.80`", "confidence `0.90`", 1),
                encoding="utf-8",
            )
            return _raises(
                SelectionResolutionError,
                lambda: resolve_frozen_selection(temp_root, request),
            )

    record(
        "frozen_protocol_tamper_fails",
        "a protocol value inconsistent with the frozen comparison config fails",
        frozen_protocol_tamper_fails,
    )

    def frozen_answer_tamper_not_source() -> bool:
        changed = json.loads(json.dumps(selections))
        changed_record = next(
            record
            for record in changed["records"]
            if record["model_id"] == request.model_id
            and record["dataset_id"] == request.dataset_id
            and record["method_family"] == request.method_family
        )
        changed_record["selected_method_id"] = "lynx-c0.95"
        reconstructed = curve_audit.reconstruct_frozen_selections(root, changed)
        key = (request.model_id, request.dataset_id, request.method_family)
        return reconstructed[key] == expected and reconstructed[key] != changed_record[
            "selected_method_id"
        ]

    record(
        "current_frozen_answer_tamper_does_not_change_reconstruction",
        "the artifact selected_method_id is a post-resolution validator only",
        frozen_answer_tamper_not_source,
    )
    return tests


def audit(args: argparse.Namespace) -> dict[str, Any]:
    root = args.package_root.resolve()
    selections = strict_json(args.selections)
    records = list(selections.get("records", []))
    if selections.get("record_count") != 36 or len(records) != 36:
        raise ValueError("expected exactly 36 frozen selection records")
    answers, resolutions = resolve_records(root, records)
    artifact = {
        (record["model_id"], record["dataset_id"], record["method_family"]): record[
            "selected_method_id"
        ]
        for record in records
    }
    with args.curves.open(encoding="utf-8", newline="") as handle:
        curve_rows = list(csv.DictReader(handle))
    aggregate: dict[tuple[str, str, str], str] = {}
    for row in curve_rows:
        if str(row["selected"]).lower() != "true":
            continue
        key = (row["model_id"], row["dataset_id"], row["method_family"])
        if key in aggregate:
            raise ValueError(f"multiple selected aggregate points: {key}")
        aggregate[key] = row["method_id"]
    artifact_mismatches = [key for key in answers if answers[key] != artifact.get(key)]
    aggregate_mismatches = [key for key in answers if answers[key] != aggregate.get(key)]
    expected_mismatches = []
    for key, selected in answers.items():
        try:
            validator = curve_audit.expected_selection(key[2], key[0])
        except (KeyError, TypeError):
            validator = "<missing>"
        if selected != validator:
            expected_mismatches.append(key)
    final_accesses = [
        path
        for resolution in resolutions.values()
        for path in resolution.final_outcome_paths_accessed
    ]
    expected_as_answer = any(
        resolution.expected_selections_used_as_answer_source
        for resolution in resolutions.values()
    )
    git_provenance = curve_audit.verify_selection_git_provenance(
        root, args.source_repo.resolve(), records
    )
    fault_tests = run_fault_tests(root, selections, answers)
    failed_faults = [test for test in fault_tests if not test["passed"]]
    status = "pass"
    if (
        artifact_mismatches
        or aggregate_mismatches
        or expected_mismatches
        or final_accesses
        or expected_as_answer
        or failed_faults
    ):
        status = "fail"
    report = {
        "status": status,
        "selection_record_count": len(records),
        "reconstructed_selection_count": len(answers),
        "reconstructed_tuple_count": len(answers),
        "artifact_mismatch_count": len(artifact_mismatches),
        "aggregate_selected_field_mismatch_count": len(aggregate_mismatches),
        "expected_selection_validator_mismatch_count": len(expected_mismatches),
        "final_outcome_paths_accessed_count": len(final_accesses),
        "final_outcome_paths_accessed": final_accesses,
        "leakage_detected": bool(final_accesses),
        "expected_selections_used_as_answer_source": expected_as_answer,
        "git_provenance": git_provenance,
        "resolver_access_log": {
            "/".join(key): list(resolution.accessed_paths)
            for key, resolution in resolutions.items()
        },
        "reconstructed_records": [
            {
                "model_id": key[0],
                "dataset_id": key[1],
                "method_family": key[2],
                "selected_method_id": answers[key],
            }
            for key in sorted(answers)
        ],
        "fault_tests": {
            "test_count": len(fault_tests),
            "passed_count": len(fault_tests) - len(failed_faults),
            "failed_count": len(failed_faults),
            "results": fault_tests,
        },
        "hashes": {
            "selection_resolver_sha256": sha256(Path(resolver_module.__file__)),
            "audit_script_sha256": sha256(Path(__file__)),
            "selection_artifact_sha256": sha256(args.selections),
            "curve_aggregate_sha256": sha256(args.curves),
        },
    }
    write_json(args.report, report)
    if status != "pass":
        raise ValueError("selection provenance audit failed")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

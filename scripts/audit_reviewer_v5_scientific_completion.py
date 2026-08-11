"""Fail closed unless all reviewer-v5 scientific artifacts are final and linked."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

LONG_JOBS = {
    "math500-qwen3-8b": (1000, 500),
    "math500-deepseek-r1-distill-llama-8b": (1000, 500),
    "aime-2024-2025-qwen3-8b": (120, 60),
    "aime-2024-2025-deepseek-r1-distill-llama-8b": (120, 60),
}
LONG_BUDGETS = ("1024", "2048", "4096")
LONG_TRANSITIONS = ("1024_to_2048", "2048_to_4096")
ALL_LONG_TRANSITIONS = ("1024_to_2048", "1024_to_4096", "2048_to_4096")
GENERATED_TABLES = (
    "table_long_budget_accuracy_v5.tex",
    "table_long_budget_transition_v5.tex",
    "table_long_budget_pairwise_transition_v5.tex",
    "table_long_budget_prediction_v5.tex",
    "table_long_budget_control_v5.tex",
    "table_answer_consistency_v5.tex",
)
SOURCE_FILES = (
    "long_budget_manifest.yaml",
    "long_budget_start_gate.json",
    "long_budget_report.json",
    "long_budget_predictability.csv",
    "long_budget_exploitability.csv",
    "long_budget_summary.txt",
    "long_budget_orchestration_summary.json",
    "long_budget_replay_summary.json",
    "answer_consistency_manifest.yaml",
    "answer_consistency_start_gate.json",
    "answer_consistency_report.json",
    "answer_consistency_orchestration_summary.json",
    "reviewer_v5_result_summary.json",
)
STALE_RESULT_MARKERS = (
    "pending completion",
    "remain in progress",
    "remains in progress",
    "formal result pending",
    "formal run is pending",
    "controller replay and analysis remain pending",
    "forthcoming tex",
    "forthcoming methods",
)


def incomplete_required_gates(checklist: str) -> list[str]:
    """Return unchecked non-author gates from the submission checklist."""

    required_sections = {
        "Scientific completion",
        "Manuscript requirements",
        "Validation and packaging",
    }
    section = ""
    incomplete = []
    for line in checklist.splitlines():
        if match := re.match(r"^##\s+(.+?)\s*$", line):
            section = match.group(1)
            continue
        if section in required_sections and re.match(r"^- \[ \]\s+", line):
            incomplete.append(f"{section}: {line[6:].strip()}")
    return incomplete


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def valid_interval(value: Any, *, probability: bool = False) -> bool:
    if not isinstance(value, dict):
        return False
    numbers = [value.get(key) for key in ("estimate", "lower", "upper")]
    if not all(finite(number) for number in numbers):
        return False
    estimate, lower, upper = (float(number) for number in numbers)
    if lower > estimate or estimate > upper:
        return False
    return not probability or (0.0 <= lower <= estimate <= upper <= 1.0)


def audit_long_report(report: dict[str, Any]) -> list[str]:
    failures = []
    if report.get("status") != "ok":
        failures.append("long-budget report status is not ok")
    if set(report.get("existence", {})) != set(LONG_JOBS):
        failures.append("long-budget existence job set changed")
        return failures
    if set(report.get("predictability", {})) != set(LONG_JOBS):
        failures.append("long-budget predictability job set changed")
    if set(report.get("exploitability", {})) != set(LONG_JOBS):
        failures.append("long-budget exploitability job set changed")
    for job, (trajectory_count, item_count) in LONG_JOBS.items():
        existence = report["existence"][job]
        if int(existence.get("trajectory_count", -1)) != trajectory_count:
            failures.append(f"{job}: unexpected trajectory count")
        if int(existence.get("item_count", -1)) != item_count:
            failures.append(f"{job}: unexpected item count")
        fixed = existence.get("fixed_budget_accuracy", {})
        if set(fixed) != set(LONG_BUDGETS):
            failures.append(f"{job}: fixed-budget key set changed")
        else:
            if not all(
                valid_interval(fixed[budget], probability=True) for budget in LONG_BUDGETS
            ):
                failures.append(f"{job}: invalid fixed-budget accuracy interval")
            for budget in LONG_BUDGETS:
                exact = int(fixed[budget].get("exact_checkpoint_trajectory_count", -1))
                carried = int(
                    fixed[budget].get("carried_forward_natural_termination_count", -1)
                )
                if exact + carried != trajectory_count:
                    failures.append(f"{job}: {budget} horizon-resolution counts do not close")
        if "natural EOS" not in str(existence.get("horizon_resolution_rule", "")):
            failures.append(f"{job}: natural-termination horizon rule is missing")
        for name in ("any_harmful_later_transition", "any_repair_later_transition"):
            if not valid_interval(existence.get(name), probability=True):
                failures.append(f"{job}: invalid {name} interval")
        pairwise = existence.get("pairwise_transitions", {})
        if set(pairwise) != set(ALL_LONG_TRANSITIONS):
            failures.append(f"{job}: pairwise transition set changed")
        else:
            for transition in ALL_LONG_TRANSITIONS:
                for name in ("harmful_absolute", "repair_absolute"):
                    if not valid_interval(pairwise[transition].get(name), probability=True):
                        failures.append(f"{job}: invalid {transition} {name} interval")
        prediction = report.get("predictability", {}).get(job, {}).get(
            "five_seed_summary", {}
        )
        for transition in LONG_TRANSITIONS:
            metrics = prediction.get(transition, {})
            for metric in ("prevalence", "auroc", "auprc", "brier", "ece_10_bin"):
                summary = metrics.get(metric, {})
                if int(summary.get("requested_seed_count", -1)) != 5:
                    failures.append(f"{job}: {transition} {metric} lacks five seeds")
        control = report.get("exploitability", {}).get(job, {}).get(
            "five_seed_summary", {}
        )
        for metric in (
            "correct",
            "reasoning_tokens",
            "total_tokens",
            "negative_flip_incident",
            "premature_stop_error",
            "prevented_full_budget_damage",
            "common_evaluation_utility",
        ):
            summary = control.get(metric, {})
            if int(summary.get("requested_seed_count", -1)) != 5:
                failures.append(f"{job}: {metric} control contrast lacks five seeds")
    contract = report.get("interpretation_contract", {})
    if set(contract) != {"existence", "predictability", "exploitability", "non_equivalence"}:
        failures.append("long-budget interpretation contract is incomplete")
    return failures


def audit_long_orchestration(
    data_summary: dict[str, Any], replay_summary: dict[str, Any]
) -> list[str]:
    failures = []
    if data_summary.get("status") != "ok":
        failures.append("long-budget data orchestration status is not ok")
    jobs = data_summary.get("jobs", {})
    if set(jobs) != set(LONG_JOBS):
        failures.append("long-budget data orchestration job set changed")
    else:
        for job in LONG_JOBS:
            if jobs[job].get("prefix_audit", {}).get("status") != "ok":
                failures.append(f"{job}: common-prefix audit is not ok")
            for key in ("trajectory_sha256", "feature_manifest_sha256"):
                if not re.fullmatch(r"[0-9a-f]{64}", str(jobs[job].get(key, ""))):
                    failures.append(f"{job}: missing {key}")
    if replay_summary.get("status") != "ok":
        failures.append("long-budget replay orchestration status is not ok")
    if int(replay_summary.get("failure_count", -1)) != 0:
        failures.append("long-budget replay orchestration has failures")
    planned = int(replay_summary.get("planned_count", -1))
    skipped = int(replay_summary.get("skipped_count", -1))
    executed = int(replay_summary.get("executed_count", -1))
    if planned + skipped != 40 or executed != planned:
        failures.append("long-budget replay does not account for all 40 units")
    if any(int(row.get("returncode", -1)) != 0 for row in replay_summary.get("results", [])):
        failures.append("long-budget replay contains a nonzero worker return code")
    return failures


def audit_near_native(
    report: dict[str, Any], orchestration: dict[str, Any], report_sha256: str
) -> list[str]:
    failures = []
    if report.get("status") != "ok" or orchestration.get("status") != "ok":
        failures.append("near-native report or orchestration status is not ok")
    summary = report.get("summary", {})
    if int(summary.get("trajectory_count", -1)) != 1000:
        failures.append("near-native trajectory count is not 1000")
    if int(summary.get("item_count", -1)) != 500:
        failures.append("near-native item count is not 500")
    for name in ("accuracy", "reasoning_tokens", "total_tokens"):
        if not valid_interval(summary.get(name), probability=name == "accuracy"):
            failures.append(f"near-native {name} interval is invalid")
    for name in ("answer_probe_count", "cumulative_finalization_tokens"):
        if not valid_interval(report.get(name)):
            failures.append(f"near-native {name} interval is invalid")
    if valid_interval(summary.get("reasoning_tokens")) and valid_interval(
        report.get("cumulative_finalization_tokens")
    ):
        accounted = float(summary["reasoning_tokens"]["estimate"]) + float(
            report["cumulative_finalization_tokens"]["estimate"]
        )
        if not math.isclose(accounted, float(summary["total_tokens"]["estimate"]), abs_tol=1e-9):
            failures.append("near-native total-token mean does not include all probe output")
    threshold = report.get("threshold_reached_rate")
    if not finite(threshold) or not 0.0 <= float(threshold) <= 1.0:
        failures.append("near-native threshold-reached rate is invalid")
    if report.get("decision_signal_uses_gold_labels") is not False:
        failures.append("near-native decision signal is not explicitly gold-free")
    fidelity = report.get("implementation_fidelity", {})
    if fidelity.get("equivalence_claim") is not False:
        failures.append("near-native non-equivalence declaration is missing")
    skipped_value = orchestration.get("skipped_shards", [])
    skipped_count = len(skipped_value) if isinstance(skipped_value, list) else int(skipped_value)
    if int(orchestration.get("executed_shards", -1)) + skipped_count != 5:
        failures.append("near-native orchestration does not account for five shards")
    if orchestration.get("answer_consistency_report_sha256") != report_sha256:
        failures.append("near-native orchestration/report hash mismatch")
    return failures


def audit_source_hashes(source_root: Path) -> list[str]:
    failures = []
    sums_path = source_root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        return ["reviewer-v5 SHA256SUMS.txt is missing"]
    entries = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9A-Fa-f]{64})  (.+)", line)
        if match is None:
            failures.append(f"malformed SHA256SUMS line: {line}")
            continue
        entries[match.group(2)] = match.group(1).lower()
    for name in SOURCE_FILES:
        path = source_root / name
        if not path.is_file():
            failures.append(f"required reviewer-v5 source file is missing: {name}")
        elif entries.get(name) != sha256_file(path):
            failures.append(f"reviewer-v5 source hash mismatch or missing entry: {name}")
    for name, expected in entries.items():
        path = source_root / name
        if not path.is_file() or sha256_file(path) != expected:
            failures.append(f"SHA256SUMS entry does not verify: {name}")
    return sorted(set(failures))


def audit_manuscript(root: Path) -> list[str]:
    failures = []
    main = (root / "paper/main.tex").read_text(encoding="utf-8")
    supplement = (root / "paper/supplement.tex").read_text(encoding="utf-8")
    combined = main + "\n" + supplement
    for filename in GENERATED_TABLES:
        stem = filename.removesuffix(".tex")
        if f"\\input{{tables/{stem}}}" not in combined:
            failures.append(f"generated result table is not included: {filename}")
        if not (root / "paper/tables" / filename).is_file():
            failures.append(f"generated result table is missing: {filename}")
    lowered = main.lower()
    for concept in ("existence", "predictability", "exploitability"):
        if concept not in lowered:
            failures.append(f"main manuscript does not retain the {concept} boundary")
    for phrase in (
        "long-horizon",
        "rule-faithful",
        "answer-consistency",
        "not an equivalence reproduction",
    ):
        if phrase not in lowered:
            failures.append(f"main manuscript lacks required final wording: {phrase}")
    revision = (root / "REVISION_REPORT.md").read_text(encoding="utf-8").lower()
    for marker in STALE_RESULT_MARKERS:
        if marker in revision:
            failures.append(f"revision report retains stale result marker: {marker}")
    return failures


def audit(root: Path) -> dict[str, Any]:
    root = root.resolve()
    source_root = root / "paper/source_data/current/reviewer_v5"
    paths = {
        "long_manifest": source_root / "long_budget_manifest.yaml",
        "long_start_gate": source_root / "long_budget_start_gate.json",
        "long_report": source_root / "long_budget_report.json",
        "long_data": source_root / "long_budget_orchestration_summary.json",
        "long_replay": source_root / "long_budget_replay_summary.json",
        "near_manifest": source_root / "answer_consistency_manifest.yaml",
        "near_start_gate": source_root / "answer_consistency_start_gate.json",
        "near_report": source_root / "answer_consistency_report.json",
        "near_orchestration": source_root / "answer_consistency_orchestration_summary.json",
        "normalized": source_root / "reviewer_v5_result_summary.json",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    failures = [f"missing final scientific artifact: {name}" for name in missing]
    if not missing:
        long_report = read_json(paths["long_report"])
        long_data = read_json(paths["long_data"])
        long_replay = read_json(paths["long_replay"])
        near_report = read_json(paths["near_report"])
        near_orchestration = read_json(paths["near_orchestration"])
        normalized = read_json(paths["normalized"])
        failures.extend(audit_long_report(long_report))
        failures.extend(audit_long_orchestration(long_data, long_replay))
        failures.extend(
            audit_near_native(near_report, near_orchestration, sha256_file(paths["near_report"]))
        )
        inputs = normalized.get("inputs", {})
        if long_data.get("manifest_sha256") != sha256_file(paths["long_manifest"]):
            failures.append("long-budget orchestration/manifest hash mismatch")
        if long_data.get("start_gate_sha256") != sha256_file(paths["long_start_gate"]):
            failures.append("long-budget orchestration/start-gate hash mismatch")
        if near_orchestration.get("manifest_sha256") != sha256_file(paths["near_manifest"]):
            failures.append("near-native orchestration/manifest hash mismatch")
        if near_orchestration.get("start_gate_sha256") != sha256_file(
            paths["near_start_gate"]
        ):
            failures.append("near-native orchestration/start-gate hash mismatch")
        if normalized.get("status") != "ok":
            failures.append("normalized reviewer-v5 result summary is not ok")
        if inputs.get("long_report_sha256") != sha256_file(paths["long_report"]):
            failures.append("normalized summary/long-report hash mismatch")
        if inputs.get("long_manifest_sha256") != sha256_file(paths["long_manifest"]):
            failures.append("normalized summary/long-manifest hash mismatch")
        if inputs.get("near_native_report_sha256") != sha256_file(paths["near_report"]):
            failures.append("normalized summary/near-native-report hash mismatch")
        if set(normalized.get("generated_tables", [])) != set(GENERATED_TABLES):
            failures.append("normalized summary generated-table set changed")
        table_hashes = normalized.get("generated_table_sha256", {})
        for filename in GENERATED_TABLES:
            table_path = root / "paper/tables" / filename
            if table_path.is_file() and table_hashes.get(filename) != sha256_file(table_path):
                failures.append(f"normalized summary/table hash mismatch: {filename}")
    failures.extend(audit_source_hashes(source_root))
    failures.extend(audit_manuscript(root))
    checklist = (root / "docs/reviewer_major_v5/SUBMISSION_CHECKLIST_V5.md").read_text(
        encoding="utf-8"
    )
    incomplete = incomplete_required_gates(checklist)
    failures.extend(f"required checklist gate remains incomplete: {item}" for item in incomplete)
    failures = sorted(set(failures))
    return {
        "status": "pass" if not failures else "fail",
        "failure_count": len(failures),
        "failures": failures,
        "required_long_jobs": LONG_JOBS,
        "required_source_files": list(SOURCE_FILES),
        "required_generated_tables": list(GENERATED_TABLES),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded, encoding="utf-8", newline="\n")
    print(encoded, end="")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

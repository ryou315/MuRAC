"""Fail-closed audit of reviewer-driven V6 scientific completion."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from scripts.audit_neurocomputing_metadata_v5 import audit as audit_metadata
from scripts.build_reviewer_v6_tables import (
    build_horizon_table,
    build_matched_table,
    build_oracle_metrics_table,
    build_utility_table,
    split_horizon_table_sections,
)
from scripts.build_submission_metadata_v6 import STATUS_LABELS, build_metadata
from scripts.import_horizon_adaptation_v6 import (
    expected_compact_paths,
    validate_imported_compact,
)
from scripts.import_horizon_frontier_v6 import (
    HORIZON_FRONTIER_CODE_COMMIT,
    HORIZON_FRONTIER_PROTOCOL_SHA256,
)
from scripts.import_horizon_frontier_v6 import (
    expected_paths as expected_horizon_frontier_paths,
)
from scripts.import_horizon_frontier_v6 import (
    validate_imported as validate_imported_horizon_frontier,
)

V5_LEDGER_SHA256 = "0ee98f67ba449e148f1902712cf2c955d30f8f0d009d3ae3b5bda94c371a4df7"
ORACLE_PROTOCOL_SHA256 = "2bfee0be9dc171c772cce12b140d4c9fc755363013414a69d797c6712ce0c360"
MATCHED_PROTOCOL_SHA256 = "04f667257673c4ea2d905153bffe72f2c21b6fc0015b279885bf7e926f74d9ab"
UTILITY_PROTOCOL_SHA256 = "476b431a102927255723089329b31ef9e5e7b266060ce78b860bce9ed8b90dd8"
HORIZON_PROTOCOL_SHA256 = "18df7a2455453cb3d9c631177d6848462795975107601c43c7159c3f487ca559"
REREVIEW_CONTRACT_SHA256 = "331a238cbf9835b30736317ca2686c6388a73a552550fda119d2d9323f39b270"
PRE_HORIZON_V6_SOURCE_FILE_COUNT = 55
FINAL_REPORT_REQUIRED_SECTIONS = (
    "## A. Executive summary",
    "## B. Oracle damage findings",
    "## C. Matched-frontier findings",
    "## D. Long-horizon adapted results",
    "## E. Utility sensitivity",
    "## F. Manuscript corrections",
    "## G. GPQA status",
    "## H. Claim changes",
    "## I. Validation results",
    "## J. Remaining reviewer risks",
)
FINAL_REPORT_REQUIRED_QUESTIONS = (
    "Question 1: Does harmful continuation exist?",
    "Question 2: Does it persist beyond the original 1024-token regime?",
    "Question 3: Can it be predicted prospectively?",
    (
        "Question 4: Does learned damage information improve the matched "
        "accuracy--compute frontier?"
    ),
    "Question 5: Would perfect damage information improve that frontier?",
    "Question 6: Are conclusions stable across controller-training seeds?",
    (
        "Question 7: Which findings generalize, and which remain "
        "horizon/model/protocol dependent?"
    ),
)
REREVIEW_REQUIRED_HEADINGS = (
    "# Verification Review Report",
    "## Decision",
    "## Revision Response Checklist",
    "## New Issues",
    "## Decision Rationale",
    "## Residual Issues",
)
REREVIEW_PRIORITY_IDS = tuple(f"R{index}" for index in range(1, 11))
REREVIEW_STATUSES = {
    "FULLY_ADDRESSED",
    "PARTIALLY_ADDRESSED",
    "NOT_ADDRESSED",
    "MADE_WORSE",
    "CANNOT_VERIFY",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def horizon_job_complete(job: dict[str, Any]) -> bool:
    if (
        job.get("existence", {}).get("trajectory_count") != 1000
        or job.get("existence", {}).get("item_count") != 500
        or len(job.get("per_seed", {})) != 5
    ):
        return False
    for seed in job["per_seed"].values():
        primary = seed.get("primary_operating_points", {})
        for variant in ("murac-full", "murac-damage-disabled"):
            if not {"correct", "total_tokens"}.issubset(primary.get(variant, {})):
                return False
    summary = job.get("five_seed_summary", {})
    effects = summary.get("full_minus_damage_disabled", {})
    required_effects = {
        "correct",
        "total_tokens",
        "negative_flip_incident",
        "premature_stop_error",
        "prevented_full_budget_damage",
        "common_evaluation_utility",
    }
    if not required_effects.issubset(effects):
        return False
    if any(effects[name].get("seed_count") != 5 for name in required_effects):
        return False
    prediction = summary.get("damage_predictability", {})
    required_prediction = {"prevalence", "brier", "ece_10_bin"}
    if not required_prediction.issubset(prediction):
        return False
    if any(prediction[name].get("seed_count") != 5 for name in required_prediction):
        return False
    event_prevalence = job["existence"].get("harmful_adjacent_prevalence")
    if event_prevalence is None:
        return False
    if 0.0 < float(event_prevalence) < 1.0:
        discrimination = {"auroc", "auprc"}
        if not discrimination.issubset(prediction):
            return False
        if any(prediction[name].get("seed_count") != 5 for name in discrimination):
            return False
    pareto = summary.get("pareto", {})
    return all(
        pareto.get(variant, {}).get("rank_summary", {}).get("seed_count") == 5
        and isinstance(pareto.get(variant, {}).get("nondominated_seed_count"), int)
        for variant in ("murac-full", "murac-damage-disabled")
    )


def audit_consolidated_ai_declaration(texts: dict[str, str]) -> dict[str, Any]:
    """Require one AI-tools disclosure in the main paper and none in other TeX."""
    marker = "AI-assisted tools for code review and language review"
    occurrences = {
        name: re.sub(r"\s+", " ", text).count(marker)
        for name, text in texts.items()
    }
    return {
        "passed": occurrences.get("paper/main.tex") == 1
        and sum(occurrences.values()) == 1,
        "occurrences": occurrences,
    }


def audit_final_revision_report(text: str) -> dict[str, Any]:
    """Require every requested report section and immutable evidence anchor."""

    required_content = (
        "Status: SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED",
        ORACLE_PROTOCOL_SHA256,
        MATCHED_PROTOCOL_SHA256,
        UTILITY_PROTOCOL_SHA256,
        HORIZON_PROTOCOL_SHA256,
        HORIZON_FRONTIER_PROTOCOL_SHA256,
        "retrospective oracle headroom",
    )
    missing_sections = [
        heading for heading in FINAL_REPORT_REQUIRED_SECTIONS if heading not in text
    ]
    missing_content = [value for value in required_content if value not in text]
    missing_questions = [
        question for question in FINAL_REPORT_REQUIRED_QUESTIONS if question not in text
    ]
    gpqa_heading = "## G. GPQA status"
    gpqa_body = ""
    if gpqa_heading in text:
        start = text.index(gpqa_heading) + len(gpqa_heading)
        end = text.find("\n## ", start)
        gpqa_body = text[start:] if end < 0 else text[start:end]
    gpqa_route_b_complete = "ROUTE B COMPLETE" in gpqa_body
    claim_labels = (
        "claims strengthened",
        "claims weakened",
        "claims removed",
        "claims newly supported",
    )
    casefolded = text.casefold()
    missing_claim_labels = [
        label for label in claim_labels if label not in casefolded
    ]
    return {
        "passed": not missing_sections
        and not missing_content
        and not missing_questions
        and gpqa_route_b_complete
        and not missing_claim_labels,
        "missing_sections": missing_sections,
        "missing_content": missing_content,
        "missing_questions": missing_questions,
        "gpqa_route_b_complete": gpqa_route_b_complete,
        "missing_claim_labels": missing_claim_labels,
    }


def audit_independent_rereview(text: str) -> dict[str, Any]:
    """Require a complete final verification pass over every frozen concern."""

    missing_headings = [
        heading for heading in REREVIEW_REQUIRED_HEADINGS if heading not in text
    ]
    decision = ""
    decision_heading = "## Decision"
    if decision_heading in text:
        start = text.index(decision_heading) + len(decision_heading)
        end = text.find("\n## ", start)
        body = text[start:] if end < 0 else text[start:end]
        body_lines = [line.strip().strip("*`") for line in body.splitlines() if line.strip()]
        if body_lines:
            decision = body_lines[0]

    rows: dict[str, list[str]] = {}
    duplicate_ids: list[str] = []
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells or cells[0] not in REREVIEW_PRIORITY_IDS:
            continue
        row_id = cells[0]
        if row_id in rows:
            duplicate_ids.append(row_id)
        else:
            rows[row_id] = cells
    missing_priority_ids = [row_id for row_id in REREVIEW_PRIORITY_IDS if row_id not in rows]
    priority_statuses = {
        row_id: next((cell for cell in cells if cell in REREVIEW_STATUSES), None)
        for row_id, cells in rows.items()
    }
    not_fully_addressed = [
        row_id
        for row_id in REREVIEW_PRIORITY_IDS
        if priority_statuses.get(row_id) != "FULLY_ADDRESSED"
    ]
    no_unresolved_major = "No unresolved CRITICAL or MAJOR issues." in text
    return {
        "passed": not missing_headings
        and decision == "Accept"
        and not missing_priority_ids
        and not duplicate_ids
        and not not_fully_addressed
        and no_unresolved_major,
        "missing_headings": missing_headings,
        "decision": decision,
        "missing_priority_ids": missing_priority_ids,
        "duplicate_priority_ids": sorted(set(duplicate_ids)),
        "priority_statuses": priority_statuses,
        "not_fully_addressed": not_fully_addressed,
        "no_unresolved_critical_or_major": no_unresolved_major,
    }


def verify_sha_ledger(root: Path, ledger: Path) -> dict[str, Any]:
    failures = []
    entries = 0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", maxsplit=1)
        expected = expected.lower()
        target = (root / relative).resolve()
        if target != root.resolve() and root.resolve() not in target.parents:
            failures.append(f"path escape: {relative}")
            continue
        entries += 1
        if not target.is_file():
            failures.append(f"missing: {relative}")
        elif sha256(target) != expected:
            failures.append(f"hash mismatch: {relative}")
    return {"entry_count": entries, "failures": failures}


def audit(repo: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, evidence: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "evidence": evidence})

    v5_root = repo / "paper/source_data/current/reviewer_v5"
    v5_ledger = v5_root / "SHA256SUMS.txt"
    add(
        "v5_ledger_sha256",
        v5_ledger.is_file() and sha256(v5_ledger) == V5_LEDGER_SHA256,
        V5_LEDGER_SHA256,
    )
    if v5_ledger.is_file():
        result = verify_sha_ledger(v5_root, v5_ledger)
        add(
            "v5_ledger_entries",
            result["entry_count"] == 27 and not result["failures"],
            result,
        )

    config_root = repo / "configs/experiment/reviewer_v6"
    protocols = {
        "oracle_protocol": ("oracle_damage_v6.yaml", ORACLE_PROTOCOL_SHA256),
        "matched_protocol": ("matched_frontier_v6.yaml", MATCHED_PROTOCOL_SHA256),
        "utility_protocol": ("utility_sensitivity_v6.yaml", UTILITY_PROTOCOL_SHA256),
        "horizon_protocol": ("horizon_adaptation_v6.yaml", HORIZON_PROTOCOL_SHA256),
        "horizon_frontier_protocol": (
            "horizon_matched_frontier_v6.yaml",
            HORIZON_FRONTIER_PROTOCOL_SHA256,
        ),
    }
    for name, (filename, expected) in protocols.items():
        path = config_root / filename
        add(name, path.is_file() and sha256(path) == expected, expected)

    v6_root = repo / "paper/source_data/current/reviewer_v6"
    oracle_path = v6_root / "oracle_damage/orchestrator/orchestration_summary.json"
    if oracle_path.is_file():
        oracle = load_json(oracle_path)
        oracle_ok = (
            oracle.get("status") == "ok"
            and oracle.get("completed_unit_count") == 20
            and oracle.get("expected_unit_count") == 20
            and oracle.get("failure_count") == 0
            and oracle.get("total_trajectories") == 14000
            and oracle.get("total_checkpoint_scores") == 54565
            and oracle.get("base_model_generation_invoked") is False
            and oracle.get("protocol_sha256") == ORACLE_PROTOCOL_SHA256
        )
        add(
            "oracle_completion",
            oracle_ok,
            {
                key: oracle.get(key)
                for key in (
                    "status",
                    "completed_unit_count",
                    "failure_count",
                    "total_trajectories",
                    "total_checkpoint_scores",
                )
            },
        )
    else:
        add("oracle_completion", False, "missing orchestration summary")

    matched_path = v6_root / "matched_frontier/matched_frontier_report.json"
    matched = load_json(matched_path) if matched_path.is_file() else {}
    add(
        "matched_frontier_completion",
        matched.get("status") == "ok"
        and matched.get("unit_count") == 20
        and matched.get("matched_policy_row_count") == 702000
        and matched.get("matched_token_row_count") == 300
        and matched.get("matched_accuracy_row_count") == 850
        and matched.get("interpolation_used") is False
        and matched.get("extrapolation_used") is False
        and matched.get("protocol_sha256") == MATCHED_PROTOCOL_SHA256,
        {
            key: matched.get(key)
            for key in (
                "status",
                "unit_count",
                "matched_policy_row_count",
                "matched_token_row_count",
                "matched_accuracy_row_count",
            )
        },
    )
    matched_token_path = v6_root / "matched_frontier/matched_token_summary.csv"
    matched_token_rows: list[dict[str, str]] = []
    fixed_rows: list[dict[str, str]] = []
    if matched_token_path.is_file():
        with matched_token_path.open(encoding="utf-8", newline="") as handle:
            matched_token_rows = list(csv.DictReader(handle))
            fixed_rows = [
                row
                for row in matched_token_rows
                if row.get("controller") == "fixed-512"
            ]
    add(
        "fixed_512_matched_token_boundary",
        len(fixed_rows) == 60
        and all(row.get("matched") == "False" for row in fixed_rows),
        {
            "row_count": len(fixed_rows),
            "matched_count": sum(
                row.get("matched") == "True" for row in fixed_rows
            ),
        },
    )

    utility_path = v6_root / "utility_sensitivity/utility_sensitivity_report.json"
    utility = load_json(utility_path) if utility_path.is_file() else {}
    add(
        "utility_completion",
        utility.get("status") == "ok"
        and utility.get("protocol_sha256") == UTILITY_PROTOCOL_SHA256
        and utility.get("primary_margins_unchanged") is True
        and utility.get("test_selected_margin_deployed") is False
        and utility.get("v5_lambda_0.8_reproduction_check_count") == 120,
        {
            key: utility.get(key)
            for key in (
                "status",
                "primary_margins_unchanged",
                "test_selected_margin_deployed",
                "v5_lambda_0.8_reproduction_check_count",
            )
        },
    )

    if matched and utility:
        expected_tables = {
            "paper/tables/table_oracle_matched_v6.tex": build_matched_table(
                matched, matched_token_rows
            ),
            "paper/tables/table_oracle_operating_metrics_v6.tex": (
                build_oracle_metrics_table(matched_token_rows)
            ),
            "paper/tables/table_utility_sensitivity_v6.tex": build_utility_table(utility),
        }
        for relative, expected in expected_tables.items():
            path = repo / relative
            add(
                f"generated_table:{relative}",
                path.is_file() and path.read_text(encoding="utf-8") == expected,
                relative,
            )

    horizon_dir = v6_root / "horizon_adaptation"
    horizon_frontier_dir = v6_root / "horizon_matched_frontier"
    horizon_path = horizon_dir / "horizon_adaptation_report.json"
    orchestration_path = horizon_dir / "orchestration_summary.json"
    horizon_frontier_path = (
        horizon_frontier_dir / "horizon_matched_frontier_report.json"
    )
    horizon_pareto_path = horizon_frontier_dir / "horizon_pareto_summary.json"
    if (
        horizon_path.is_file()
        and orchestration_path.is_file()
        and horizon_frontier_path.is_file()
        and horizon_pareto_path.is_file()
    ):
        horizon = load_json(horizon_path)
        orchestration = load_json(orchestration_path)
        horizon_frontier = load_json(horizon_frontier_path)
        horizon_pareto = load_json(horizon_pareto_path)
        jobs = horizon.get("jobs", {})
        jobs_ok = len(jobs) == 6 and all(
            horizon_job_complete(job) for job in jobs.values()
        )
        orchestration_ok = (
            orchestration.get("status") == "ok"
            and orchestration.get("manifest_sha256") == HORIZON_PROTOCOL_SHA256
            and orchestration.get("expected_controller_units") == 60
            and len(orchestration.get("collection_results", [])) == 16
            and len(orchestration.get("feature_results", [])) == 16
            and len(orchestration.get("reliability_results", [])) == 16
            and len(orchestration.get("training_results", [])) == 60
            and len(orchestration.get("margin_results", [])) == 6
            and len(orchestration.get("evaluation_results", [])) == 60
            and orchestration.get("final_test_margin_calibration_invoked") is False
        )
        add(
            "horizon_completion",
            horizon.get("status") == "ok"
            and jobs_ok
            and orchestration_ok
            and horizon_frontier.get("status") == "ok"
            and horizon_frontier.get("protocol_sha256")
            == HORIZON_FRONTIER_PROTOCOL_SHA256
            and horizon_frontier.get("analysis_code_commit")
            == HORIZON_FRONTIER_CODE_COMMIT
            and len(horizon_frontier.get("overlap", {})) == 6
            and horizon_pareto.get("status") == "ok"
            and len(horizon_pareto.get("panels", {})) == 30,
            {
                "job_count": len(jobs),
                "orchestration_status": orchestration.get("status"),
                "frontier_status": horizon_frontier.get("status"),
            },
        )
        historical_long_budget = load_json(
            repo
            / "paper/source_data/current/reviewer_v5/long_budget_report.json"
        )
        horizon_table = repo / "paper/tables/table_horizon_adapted_v6.tex"
        horizon_secondary_table = (
            repo / "paper/tables/table_horizon_adapted_v6_secondary.tex"
        )
        generated_horizon_tables = build_horizon_table(
            horizon,
            historical_long_budget,
            horizon_frontier,
            horizon_pareto,
        )
        generated_horizon_primary, generated_horizon_secondary = (
            split_horizon_table_sections(generated_horizon_tables)
        )
        add(
            "generated_table:paper/tables/table_horizon_adapted_v6.tex",
            horizon_table.is_file()
            and horizon_table.read_text(encoding="utf-8")
            == generated_horizon_primary,
            "paper/tables/table_horizon_adapted_v6.tex",
        )
        add(
            "generated_table:paper/tables/table_horizon_adapted_v6_secondary.tex",
            horizon_secondary_table.is_file()
            and horizon_secondary_table.read_text(encoding="utf-8")
            == generated_horizon_secondary,
            "paper/tables/table_horizon_adapted_v6_secondary.tex",
        )
        try:
            compact_import = validate_imported_compact(horizon_dir)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            add("horizon_compact_import", False, str(error))
        else:
            add(
                "horizon_compact_import",
                compact_import["status"] == "ok",
                {
                    "status": compact_import["status"],
                    "imported_file_count": compact_import["imported_file_count"],
                },
            )
        try:
            frontier_import = validate_imported_horizon_frontier(
                horizon_frontier_dir
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            add("horizon_frontier_compact_import", False, str(error))
        else:
            add(
                "horizon_frontier_compact_import",
                frontier_import["status"] == "ok",
                {
                    "status": frontier_import["status"],
                    "imported_file_count": frontier_import["imported_file_count"],
                },
            )
    else:
        add("horizon_completion", False, "accepted compact horizon reports missing")

    v6_ledger = v6_root / "SHA256SUMS.txt"
    if v6_ledger.is_file():
        result = verify_sha_ledger(v6_root, v6_ledger)
        ledger_paths = {
            line.split("  ", maxsplit=1)[1]
            for line in v6_ledger.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        actual_paths = {
            path.relative_to(v6_root).as_posix()
            for path in v6_root.rglob("*")
            if path.is_file() and path != v6_ledger
        }
        expected_count = (
            PRE_HORIZON_V6_SOURCE_FILE_COUNT
            + len(expected_compact_paths())
            + 1  # IMPORT_MANIFEST.json
            + len(expected_horizon_frontier_paths())
            + 1  # horizon-frontier IMPORT_MANIFEST.json
        )
        add(
            "v6_source_data_ledger",
            result["entry_count"] == expected_count
            and not result["failures"]
            and ledger_paths == actual_paths,
            {
                **result,
                "expected_entry_count": expected_count,
                "unlisted_files": sorted(actual_paths - ledger_paths),
                "missing_files": sorted(ledger_paths - actual_paths),
            },
        )
    else:
        add("v6_source_data_ledger", False, "missing SHA256SUMS.txt")

    manuscript = (repo / "paper/main.tex").read_text(encoding="utf-8")
    required_phrases = (
        "Does harmful continuation exist?",
        "Is harmful continuation predictable?",
        "Does learned damage modeling yield stable independent gains?",
        "Does damage modeling improve the matched",
        "accuracy--generated-output-token frontier?",
        "Does retrospective oracle information expose construct-validity",
        "headroom?",
        "Horizon-adapted controllers test longer reasoning regimes",
        "table_horizon_adapted_v6",
        "Does the boundary recur in a prospectively locked MATH cohort?",
        "trajectory-level harmful-continuation incidence",
        "adjacent-transition harmful-event prevalence",
    )
    add(
        "manuscript_scientific_structure",
        all(value in manuscript for value in required_phrases),
        required_phrases,
    )
    forbidden_phrases = (
        "Untouched 200-item",
        "untouched confirmation",
        "Frozen online policy and complete accounting",
        "prepared with OpenAI Codex assistance",
        "Case" + "~1",
        "Case" + " 1",
    )
    add(
        "manuscript_prohibited_claims",
        not any(value in manuscript for value in forbidden_phrases),
        forbidden_phrases,
    )
    highlights = [
        line.strip()
        for line in (repo / "paper/highlights.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    add(
        "elsevier_highlights_contract",
        3 <= len(highlights) <= 5 and all(len(value) <= 85 for value in highlights),
        {
            "count": len(highlights),
            "character_counts": [len(value) for value in highlights],
        },
    )
    cover_letter = (repo / "paper/cover_letter.md").read_text(encoding="utf-8")
    add(
        "cover_letter_article_type_author_gate",
        "confirm the article type" in cover_letter
        and "our Research Article" not in cover_letter,
        "article type remains author controlled",
    )
    ai_heading = r"\section*{Declaration of generative AI and AI-assisted technologies in the"
    bibliography = r"\bibliography{references}"
    ai_before_references = False
    if ai_heading in manuscript and bibliography in manuscript:
        ai_to_references = manuscript[manuscript.index(ai_heading) : manuscript.index(bibliography)]
        ai_before_references = ai_to_references.count(r"\section") == 1
    add(
        "elsevier_ai_declaration_location",
        ai_before_references,
        "separate AI declaration immediately before the reference block",
    )
    ai_texts = {
        "paper/main.tex": manuscript,
        "paper/supplement.tex": (repo / "paper/supplement.tex").read_text(
            encoding="utf-8"
        ),
    }
    ai_texts.update(
        {
            str(path.relative_to(repo)).replace("\\", "/"): path.read_text(
                encoding="utf-8"
            )
            for path in sorted((repo / "paper/tables").glob("*.tex"))
        }
    )
    ai_consolidation = audit_consolidated_ai_declaration(ai_texts)
    add(
        "elsevier_ai_declaration_consolidated",
        ai_consolidation["passed"],
        ai_consolidation["occurrences"],
    )
    try:
        metadata_report = audit_metadata(
            repo / "paper/main.tex",
            repo / "paper/highlights.txt",
            repo / "SUBMISSION_METADATA_TEMPLATE_V6.md",
        )
    except (OSError, ValueError) as error:
        add("submission_metadata_sync", False, str(error))
    else:
        add(
            "submission_metadata_sync",
            metadata_report["status"] == "pass",
            metadata_report,
        )
    metadata_path = repo / "SUBMISSION_METADATA_TEMPLATE_V6.md"
    metadata_text = metadata_path.read_text(encoding="utf-8")
    status_keys = [
        key for key, label in STATUS_LABELS.items() if f"Status: **{label}**" in metadata_text
    ]
    generated_metadata_matches = False
    if len(status_keys) == 1:
        generated_metadata_matches = metadata_text == build_metadata(
            repo / "paper/main.tex",
            repo / "paper/highlights.txt",
            status_keys[0],
        )
    add(
        "generated_submission_metadata",
        generated_metadata_matches,
        {"detected_status_keys": status_keys},
    )
    add(
        "submission_metadata_completion_status",
        status_keys == ["scientific-complete"],
        "SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED",
    )
    for relative in (
        "FINAL_V6_REVISION_REPORT.md",
        "FINAL_AUTHOR_ACTION_REQUIRED.md",
        "SUBMISSION_METADATA_TEMPLATE_V6.md",
        "docs/reviewer_major_v6/SUBMISSION_CHECKLIST_V6.md",
    ):
        add(f"required_file:{relative}", (repo / relative).is_file(), relative)
    final_report_path = repo / "FINAL_V6_REVISION_REPORT.md"
    if final_report_path.is_file():
        final_report = final_report_path.read_text(encoding="utf-8")
        report_audit = audit_final_revision_report(final_report)
        add(
            "final_revision_report_content",
            report_audit["passed"],
            report_audit,
        )
    else:
        add(
            "final_revision_report_content",
            False,
            "FINAL_V6_REVISION_REPORT.md is missing",
        )

    rereview_contract_path = (
        repo / "docs/reviewer_major_v6/INDEPENDENT_REREVIEW_CONTRACT_V6.md"
    )
    add(
        "independent_rereview_contract",
        rereview_contract_path.is_file()
        and sha256(rereview_contract_path) == REREVIEW_CONTRACT_SHA256,
        {
            "path": "docs/reviewer_major_v6/INDEPENDENT_REREVIEW_CONTRACT_V6.md",
            "expected_sha256": REREVIEW_CONTRACT_SHA256,
            "actual_sha256": (
                sha256(rereview_contract_path) if rereview_contract_path.is_file() else None
            ),
        },
    )

    rereview_path = repo / "docs/reviewer_major_v6/INDEPENDENT_REREVIEW_V6.md"
    if rereview_path.is_file():
        rereview_audit = audit_independent_rereview(
            rereview_path.read_text(encoding="utf-8")
        )
        add(
            "independent_verification_rereview",
            rereview_audit["passed"],
            rereview_audit,
        )
    else:
        add(
            "independent_verification_rereview",
            False,
            "docs/reviewer_major_v6/INDEPENDENT_REREVIEW_V6.md is missing",
        )

    failures = [check for check in checks if not check["passed"]]
    return {
        "status": "pass" if not failures else "fail",
        "check_count": len(checks),
        "failure_count": len(failures),
        "failures": [check["name"] for check in failures],
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.repo_root.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "checks"}))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

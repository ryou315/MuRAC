from __future__ import annotations

from pathlib import Path

from scripts.audit_reviewer_v6_scientific_completion import (
    FINAL_REPORT_REQUIRED_QUESTIONS,
    FINAL_REPORT_REQUIRED_SECTIONS,
    HORIZON_FRONTIER_PROTOCOL_SHA256,
    HORIZON_PROTOCOL_SHA256,
    MATCHED_PROTOCOL_SHA256,
    ORACLE_PROTOCOL_SHA256,
    REREVIEW_CONTRACT_SHA256,
    UTILITY_PROTOCOL_SHA256,
    audit_consolidated_ai_declaration,
    audit_final_revision_report,
    audit_independent_rereview,
    horizon_job_complete,
    sha256,
    verify_sha_ledger,
)
from scripts.build_reviewer_v6_source_hashes import build_ledger
from scripts.build_reviewer_v6_tables import (
    MODEL_LABELS,
    build_horizon_table,
    build_matched_table,
    build_oracle_metrics_table,
    split_horizon_table_sections,
)


def test_sha_ledger_accepts_uppercase_digest_and_verifies_bytes(tmp_path: Path) -> None:
    target = tmp_path / "evidence.json"
    target.write_bytes(b'{"status":"ok"}\n')
    ledger = tmp_path / "SHA256SUMS.txt"
    ledger.write_text(
        f"{sha256(target).upper()}  {target.name}\n",
        encoding="utf-8",
        newline="\n",
    )

    result = verify_sha_ledger(tmp_path, ledger)

    assert result == {"entry_count": 1, "failures": []}


def test_sha_ledger_rejects_path_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-evidence.json"
    outside.write_bytes(b"not admissible\n")
    ledger = tmp_path / "SHA256SUMS.txt"
    ledger.write_text(
        f"{sha256(outside)}  ../{outside.name}\n",
        encoding="utf-8",
        newline="\n",
    )

    result = verify_sha_ledger(tmp_path, ledger)

    assert result["entry_count"] == 0
    assert result["failures"] == [f"path escape: ../{outside.name}"]


def test_ai_declaration_must_be_consolidated_in_main_tex() -> None:
    accepted = audit_consolidated_ai_declaration(
        {
            "paper/main.tex": (
                "Declaration: AI-assisted tools for code review and language review."
            ),
            "paper/supplement.tex": "No repeated product disclosure.",
            "paper/tables/table.tex": "A scientific caption.",
        }
    )
    repeated = audit_consolidated_ai_declaration(
        {
            "paper/main.tex": (
                "Declaration: AI-assisted tools for code review and language review."
            ),
            "paper/supplement.tex": (
                "AI-assisted tools for code review and language review."
            ),
        }
    )

    assert accepted["passed"] is True
    assert repeated["passed"] is False


def test_independent_rereview_contract_matches_frozen_hash() -> None:
    repo = Path(__file__).resolve().parents[1]
    contract = repo / "docs/reviewer_major_v6/INDEPENDENT_REREVIEW_CONTRACT_V6.md"

    assert sha256(contract) == REREVIEW_CONTRACT_SHA256


def test_final_revision_report_requires_all_requested_sections_and_gates() -> None:
    bodies = {
        "## A. Executive summary": (
            "Status: SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED"
        ),
        "## B. Oracle damage findings": ORACLE_PROTOCOL_SHA256,
        "## C. Matched-frontier findings": MATCHED_PROTOCOL_SHA256,
        "## D. Long-horizon adapted results": HORIZON_PROTOCOL_SHA256,
        "## E. Utility sensitivity": UTILITY_PROTOCOL_SHA256,
        "## F. Manuscript corrections": "Corrections completed.",
        "## G. GPQA status": "ROUTE B COMPLETE",
        "## H. Claim changes": (
            "Claims strengthened; claims weakened; claims removed; "
            "claims newly supported."
        ),
        "## I. Validation results": "Validation evidence.",
        "## J. Remaining reviewer risks": "Residual risks retained.",
    }
    report = "\n\n".join(
        f"{heading}\n\n{bodies[heading]}" for heading in FINAL_REPORT_REQUIRED_SECTIONS
    )
    report += (
        f"\n\n{HORIZON_FRONTIER_PROTOCOL_SHA256}"
        "\n\nretrospective oracle headroom\n"
    )
    report += "\n".join(FINAL_REPORT_REQUIRED_QUESTIONS)

    accepted = audit_final_revision_report(report)
    missing_section = audit_final_revision_report(
        report.replace("## J. Remaining reviewer risks", "## J. Risks")
    )
    missing_route_b = audit_final_revision_report(
        report.replace("ROUTE B COMPLETE", "ROUTE B INCOMPLETE")
    )
    ambiguous_status = audit_final_revision_report(
        report.replace(
            "Status: SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED",
            "Status: COMPLETE",
        )
    )
    missing_question = audit_final_revision_report(
        report.replace(FINAL_REPORT_REQUIRED_QUESTIONS[3], "Question 4: omitted")
    )

    assert accepted["passed"] is True
    assert missing_section["passed"] is False
    assert missing_section["missing_sections"] == [
        "## J. Remaining reviewer risks"
    ]
    assert missing_route_b["passed"] is False
    assert missing_route_b["gpqa_route_b_complete"] is False
    assert ambiguous_status["passed"] is False
    assert missing_question["passed"] is False
    assert missing_question["missing_questions"] == [FINAL_REPORT_REQUIRED_QUESTIONS[3]]


def test_independent_rereview_requires_accept_and_all_priority_items_verified() -> None:
    rows = "\n".join(
        f"| R{index} | Concern {index} | FULLY_ADDRESSED | Verified evidence |"
        for index in range(1, 11)
    )
    report = f"""# Verification Review Report

## Decision

**Accept**

## Revision Response Checklist

| ID | Original concern | Status | Evidence |
|---|---|---|---|
{rows}

## New Issues

No unresolved CRITICAL or MAJOR issues.

## Decision Rationale

Every Priority-1 concern was independently verified.

## Residual Issues

Author-controlled upload gates remain open.
"""

    accepted = audit_independent_rereview(report)
    partial = audit_independent_rereview(
        report.replace(
            "| R4 | Concern 4 | FULLY_ADDRESSED |",
            "| R4 | Concern 4 | PARTIALLY_ADDRESSED |",
        )
    )
    duplicate = audit_independent_rereview(
        report.replace(rows, rows + "\n| R10 | Duplicate | FULLY_ADDRESSED | Evidence |")
    )
    major = audit_independent_rereview(
        report.replace("No unresolved CRITICAL or MAJOR issues.", "One MAJOR issue remains.")
    )

    assert accepted["passed"] is True
    assert partial["passed"] is False
    assert partial["not_fully_addressed"] == ["R4"]
    assert duplicate["passed"] is False
    assert duplicate["duplicate_priority_ids"] == ["R10"]
    assert major["passed"] is False
    assert major["no_unresolved_critical_or_major"] is False


def _seed_summary(mean: float, minimum: float, maximum: float) -> dict:
    return {
        "mean": mean,
        "sample_sd": 0.0,
        "min": minimum,
        "max": maximum,
        "positive_count": 3,
        "negative_count": 2,
        "zero_count": 0,
        "seed_count": 5,
    }


def test_horizon_job_completion_requires_prediction_effect_and_pareto_contracts() -> None:
    metric = _seed_summary(0.1, 0.0, 0.2)
    job = {
        "existence": {
            "trajectory_count": 1000,
            "item_count": 500,
            "harmful_adjacent_prevalence": 0.02,
        },
        "per_seed": {
            str(seed): {
                "primary_operating_points": {
                    "murac-full": {"correct": 0.4, "total_tokens": 500.0},
                    "murac-damage-disabled": {
                        "correct": 0.39,
                        "total_tokens": 510.0,
                    },
                }
            }
            for seed in range(5)
        },
        "five_seed_summary": {
            "full_minus_damage_disabled": {
                name: dict(metric)
                for name in (
                    "correct",
                    "total_tokens",
                    "negative_flip_incident",
                    "premature_stop_error",
                    "prevented_full_budget_damage",
                    "common_evaluation_utility",
                )
            },
            "damage_predictability": {
                name: dict(metric)
                for name in ("prevalence", "auroc", "auprc", "brier", "ece_10_bin")
            },
            "pareto": {
                variant: {
                    "rank_summary": dict(metric),
                    "nondominated_seed_count": 3,
                }
                for variant in ("murac-full", "murac-damage-disabled")
            },
        },
    }

    assert horizon_job_complete(job)
    del job["five_seed_summary"]["damage_predictability"]["auroc"]
    assert not horizon_job_complete(job)
    job["existence"]["harmful_adjacent_prevalence"] = 0.0
    del job["five_seed_summary"]["damage_predictability"]["auprc"]
    assert horizon_job_complete(job)


def test_damage_table_includes_raw_disabled_learned_and_oracle_points() -> None:
    report = {"training_seed_effect_summaries": {}}
    rows = []
    specifications = [
        ("qwen3-8b", "math500", "0.35"),
        ("qwen3-8b", "confirmation_corrected", "0.35"),
        ("deepseek-r1-distill-llama-8b", "math500", "0.3"),
        ("deepseek-r1-distill-llama-8b", "confirmation_corrected", "0.3"),
    ]
    for model, cohort, accuracy_target in specifications:
        token_prefix = f"matched_token/{model}/{cohort}/overlap_50_percent"
        accuracy_prefix = (
            f"matched_accuracy/{model}/{cohort}/accuracy_{accuracy_target}"
        )
        for comparison in (
            "murac-oracle-damage_minus_murac-damage-disabled",
            "murac-full_minus_murac-damage-disabled",
        ):
            report["training_seed_effect_summaries"][
                f"{token_prefix}/{comparison}/correct"
            ] = {
                "defined_seed_count": 5,
                "mean": 0.02,
                "min": 0.01,
                "max": 0.03,
            }
            report["training_seed_effect_summaries"][
                f"{accuracy_prefix}/{comparison}/total_tokens"
            ] = {
                "defined_seed_count": 5,
                "mean": -20.0,
                "min": -30.0,
                "max": -10.0,
            }
        for seed in range(5):
            for controller, accuracy in (
                ("murac-damage-disabled", 0.40),
                ("murac-full", 0.41),
                ("murac-oracle-damage", 0.43),
            ):
                rows.append(
                    {
                        "model": model,
                        "cohort": cohort,
                        "training_seed": seed,
                        "target_name": "overlap_50_percent",
                        "controller": controller,
                        "matched": True,
                        "accuracy": accuracy,
                        "mean_total_tokens": 500.0 + seed,
                        "negative_flip_incident_rate": 0.02,
                        "positive_flip_capture_rate": 0.08,
                        "premature_stop_error_rate": 0.15,
                        "prevented_full_budget_damage_rate": 0.03,
                    }
                )

    table = build_matched_table(report, rows)

    assert "Damage-source operating points" in table
    assert table.count("& Disabled &") == 4
    assert table.count("& Learned &") == 4
    assert table.count("& Oracle &") == 4
    assert r"$40.00$ [$40.00$, $40.00$]" in table
    assert r"$502.0$ [$500.0$, $504.0$]" in table

    diagnostics = build_oracle_metrics_table(rows)
    assert "correct-to-incorrect incidents" in diagnostics
    assert diagnostics.count("& Disabled &") == 8
    assert diagnostics.count("& Learned &") == 8
    assert diagnostics.count("& Oracle &") == 8
    assert r"$2.00$ [$2.00$, $2.00$]" in diagnostics
    assert r"$15.00$ [$15.00$, $15.00$]" in diagnostics
    assert "clairvoyant, retrospective, and" in diagnostics
    assert diagnostics.count(r"\resizebox{\linewidth}{!}{%") == 2


def test_horizon_table_uses_all_frozen_cells_and_prespecified_metrics() -> None:
    report = {"status": "ok", "jobs": {}}
    historical = {"existence": {}}
    matched = {"status": "ok", "training_seed_effect_summaries": {}}
    pareto = {"status": "ok", "panels": {}}
    for model in MODEL_LABELS:
        historical["existence"][f"math500-{model}"] = {
            "fixed_budget_accuracy": {
                str(horizon): {
                    "defined": True,
                    "estimate": 0.625,
                    "trajectory_count": 1000,
                    "item_count": 500,
                }
                for horizon in (1024, 2048, 4096)
            }
        }
        for horizon in (1024, 2048, 4096):
            matched["training_seed_effect_summaries"][
                (
                    f"matched_token/{model}/horizon-{horizon}/overlap_50_percent/"
                    "murac-full_minus_murac-damage-disabled/correct"
                )
            ] = {
                "defined_seed_count": 4,
                "mean": 0.01,
                "sample_sd": 0.01,
                "min": -0.01,
                "max": 0.02,
            }
            matched.setdefault("overlap", {})[f"{model}/horizon-{horizon}"] = {
                "token_targets": [
                    {"name": "overlap_50_percent", "value": 512.5}
                ],
                "accuracy_targets": [0.2, 0.3, 0.4],
            }
            matched["training_seed_effect_summaries"][
                (
                    f"matched_accuracy/{model}/horizon-{horizon}/accuracy_0.3/"
                    "murac-full_minus_murac-damage-disabled/total_tokens"
                )
            ] = {
                "defined_seed_count": 5,
                "mean": -12.3,
                "sample_sd": 10.0,
                "min": -20.0,
                "max": 5.0,
            }
            for seed in range(5):
                pareto["panels"][f"{model}/horizon-{horizon}/seed-{seed}"] = {
                    "controller_frontier_contribution": {
                        "murac-full": 2 if seed < 4 else 0,
                        "murac-damage-disabled": 1,
                        "fixed-full-budget": 1 if seed == 0 else 0,
                    }
                }
            report["jobs"][f"{model}/horizon-{horizon}"] = {
                "existence": {
                    "trajectory_count": 1000,
                    "item_count": 500,
                    "trajectory_any_harmful_rate": 0.1234,
                    "harmful_adjacent_prevalence": 0.01234,
                },
                "per_seed": {str(seed): {} for seed in range(5)},
                "five_seed_summary": {
                    "primary_operating_points": {
                        "murac-full": {
                            "correct": _seed_summary(0.60, 0.58, 0.62),
                            "total_tokens": _seed_summary(600.0, 580.0, 620.0),
                        },
                        "murac-damage-disabled": {
                            "correct": _seed_summary(0.59, 0.57, 0.61),
                            "total_tokens": _seed_summary(610.0, 590.0, 630.0),
                        },
                    },
                    "damage_predictability": {"auprc": _seed_summary(0.2, 0.1, 0.3)},
                    "full_minus_damage_disabled": {
                        "correct": _seed_summary(0.01, 0.0, 0.02),
                        "total_tokens": _seed_summary(-10.0, -20.0, 0.0),
                        "common_evaluation_utility": _seed_summary(0.004, -0.001, 0.01),
                    },
                },
            }

    table = build_horizon_table(report, historical, matched, pareto)

    assert table.count("Qwen &") == 18
    assert table.count("DeepSeek &") == 18
    assert "Full-budget acc." in table
    assert "Learned acc." in table
    assert "Disabled acc." in table
    assert r"$60.00\mathbin{\pm}0.00$" in table
    assert "Matched-token learned intervention" in table
    assert "Target tokens" in table
    assert "$512.5$" in table
    assert r"$+1.00$ [$-1.00$, $+2.00$] ($n=4$)" in table
    assert "Matched-accuracy learned intervention" in table
    assert "Target accuracy" in table
    assert r"$-12.3$ [$-20.0$, $+5.0$] ($n=5$)" in table
    assert "Trajectory incidence" in table
    assert "Adjacent-transition prevalence" in table
    assert "Damage AUPRC" in table
    assert r"$\Delta$accuracy (pp)" in table
    assert "3/2/0" in table
    assert "historical V5 zero-shot transfer" in table
    assert "Exact Pareto contribution" in table
    assert table.count("4/5 & 5/5 & 1/5") == 6
    assert table.count(r"\begin{table}[!tbp]") == 2
    assert table.count(r"\begin{table}[H]") == 1
    assert table.count(r"\resizebox{\linewidth}{!}{%") == 3
    assert r"\label{tab:horizon-adapted-v6-effects}" in table
    assert r"\label{tab:horizon-adapted-v6-matched}" in table
    primary, secondary = split_horizon_table_sections(table)
    assert r"\label{tab:horizon-adapted-v6-effects}" not in primary
    assert r"\label{tab:horizon-adapted-v6-matched}" in primary
    assert r"\label{tab:horizon-adapted-v6-effects}" in secondary


def test_v6_ledger_seals_readme_and_is_deterministic(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("evidence boundary\n", encoding="utf-8")
    nested = tmp_path / "accepted" / "report.json"
    nested.parent.mkdir()
    nested.write_text('{"status":"ok"}\n', encoding="utf-8")

    first = build_ledger(tmp_path)
    first_ledger = (tmp_path / "SHA256SUMS.txt").read_bytes()
    second = build_ledger(tmp_path)

    assert first == second
    assert set(first) == {"README.md", "accepted/report.json"}
    assert (tmp_path / "SHA256SUMS.txt").read_bytes() == first_ledger
    assert b"SHA256SUMS.txt" not in first_ledger

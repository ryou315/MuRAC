from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts.assemble_submission_package_v5 import (
    FROZEN_RR3_BUNDLE_SHA256,
    FROZEN_RR3_ZIP_SHA256,
    build_manifest,
    incomplete_required_gates,
    sha256,
)
from scripts.assemble_submission_package_v6 import (
    copy_current_source_data,
    snapshot_sha256,
    snapshot_tree,
    write_package_readme_v6,
)
from scripts.verify_submission_package_v6 import (
    FINAL_PACKAGE_STATUS,
    REQUIRED_CURRENT_SOURCE_DATA,
    SMOKE_PACKAGE_STATUS,
    hash_tree,
    hash_tree_sha256,
    verify_completion_records,
    verify_current_source_data,
    verify_package,
    verify_package_readme_status,
    verify_sidecar,
    verify_zip_crc_and_members,
)

ROOT = Path(__file__).resolve().parents[1]


def run_git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def write_sidecar(path: Path) -> None:
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{sha256(path)}  {path.name}\n", encoding="utf-8"
    )


def test_v6_checklist_separates_scientific_ai_audit_from_author_approval() -> None:
    checklist = (ROOT / "docs/reviewer_major_v6/SUBMISSION_CHECKLIST_V6.md").read_text(
        encoding="utf-8"
    )
    incomplete = incomplete_required_gates(checklist)
    assert not any("scientific disclosure audit" in item for item in incomplete)
    assert not any(
        "Authors approve the current Elsevier AI declaration" in item for item in incomplete
    )
    assert "- [x] V6 package smoke passes" in checklist
    assert "- [x] Current Elsevier AI declaration" in checklist
    assert not any("package smoke passes" in item for item in incomplete)
    assert not any("final package pass" in item for item in incomplete)


def test_v6_package_readme_labels_author_gate_and_frozen_inputs(tmp_path: Path) -> None:
    main_pdf = tmp_path / "main.pdf"
    supplement_pdf = tmp_path / "supplement.pdf"
    rr3_zip = tmp_path / "rr3.zip"
    rr3_bundle = tmp_path / "rr3.bundle"
    for path, payload in (
        (main_pdf, b"main"),
        (supplement_pdf, b"supplement"),
        (rr3_zip, b"rr3 zip"),
        (rr3_bundle, b"rr3 bundle"),
    ):
        path.write_bytes(payload)

    root = tmp_path / "package"
    root.mkdir()
    write_package_readme_v6(
        root,
        package_status=FINAL_PACKAGE_STATUS,
        source_commit="abc123",
        upstream_source_commit="def456",
        main_pdf=main_pdf,
        supplement_pdf=supplement_pdf,
        rr3_zip=rr3_zip,
        rr3_bundle=rr3_bundle,
    )
    value = (root / "00_READ_ME_FIRST.md").read_text(encoding="utf-8")
    assert "reviewer-driven V6" in value
    assert f"Status: **{FINAL_PACKAGE_STATUS}**" in value
    assert "SCIENTIFIC REVISION COMPLETE - AUTHOR INPUT REQUIRED" not in value
    assert "AUTHOR INPUT REQUIRED" in value
    assert "Article type: **AUTHOR INPUT REQUIRED**" in value
    assert "Article type: Research Article" not in value
    assert "history-free Route-B source archive" in value
    assert "GPQA empirical reports and historical archives" in value
    assert "`abc123`" in value and "`def456`" in value
    assert sha256(main_pdf) in value
    assert sha256(rr3_zip) in value


def test_package_readme_status_is_fail_closed(tmp_path: Path) -> None:
    readme = tmp_path / "00_READ_ME_FIRST.md"
    readme.write_text(f"Status: **{FINAL_PACKAGE_STATUS}**\n", encoding="utf-8")
    assert verify_package_readme_status(tmp_path, "final") == FINAL_PACKAGE_STATUS
    with pytest.raises(RuntimeError, match="status disagrees"):
        verify_package_readme_status(tmp_path, "smoke_only")

    readme.write_text(f"Status: **{SMOKE_PACKAGE_STATUS}**\n", encoding="utf-8")
    assert verify_package_readme_status(tmp_path, "smoke_only") == SMOKE_PACKAGE_STATUS
    with pytest.raises(RuntimeError, match="status disagrees"):
        verify_package_readme_status(tmp_path, "final")


def test_v6_package_copies_current_figure_and_table_inputs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    current = repo / "paper/source_data/current"
    figures = repo / "paper/figures"
    current.mkdir(parents=True)
    figures.mkdir(parents=True)
    inputs = {
        "all_learned_policy_operating_curves_v5.csv": "method,value\nfull,1\n",
        "figure5_systems_source.csv": "method,value\nfull,2\n",
        "README.md": "current inputs\n",
    }
    for name, payload in inputs.items():
        (current / name).write_text(payload, encoding="utf-8")
    (current / "reviewer_v5").mkdir()
    (current / "reviewer_v5/frozen.txt").write_text("frozen\n", encoding="utf-8")
    figure3_payload = "method,value\nfull,1\n"
    (figures / "figure3_policy_frontiers_source.csv").write_text(
        figure3_payload, encoding="utf-8"
    )

    audit_root = tmp_path / "package/04_SOURCE_DATA_AND_AUDIT"
    destination = audit_root / "source_data"
    destination.mkdir(parents=True)
    (destination / "retained_rr3_input.csv").write_text(
        "method,value\nlegacy,3\n", encoding="utf-8"
    )
    copied = copy_current_source_data(repo, audit_root)

    assert copied == 5
    assert {path.name for path in destination.iterdir()} == {
        *inputs,
        "figure3_policy_frontiers_source.csv",
        "retained_rr3_input.csv",
    }
    assert (destination / "figure3_policy_frontiers_source.csv").read_text(
        encoding="utf-8"
    ) == figure3_payload
    assert not (destination / "reviewer_v5").exists()


def test_v6_rr3_snapshot_detects_immutable_evidence_drift(tmp_path: Path) -> None:
    root = tmp_path / "accepted_numeric_artifacts_v4"
    root.mkdir()
    artifact = root / "report.json"
    artifact.write_text('{"status":"ok"}\n', encoding="utf-8")

    before = snapshot_tree(root)
    before_digest = snapshot_sha256(before)
    artifact.write_text('{"status":"changed"}\n', encoding="utf-8")
    after = snapshot_tree(root)

    assert before != after
    assert before_digest != snapshot_sha256(after)


def test_verify_submission_package_v6_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    run_git(repo, "init")
    run_git(repo, "config", "user.name", "MuRAC Test")
    run_git(repo, "config", "user.email", "murac-test@example.invalid")
    (repo / "README.md").write_text("Route-B source\n", encoding="utf-8")
    source_payloads = {
        "paper/main.tex": b"Route-B manuscript\n",
        "paper/result_macros.tex": b"% generated Route-B macros\n",
        "paper/figures/figure3_policy_frontiers_source.csv": b"method,value\nfull,1\n",
        "paper/figures/figure5_systems_source.csv": b"method,value\nfull,2\n",
        "paper/source_data/current/all_learned_policy_operating_curves_v5.csv": (
            b"method,value\nfull,1\n"
        ),
        "paper/source_data/current/figure5_systems_source.csv": (
            b"method,value\nfull,2\n"
        ),
        "paper/source_data/current/table_main_results.csv": (
            b"task,value\nMATH-500,1\n"
        ),
    }
    for relative, payload in source_payloads.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    run_git(repo, "add", ".")
    run_git(repo, "commit", "-m", "fixture")
    source_commit = run_git(repo, "rev-parse", "HEAD")
    tracked_files = run_git(repo, "ls-files").splitlines()

    package = tmp_path / "package"
    manuscript = package / "01_MANUSCRIPT"
    reproducibility = package / "05_REPRODUCIBILITY"
    control = package / "REVISION_CONTROL/REVIEWER_V6"
    delivered_source = reproducibility / "source"
    current_source_data = package / "04_SOURCE_DATA_AND_AUDIT/source_data"
    route_b_v4 = current_source_data / "accepted_numeric_artifacts_v4"
    editable_figures = package / "02_EDITABLE_LATEX_SOURCE/figures"
    for path in (
        manuscript,
        reproducibility,
        control,
        delivered_source,
        current_source_data,
        route_b_v4,
        editable_figures,
    ):
        path.mkdir(parents=True, exist_ok=True)
    main_pdf = manuscript / "MuRAC_Manuscript_REVIEWER_V6.pdf"
    supplement_pdf = manuscript / "MuRAC_Supplement_REVIEWER_V6.pdf"
    main_pdf.write_bytes(b"main pdf")
    supplement_pdf.write_bytes(b"supplement pdf")
    for relative in tracked_files:
        destination = delivered_source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((repo / relative).read_bytes())
    (current_source_data / "all_learned_policy_operating_curves_v5.csv").write_bytes(
        source_payloads[
            "paper/source_data/current/all_learned_policy_operating_curves_v5.csv"
        ]
    )
    (current_source_data / "figure3_policy_frontiers_source.csv").write_bytes(
        source_payloads["paper/figures/figure3_policy_frontiers_source.csv"]
    )
    (current_source_data / "figure5_systems_source.csv").write_bytes(
        source_payloads["paper/figures/figure5_systems_source.csv"]
    )
    (editable_figures / "figure3_policy_frontiers_source.csv").write_bytes(
        source_payloads["paper/figures/figure3_policy_frontiers_source.csv"]
    )
    (editable_figures / "figure5_systems_source.csv").write_bytes(
        source_payloads["paper/figures/figure5_systems_source.csv"]
    )
    (current_source_data / "table_main_results.csv").write_bytes(
        source_payloads["paper/source_data/current/table_main_results.csv"]
    )
    editable = package / "02_EDITABLE_LATEX_SOURCE"
    (editable / "main.tex").write_bytes(source_payloads["paper/main.tex"])
    (editable / "result_macros.tex").write_bytes(
        source_payloads["paper/result_macros.tex"]
    )
    (route_b_v4 / "math_report.json").write_text(
        '{"status":"ok"}\n', encoding="utf-8"
    )
    route_b_snapshot = hash_tree(route_b_v4)
    route_b_tree_sha256 = hash_tree_sha256(route_b_snapshot)

    source_zip = reproducibility / "MuRAC_Source_Reviewer_V6.zip"
    source_bundle = reproducibility / "MuRAC_Source_Reviewer_V6.bundle"
    run_git(repo, "archive", "--format=zip", f"--output={source_zip}", "HEAD")
    run_git(repo, "bundle", "create", str(source_bundle), "--all")
    write_sidecar(source_zip)
    write_sidecar(source_bundle)

    (control / "SCIENTIFIC_COMPLETION_AUDIT_V6.json").write_text(
        json.dumps({"status": "pass", "failure_count": 0}) + "\n",
        encoding="utf-8",
    )
    (control / "SUBMISSION_TREE_SAFETY_AUDIT_V6.json").write_text(
        json.dumps({"status": "pass", "failure_count": 0}) + "\n",
        encoding="utf-8",
    )
    (package / "00_READ_ME_FIRST.md").write_text(
        f"Status: **{FINAL_PACKAGE_STATUS}**\n",
        encoding="utf-8",
    )
    pre_manifest_file_count = sum(path.is_file() for path in package.rglob("*"))
    qa = {
        "status": "pass",
        "source_commit": source_commit,
        "source_tracked_file_count": len(tracked_files),
        "current_source_data_file_count": 4,
        "historical_archives_included": False,
        "gpqa_route": "B_REMOVAL_COMPLETE",
        "route_b_v4_file_count": len(route_b_snapshot),
        "route_b_v4_tree_sha256": route_b_tree_sha256,
        "rr3_zip_sha256": FROZEN_RR3_ZIP_SHA256,
        "rr3_bundle_sha256": FROZEN_RR3_BUNDLE_SHA256,
        "pre_manifest_file_count": pre_manifest_file_count,
        "main_pdf_sha256": sha256(main_pdf),
        "supplement_pdf_sha256": sha256(supplement_pdf),
        "source_archive_hashes": {
            source_zip.name: sha256(source_zip),
            source_bundle.name: sha256(source_bundle),
        },
        "submission_tree_safety": {"status": "pass", "failure_count": 0},
        "incomplete_required_gates": [],
        "scientific_completion_audit": {"status": "pass"},
        "smoke_allow_incomplete_scientific_gates": False,
    }
    (control / "PACKAGE_ASSEMBLY_QA_V6.json").write_text(
        json.dumps(qa) + "\n", encoding="utf-8"
    )
    assert build_manifest(package) == pre_manifest_file_count + 1

    outer_zip = tmp_path / "MuRAC_Submission_Reviewer_V6.zip"
    with zipfile.ZipFile(outer_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package).as_posix())
    write_sidecar(outer_zip)

    # Verification must be byte-stable even when the caller's global Git
    # configuration would otherwise rewrite LF blobs during `git archive`.
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "true")

    report = verify_package(
        outer_zip, outer_zip.with_suffix(outer_zip.suffix + ".sha256")
    )
    assert report["status"] == "pass"
    assert report["source_commit"] == source_commit
    assert report["source_file_count"] == len(tracked_files)
    assert report["current_source_data_file_count"] == 4
    assert report["independent_safety_failure_count"] == 0


def test_verify_current_source_data_rejects_missing_generic_copy(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "04_SOURCE_DATA_AND_AUDIT/source_data"
    source_root.mkdir(parents=True)
    for name in REQUIRED_CURRENT_SOURCE_DATA:
        (source_root / name).write_text("method,value\nfull,1\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        verify_current_source_data(
            tmp_path, {"current_source_data_file_count": len(REQUIRED_CURRENT_SOURCE_DATA)}
        )


def test_verify_sidecar_rejects_wrong_identity(tmp_path: Path) -> None:
    payload = tmp_path / "payload.zip"
    payload.write_bytes(b"payload")
    sidecar = tmp_path / "payload.zip.sha256"
    sidecar.write_text(f"{sha256(payload)}  other.zip\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="identity"):
        verify_sidecar(payload, sidecar)


def test_verify_completion_records_requires_explicit_smoke_mode() -> None:
    qa = {
        "status": "smoke_only",
        "smoke_allow_incomplete_scientific_gates": True,
        "scientific_completion_audit": {"status": "fail"},
    }
    scientific = {"status": "fail", "failure_count": 2}
    assert verify_completion_records(qa, scientific, allow_smoke=True) == "smoke_only"
    with pytest.raises(RuntimeError, match="final verification"):
        verify_completion_records(qa, scientific, allow_smoke=False)


@pytest.mark.parametrize("member", ["..\\escape.txt", "nested//file.txt", "C:/file.txt"])
def test_verify_zip_rejects_unsafe_member(tmp_path: Path, member: str) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(member, "forbidden\n")
    with pytest.raises(ValueError, match="unsafe ZIP member"):
        verify_zip_crc_and_members(archive)


def test_verify_zip_rejects_casefold_duplicate(tmp_path: Path) -> None:
    archive = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("Report.txt", "first\n")
        handle.writestr("report.txt", "second\n")
    with pytest.raises(RuntimeError, match="duplicate ZIP member"):
        verify_zip_crc_and_members(archive)

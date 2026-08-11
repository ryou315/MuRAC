"""Assemble and seal the MuRAC reviewer-driven V6 submission package."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.assemble_submission_package_v5 import (
    MAIN_FIGURES,
    SUPPLEMENT_FIGURES,
    build_manifest,
    copy_editable_paper,
    copy_file,
    incomplete_required_gates,
    replace_directory,
    require_file,
    run_git,
    run_submission_tree_scan,
    safe_extract_zip,
    sha256,
    target_within,
    verify_frozen_rr3_inputs,
    write_json,
    write_text,
)
from scripts.audit_reviewer_v6_scientific_completion import (
    audit as audit_scientific_completion,
)
from scripts.verify_submission_package_v6 import (
    FINAL_PACKAGE_STATUS,
    SMOKE_PACKAGE_STATUS,
    verify_package,
)

ROUTE_B_EXCLUDED_PREFIXES = (
    "paper/legacy/",
    "docs/reviewer_major_v4/",
    "docs/reviewer_major_v5/",
)


def route_b_source_allowed(relative: Path) -> bool:
    """Return whether a tracked path belongs in the history-free Route-B source."""

    posix = relative.as_posix()
    folded = posix.casefold()
    if any(posix.startswith(prefix) for prefix in ROUTE_B_EXCLUDED_PREFIXES):
        return False
    if "gpqa" in folded:
        return False
    if posix == "docs/reviewer_major_v6/INDEPENDENT_REREVIEW_V6_ROUND1.md":
        return False
    return True


def copy_route_b_source(repo: Path, destination: Path) -> int:
    """Copy a history-free tracked snapshot while excluding GPQA-only paths."""

    count = 0
    raw = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    for value in raw.split(b"\0"):
        if not value:
            continue
        relative = Path(value.decode("utf-8"))
        if not route_b_source_allowed(relative):
            continue
        source = repo / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        count += 1
    return count


def _git(cwd: Path, *arguments: str) -> str:
    env = {
        "GIT_AUTHOR_NAME": "MuRAC Route-B Archive",
        "GIT_AUTHOR_EMAIL": "route-b-archive@example.invalid",
        "GIT_COMMITTER_NAME": "MuRAC Route-B Archive",
        "GIT_COMMITTER_EMAIL": "route-b-archive@example.invalid",
        "GIT_AUTHOR_DATE": "2026-08-11T00:00:00Z",
        "GIT_COMMITTER_DATE": "2026-08-11T00:00:00Z",
    }
    import os

    completed = subprocess.run(
        ["git", *arguments],
        cwd=cwd,
        env={**os.environ, **env},
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(arguments)} failed: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return completed.stdout.strip()


def create_git_archives_v6(
    source_root: Path, reproducibility: Path
) -> tuple[dict[str, str], str]:
    """Create a single-commit, history-free Route-B source ZIP and bundle."""

    source_zip = reproducibility / "MuRAC_Source_Reviewer_V6.zip"
    bundle = reproducibility / "MuRAC_Source_Reviewer_V6.bundle"
    with tempfile.TemporaryDirectory(prefix="murac-route-b-source-") as raw_temp:
        worktree = Path(raw_temp) / "source"
        shutil.copytree(source_root, worktree)
        _git(worktree, "init")
        _git(worktree, "add", "--all")
        _git(worktree, "commit", "-m", "MuRAC Route-B submission source")
        source_commit = _git(worktree, "rev-parse", "HEAD")
        _git(worktree, "archive", "--format=zip", f"--output={source_zip}", "HEAD")
        _git(worktree, "bundle", "create", str(bundle), "--all")
    for path in (source_zip, bundle):
        write_text(
            path.with_suffix(path.suffix + ".sha256"),
            f"{sha256(path)}  {path.name}\n",
        )
    return {path.name: sha256(path) for path in (source_zip, bundle)}, source_commit


def copy_current_source_data(repo: Path, audit_root: Path) -> int:
    """Copy reader-facing current source inputs without duplicating ledgers."""

    source_root = repo / "paper/source_data/current"
    destination = audit_root / "source_data"
    destination.mkdir(parents=True, exist_ok=True)
    for source in sorted(source_root.iterdir(), key=lambda path: path.name.lower()):
        if not source.is_file():
            continue
        copy_file(source, destination / source.name)
    figure3_source = repo / "paper/figures/figure3_policy_frontiers_source.csv"
    copy_file(figure3_source, destination / figure3_source.name)
    return sum(path.is_file() for path in destination.iterdir())


def copy_route_b_v4_evidence(rr3_zip: Path, audit_root: Path) -> tuple[int, str]:
    """Copy only non-GPQA v4 numeric evidence from the hash-verified RR3 ZIP."""

    destination = audit_root / "source_data/accepted_numeric_artifacts_v4"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="murac-route-b-rr3-") as raw_temp:
        extracted = Path(raw_temp) / "rr3"
        extracted.mkdir()
        safe_extract_zip(rr3_zip, extracted)
        source = (
            extracted
            / "04_SOURCE_DATA_AND_AUDIT/source_data/accepted_numeric_artifacts_v4"
        )
        if not source.is_dir():
            raise FileNotFoundError("RR3 v4 numeric evidence tree is missing")
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            if "gpqa" in relative.as_posix().casefold():
                continue
            payload = path.read_bytes()
            if b"gpqa" in payload.lower():
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    snapshot = snapshot_tree(destination)
    return len(snapshot), snapshot_sha256(snapshot)


def copy_route_b_baseline_naming_map(rr3_zip: Path, destination: Path) -> str:
    """Retain the six-method naming contract from the hash-verified RR3 ZIP."""

    member = "REVISION_CONTROL/BASELINE_NAMING_MAP.csv"
    with zipfile.ZipFile(rr3_zip) as archive:
        try:
            payload = archive.read(member)
        except KeyError as exc:
            raise FileNotFoundError(f"RR3 naming contract is missing: {member}") from exc
    if b"gpqa" in payload.lower():
        raise RuntimeError("RR3 naming contract unexpectedly contains GPQA content")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return sha256(destination)


def snapshot_tree(root: Path) -> dict[str, str]:
    """Return a path-sorted hash snapshot of an immutable evidence tree."""

    if not root.is_dir():
        raise FileNotFoundError(f"immutable evidence tree is missing: {root}")
    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"immutable evidence tree contains a symlink: {path}")
        if path.is_file():
            snapshot[path.relative_to(root).as_posix()] = sha256(path)
    if not snapshot:
        raise RuntimeError(f"immutable evidence tree is empty: {root}")
    return snapshot


def snapshot_sha256(snapshot: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for relative, value in sorted(snapshot.items()):
        digest.update(f"{value}  {relative}\n".encode())
    return digest.hexdigest()


def write_package_readme_v6(
    root: Path,
    *,
    package_status: str,
    source_commit: str,
    upstream_source_commit: str,
    main_pdf: Path,
    supplement_pdf: Path,
    rr3_zip: Path,
    rr3_bundle: Path,
) -> None:
    content = f"""# MuRAC Neurocomputing reviewer-driven V6 submission package

Package date: {datetime.now(UTC).date().isoformat()}
Target journal: *Neurocomputing*
Article type: **AUTHOR INPUT REQUIRED**
Status: **{package_status}**

The scientific package is sealed from upstream source commit
`{upstream_source_commit}`. Its history-free Route-B source archive has commit
`{source_commit}`. It
reports negative, null, heterogeneous, and retrospective-oracle findings
without claiming general MuRAC superiority. Do not upload until every item in
`06_AUTHOR_INPUT_REQUIRED` has been completed and approved by the authors.

## Current manuscript identity

- Main PDF SHA-256: `{sha256(main_pdf)}`.
- Supplement PDF SHA-256: `{sha256(supplement_pdf)}`.
- Immutable RR3 input ZIP SHA-256: `{sha256(rr3_zip)}`.
- Immutable RR3 source bundle SHA-256: `{sha256(rr3_bundle)}`.

## Directory map

- `01_MANUSCRIPT`: author-attributed PDFs, highlights, and author-gated cover letter.
- `02_EDITABLE_LATEX_SOURCE`: complete editable current LaTeX tree.
- `03_SEPARATE_FIGURE_FILES`: standalone main and supplementary figures.
- `04_SOURCE_DATA_AND_AUDIT`: filtered non-GPQA v4 numeric evidence, current
  figure/table inputs, and accepted V5/V6 reports used by this submission.
- `05_REPRODUCIBILITY`: history-free Route-B source, source ZIP, and single-commit Git bundle.
- `06_AUTHOR_INPUT_REQUIRED`: identity, declaration, DOI, and upload gates.
- `REVISION_CONTROL`: current V6 protocol/validation records and local-only
  historical-archive hash anchors.

## Redistribution boundary

GPQA empirical reports and historical archives, prompt-bearing generations,
hidden-state arrays, base-model weights, credentials, caches, and local
environments are excluded. The package contains text-free derived rows, compact
reports, hashes, and code for recomputing the submitted comparisons. The
archival DOI, licences, and other author metadata remain author-controlled.

Verify every file against `MANIFEST_SHA256.txt` before use.
"""
    write_text(root / "00_READ_ME_FIRST.md", content)


def assemble(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.source_repo.resolve()
    rr3_zip = require_file(args.rr3_zip)
    rr3_bundle = require_file(args.rr3_bundle)
    main_pdf = require_file(args.main_pdf)
    supplement_pdf = require_file(args.supplement_pdf)
    rr3_hashes = verify_frozen_rr3_inputs(rr3_zip, rr3_bundle)
    output_root = args.output_root.resolve()
    outer_zip = args.outer_zip.resolve()
    sidecar = outer_zip.with_suffix(outer_zip.suffix + ".sha256")
    if output_root.exists() or outer_zip.exists() or sidecar.exists():
        raise FileExistsError("output root, outer ZIP, and sidecar must all be absent")
    if run_git(repo, "status", "--porcelain"):
        raise RuntimeError("source repository must be completely clean")

    upstream_source_commit = run_git(repo, "rev-parse", "HEAD")
    scientific_audit = audit_scientific_completion(repo)
    scientific_audit_incomplete = scientific_audit["status"] != "pass"
    if scientific_audit_incomplete and not args.smoke_allow_incomplete_scientific_gates:
        raise RuntimeError(f"V6 scientific completion audit failed: {scientific_audit['failures']}")
    checklist_path = repo / "docs/reviewer_major_v6/SUBMISSION_CHECKLIST_V6.md"
    checklist = incomplete_required_gates(checklist_path.read_text(encoding="utf-8"))
    if checklist and not args.smoke_allow_incomplete_scientific_gates:
        raise RuntimeError(f"submission checklist has incomplete required gates: {checklist}")
    incomplete_scientific_gates = bool(checklist or scientific_audit_incomplete)
    package_status = (
        SMOKE_PACKAGE_STATUS
        if incomplete_scientific_gates
        else FINAL_PACKAGE_STATUS
    )

    output_root.mkdir(parents=True)

    manuscript = replace_directory(output_root, "01_MANUSCRIPT")
    copy_file(main_pdf, manuscript / "MuRAC_Manuscript_REVIEWER_V6.pdf")
    copy_file(supplement_pdf, manuscript / "MuRAC_Supplement_REVIEWER_V6.pdf")
    for name in (
        "highlights.txt",
        "highlights.docx",
        "cover_letter.md",
        "cover_letter.docx",
    ):
        copy_file(repo / "paper" / name, manuscript / name)

    editable = replace_directory(output_root, "02_EDITABLE_LATEX_SOURCE")
    editable_count = copy_editable_paper(repo, editable)

    figures = replace_directory(output_root, "03_SEPARATE_FIGURE_FILES")
    for source, destination in {**MAIN_FIGURES, **SUPPLEMENT_FIGURES}.items():
        copy_file(repo / "paper/figures" / source, figures / destination)

    audit_root = target_within(output_root, "04_SOURCE_DATA_AND_AUDIT")
    audit_root.mkdir(parents=True)
    route_b_v4_file_count, route_b_v4_tree_sha256 = copy_route_b_v4_evidence(
        rr3_zip, audit_root
    )
    current_source_data_count = copy_current_source_data(repo, audit_root)
    reviewer_v5_root = replace_directory(
        output_root, "04_SOURCE_DATA_AND_AUDIT/reviewer_v5"
    )
    shutil.copytree(
        repo / "paper/source_data/current/reviewer_v5",
        reviewer_v5_root / "source_data",
    )
    reviewer_v6_root = replace_directory(
        output_root, "04_SOURCE_DATA_AND_AUDIT/reviewer_v6"
    )
    shutil.copytree(
        repo / "paper/source_data/current/reviewer_v6",
        reviewer_v6_root / "source_data",
    )
    copy_file(repo / "V6_REVISION_MANIFEST.md", audit_root / "V6_REVISION_MANIFEST.md")
    copy_file(
        repo / "FINAL_V6_REVISION_REPORT.md",
        audit_root / "FINAL_V6_REVISION_REPORT.md",
    )

    reproducibility = replace_directory(output_root, "05_REPRODUCIBILITY")
    delivered_source = reproducibility / "source"
    source_count = copy_route_b_source(repo, delivered_source)
    archive_hashes, source_commit = create_git_archives_v6(
        delivered_source, reproducibility
    )

    author_root = replace_directory(output_root, "06_AUTHOR_INPUT_REQUIRED")
    for name in (
        "AUTHOR_INPUT_REQUIRED.md",
        "AUTHOR_CONFIRMATION_FORM.md",
        "FINAL_AUTHOR_ACTION_REQUIRED.md",
        "SUBMISSION_METADATA_TEMPLATE_V6.md",
    ):
        copy_file(repo / name, author_root / name)
    copy_file(repo / "paper/cover_letter.md", author_root / "cover_letter.md")

    revision_control = replace_directory(output_root, "REVISION_CONTROL/REVIEWER_V6")
    shutil.copytree(repo / "docs/reviewer_major_v6", revision_control, dirs_exist_ok=True)
    copy_file(
        repo / "docs/reviewer_major_v6/FIGURE3_ROUTE_B_BUILD_MANIFEST.json",
        output_root / "REVISION_CONTROL/FIGURE3_BUILD_MANIFEST_V5.json",
    )
    baseline_naming_map_sha256 = copy_route_b_baseline_naming_map(
        rr3_zip, output_root / "REVISION_CONTROL/BASELINE_NAMING_MAP.csv"
    )
    write_json(
        revision_control / "SCIENTIFIC_COMPLETION_AUDIT_V6.json",
        scientific_audit,
    )
    for name in (
        "V6_REVISION_MANIFEST.md",
        "FINAL_V6_REVISION_REPORT.md",
        "AUTHOR_INPUT_REQUIRED.md",
        "AUTHOR_CONFIRMATION_FORM.md",
        "FINAL_AUTHOR_ACTION_REQUIRED.md",
        "SUBMISSION_METADATA_TEMPLATE_V6.md",
    ):
        copy_file(repo / name, revision_control / name)
    write_text(
        output_root / "REVISION_CONTROL/LOCAL_HISTORICAL_ARCHIVE_ANCHORS.md",
        "# Local-only historical archive anchors\n\n"
        "The frozen RR3/V5 historical archives were hash-verified as inputs but "
        "are deliberately not redistributed in this Route-B package.\n\n"
        f"- RR3 ZIP SHA-256: `{rr3_hashes['rr3_zip_sha256']}`\n"
        f"- RR3 bundle SHA-256: `{rr3_hashes['rr3_bundle_sha256']}`\n",
    )

    write_package_readme_v6(
        output_root,
        package_status=package_status,
        source_commit=source_commit,
        upstream_source_commit=upstream_source_commit,
        main_pdf=main_pdf,
        supplement_pdf=supplement_pdf,
        rr3_zip=rr3_zip,
        rr3_bundle=rr3_bundle,
    )
    qa_path = revision_control / "PACKAGE_ASSEMBLY_QA_V6.json"
    safety_path = revision_control / "SUBMISSION_TREE_SAFETY_AUDIT_V6.json"
    safety_report = run_submission_tree_scan(repo, output_root, safety_path)
    pre_manifest_files = sum(path.is_file() for path in output_root.rglob("*"))
    qa = {
        "status": "smoke_only" if incomplete_scientific_gates else "pass",
        "assembled_at_utc": datetime.now(UTC).isoformat(),
        "source_commit": source_commit,
        "upstream_source_commit": upstream_source_commit,
        "source_tracked_file_count": source_count,
        "editable_paper_file_count": editable_count,
        "current_source_data_file_count": current_source_data_count,
        "historical_archives_included": False,
        "gpqa_route": "B_REMOVAL_COMPLETE",
        "route_b_v4_file_count": route_b_v4_file_count,
        "route_b_v4_tree_sha256": route_b_v4_tree_sha256,
        "baseline_naming_map_sha256": baseline_naming_map_sha256,
        "pre_manifest_file_count": pre_manifest_files,
        "main_pdf_sha256": sha256(main_pdf),
        "supplement_pdf_sha256": sha256(supplement_pdf),
        **rr3_hashes,
        "source_archive_hashes": archive_hashes,
        "submission_tree_safety": {
            "status": safety_report["status"],
            "file_count": safety_report["file_count"],
            "text_file_count": safety_report["text_file_count"],
            "text_bytes_scanned": safety_report["text_bytes_scanned"],
            "gpqa_json_file_count": safety_report["gpqa_json_file_count"],
            "failure_count": safety_report["failure_count"],
        },
        "incomplete_required_gates": checklist,
        "scientific_completion_audit": {
            "status": scientific_audit["status"],
            "check_count": scientific_audit["check_count"],
            "failure_count": scientific_audit["failure_count"],
            "failures": scientific_audit["failures"],
        },
        "smoke_allow_incomplete_scientific_gates": bool(
            args.smoke_allow_incomplete_scientific_gates
        ),
    }
    write_json(qa_path, qa)
    manifest_entries = build_manifest(output_root)

    outer_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(outer_zip, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        files = sorted(
            (path for path in output_root.rglob("*") if path.is_file()),
            key=lambda path: path.relative_to(output_root).as_posix(),
        )
        for path in files:
            zf.write(path, path.relative_to(output_root).as_posix())
    with zipfile.ZipFile(outer_zip) as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"outer ZIP CRC failure: {bad_member}")
    outer_hash = sha256(outer_zip)
    write_text(sidecar, f"{outer_hash}  {outer_zip.name}\n")
    post_build_verification = verify_package(
        outer_zip,
        sidecar,
        allow_smoke=incomplete_scientific_gates,
    )
    return {
        **qa,
        "manifest_entries": manifest_entries,
        "outer_zip": str(outer_zip),
        "outer_zip_sha256": outer_hash,
        "outer_zip_bytes": outer_zip.stat().st_size,
        "post_build_verification": post_build_verification,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rr3-zip", required=True, type=Path)
    parser.add_argument("--rr3-bundle", required=True, type=Path)
    parser.add_argument("--source-repo", required=True, type=Path)
    parser.add_argument("--main-pdf", required=True, type=Path)
    parser.add_argument("--supplement-pdf", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--outer-zip", required=True, type=Path)
    parser.add_argument(
        "--smoke-allow-incomplete-scientific-gates",
        action="store_true",
        help="Build a clearly marked smoke package despite incomplete non-author gates.",
    )
    args = parser.parse_args()
    print(json.dumps(assemble(args), indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

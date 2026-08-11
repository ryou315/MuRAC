"""Assemble and seal the MuRAC reviewer-driven v5 submission package."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

MAIN_FIGURES = {
    "figure1_method.pdf": "Figure_1.pdf",
    "figure2_checkpoint_dynamics.pdf": "Figure_2.pdf",
    "figure3_policy_frontiers.pdf": "Figure_3.pdf",
    "figure4_mechanism.pdf": "Figure_4.pdf",
    "figure5_systems.pdf": "Figure_5.pdf",
}
SUPPLEMENT_FIGURES = {
    "supplement_curve_murac_open_loop.pdf": "Supplement_Figure_S1_murac_open_loop.pdf",
    "supplement_curve_reforc_shared_forecaster.pdf": (
        "Supplement_Figure_S2_reforc_shared_forecaster.pdf"
    ),
    "supplement_curve_lynx_fixed_probe.pdf": (
        "Supplement_Figure_S3_lynx_fixed_probe.pdf"
    ),
    "supplement_curve_terminator_checkpoint_adaptation.pdf": (
        "Supplement_Figure_S4_terminator_checkpoint_adaptation.pdf"
    ),
    "supplement_curve_conformal_fixed_probe.pdf": (
        "Supplement_Figure_S5_conformal_fixed_probe.pdf"
    ),
    "supplement_curve_learnstop_scalar.pdf": (
        "Supplement_Figure_S6_learnstop_scalar.pdf"
    ),
    "supplement_long_budget_reliability.pdf": (
        "Supplement_Figure_S7_long_budget_reliability.pdf"
    ),
}
STALE_ROOT_RECORDS = (
    "FINAL_DELIVERY_MANIFEST.md",
    "JOURNAL_REQUIREMENTS_SNAPSHOT.md",
    "PACKAGE_QA_REPORT.md",
)
FROZEN_RR3_ZIP_SHA256 = "f5fe0968d8d2604bd6cf7b64bf5f3ed0c5393b38180c21da0cc2d233611f8ed7"
FROZEN_RR3_BUNDLE_SHA256 = "cec5809079a75f11810c6138947e532f60c24c30f2bdda5e2945b88cf76d5ae1"
FROZEN_RR3_V4_FILE_COUNT = 264
FROZEN_RR3_V4_TREE_SHA256 = (
    "a36aa37aa7212e1b9735db1425c1e9a45cd30f9b21c91cd392a812382a986f71"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8", newline="\n")


def write_json(path: Path, value: Any) -> None:
    write_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def run_git(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(arguments)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def require_file(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def verify_frozen_rr3_inputs(
    rr3_zip: Path,
    rr3_bundle: Path,
    *,
    expected_zip_sha256: str = FROZEN_RR3_ZIP_SHA256,
    expected_bundle_sha256: str = FROZEN_RR3_BUNDLE_SHA256,
) -> dict[str, str]:
    """Reject any RR3 baseline that differs from the frozen reviewer input."""

    actual = {
        "rr3_zip_sha256": sha256(rr3_zip),
        "rr3_bundle_sha256": sha256(rr3_bundle),
    }
    expected = {
        "rr3_zip_sha256": expected_zip_sha256.lower(),
        "rr3_bundle_sha256": expected_bundle_sha256.lower(),
    }
    mismatches = [name for name in expected if actual[name] != expected[name]]
    if mismatches:
        raise RuntimeError(f"frozen RR3 input hash mismatch: {mismatches}")
    return actual


def target_within(root: Path, relative: str | Path) -> Path:
    root = root.resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"target escapes package root: {target}")
    return target


def replace_directory(root: Path, relative: str) -> Path:
    target = target_within(root, relative)
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        raise ValueError(f"replacement target is not a directory: {target}")
    target.mkdir(parents=True)
    return target


def safe_extract_zip(archive_path: Path, output_root: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            pure = PurePosixPath(entry.filename)
            if pure.is_absolute() or ".." in pure.parts:
                raise ValueError(f"unsafe ZIP member: {entry.filename}")
            target_within(output_root, Path(*pure.parts))
        archive.extractall(output_root)


def tracked_files(repo: Path) -> list[Path]:
    raw = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    return [Path(value.decode("utf-8")) for value in raw.split(b"\0") if value]


def copy_tracked_source(repo: Path, destination: Path) -> int:
    count = 0
    for relative in tracked_files(repo):
        source = repo / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        count += 1
    return count


def copy_editable_paper(repo: Path, destination: Path) -> int:
    count = 0
    for relative in tracked_files(repo):
        posix = relative.as_posix()
        if not posix.startswith("paper/") or posix.startswith("paper/legacy/"):
            continue
        target_relative = Path(*relative.parts[1:])
        target = destination / target_relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / relative, target)
        count += 1
    return count


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(require_file(source), destination)


def create_git_archives(repo: Path, reproducibility: Path) -> dict[str, str]:
    source_zip = reproducibility / "MuRAC_Source_Reviewer_V5.zip"
    bundle = reproducibility / "MuRAC_Source_Reviewer_V5.bundle"
    run_git(repo, "archive", "--format=zip", f"--output={source_zip}", "HEAD")
    run_git(repo, "bundle", "create", str(bundle), "--all")
    for path in (source_zip, bundle):
        write_text(path.with_suffix(path.suffix + ".sha256"), f"{sha256(path)}  {path.name}\n")
    return {path.name: sha256(path) for path in (source_zip, bundle)}


def build_manifest(root: Path) -> int:
    manifest = root / "MANIFEST_SHA256.txt"
    files = [path for path in root.rglob("*") if path.is_file() and path != manifest]
    lines = [
        f"{sha256(path)}  {path.relative_to(root).as_posix()}"
        for path in sorted(files, key=lambda value: value.relative_to(root).as_posix())
    ]
    write_text(manifest, "\n".join(lines) + "\n")
    for line in lines:
        expected, relative = line.split("  ", maxsplit=1)
        if sha256(root / Path(relative)) != expected:
            raise RuntimeError(f"manifest self-verification failed: {relative}")
    return len(lines)


def run_submission_tree_scan(repo: Path, root: Path, report_path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts/audit_submission_tree_v5.py"),
            "--root",
            str(root),
            "--report",
            str(report_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(f"submission-tree safety scan failed: {result.stdout.strip()}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "pass":
        raise RuntimeError("submission-tree safety report did not pass")
    return report


def write_package_readme(
    root: Path,
    *,
    package_status: str,
    source_commit: str,
    main_pdf: Path,
    supplement_pdf: Path,
    rr3_zip: Path,
    rr3_bundle: Path,
) -> None:
    content = f"""# MuRAC Neurocomputing reviewer-driven v5 submission package

Package date: {datetime.now(UTC).date().isoformat()}  
Target journal: *Neurocomputing*  
Article type: Research Article  
Status: **{package_status}**

The reviewer-driven scientific package is sealed from source commit
`{source_commit}`. It reports null, adverse, and heterogeneous findings without
claiming general MuRAC superiority. Do not upload until every item under
`06_AUTHOR_INPUT_REQUIRED` has been completed and approved by the authors.

## Current manuscript identity

- Main PDF SHA-256: `{sha256(main_pdf)}`.
- Supplement PDF SHA-256: `{sha256(supplement_pdf)}`.
- Immutable RR3 input ZIP SHA-256: `{sha256(rr3_zip)}`.
- Immutable RR3 source bundle SHA-256: `{sha256(rr3_bundle)}`.

## Directory map

- `01_MANUSCRIPT`: anonymous PDFs, highlights, and author-gated cover letter.
- `02_EDITABLE_LATEX_SOURCE`: complete editable current LaTeX tree.
- `03_SEPARATE_FIGURE_FILES`: standalone main and supplementary figures.
- `04_SOURCE_DATA_AND_AUDIT`: retained v4 evidence plus compact v5 reports.
- `05_REPRODUCIBILITY`: final tracked source, source ZIP, and Git bundle.
- `06_AUTHOR_INPUT_REQUIRED`: author and portal completion gate.
- `REVISION_CONTROL`: historical RR3 controls and current v5 QA evidence.

## Redistribution boundary

Raw gated GPQA content, prompt-bearing generations, hidden-state arrays,
base-model weights, credentials, caches, and local environments are excluded.
See `REVISION_CONTROL/REVIEWER_V5/DATA_AND_CODE_AVAILABILITY_V5.md` and
`GPQA_AUTHORIZATION_RESOLUTION_V5.md` for the exact boundary.

Verify every file against `MANIFEST_SHA256.txt` before use.
"""
    write_text(root / "00_READ_ME_FIRST.md", content)


def incomplete_required_gates(checklist: str) -> list[str]:
    """Return unchecked scientific/manuscript/validation gates, excluding author fields."""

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


def assemble(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.source_repo.resolve()
    rr3_zip = require_file(args.rr3_zip)
    rr3_bundle = require_file(args.rr3_bundle)
    main_pdf = require_file(args.main_pdf)
    supplement_pdf = require_file(args.supplement_pdf)
    rr3_hashes = verify_frozen_rr3_inputs(rr3_zip, rr3_bundle)
    output_root = args.output_root.resolve()
    outer_zip = args.outer_zip.resolve()
    if output_root.exists() or outer_zip.exists() or outer_zip.with_suffix(
        outer_zip.suffix + ".sha256"
    ).exists():
        raise FileExistsError("output root, outer ZIP, and sidecar must all be absent")
    if run_git(repo, "status", "--porcelain"):
        raise RuntimeError("source repository must be completely clean")
    source_commit = run_git(repo, "rev-parse", "HEAD")
    checklist_path = repo / "docs/reviewer_major_v5/SUBMISSION_CHECKLIST_V5.md"
    checklist = incomplete_required_gates(checklist_path.read_text(encoding="utf-8"))
    if checklist and not args.smoke_allow_incomplete_scientific_gates:
        raise RuntimeError(f"submission checklist has incomplete required gates: {checklist}")
    package_status = (
        "SMOKE ONLY — REQUIRED SCIENTIFIC GATES INCOMPLETE"
        if checklist
        else "SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED"
    )

    output_root.mkdir(parents=True)
    safe_extract_zip(rr3_zip, output_root)
    old_manifest = output_root / "MANIFEST_SHA256.txt"
    if old_manifest.is_file():
        old_manifest.unlink()

    historical_root = target_within(
        output_root, "REVISION_CONTROL/RR3_BASE_PACKAGE_ROOT_RECORDS"
    )
    historical_root.mkdir(parents=True, exist_ok=True)
    for name in STALE_ROOT_RECORDS:
        stale = output_root / name
        if stale.is_file():
            shutil.move(str(stale), historical_root / name)

    manuscript = replace_directory(output_root, "01_MANUSCRIPT")
    copy_file(main_pdf, manuscript / "MuRAC_Manuscript_REVIEWER_V5.pdf")
    copy_file(supplement_pdf, manuscript / "MuRAC_Supplement_REVIEWER_V5.pdf")
    for name in ("highlights.txt", "highlights.docx", "cover_letter.md", "cover_letter.docx"):
        copy_file(repo / "paper" / name, manuscript / name)

    editable = replace_directory(output_root, "02_EDITABLE_LATEX_SOURCE")
    editable_count = copy_editable_paper(repo, editable)

    figures = replace_directory(output_root, "03_SEPARATE_FIGURE_FILES")
    for source, destination in {**MAIN_FIGURES, **SUPPLEMENT_FIGURES}.items():
        copy_file(repo / "paper/figures" / source, figures / destination)

    v5_audit = target_within(output_root, "04_SOURCE_DATA_AND_AUDIT/reviewer_v5")
    if v5_audit.is_dir():
        shutil.rmtree(v5_audit)
    v5_audit.mkdir(parents=True)
    shutil.copytree(repo / "paper/source_data/current/reviewer_v5", v5_audit / "source_data")
    copy_file(repo / "REVISION_REPORT.md", v5_audit / "REVISION_REPORT.md")

    reproducibility = replace_directory(output_root, "05_REPRODUCIBILITY")
    source_count = copy_tracked_source(repo, reproducibility / "source")
    archive_hashes = create_git_archives(repo, reproducibility)

    author_root = replace_directory(output_root, "06_AUTHOR_INPUT_REQUIRED")
    for name in ("AUTHOR_INPUT_REQUIRED.md", "SUBMISSION_METADATA_TEMPLATE_V5.md"):
        copy_file(repo / name, author_root / name)
    copy_file(repo / "paper/cover_letter.md", author_root / "cover_letter.md")

    v5_control = target_within(output_root, "REVISION_CONTROL/REVIEWER_V5")
    if v5_control.is_dir():
        shutil.rmtree(v5_control)
    shutil.copytree(repo / "docs/reviewer_major_v5", v5_control)
    copy_file(repo / "REVISION_REPORT.md", v5_control / "REVISION_REPORT.md")
    copy_file(repo / "AUTHOR_INPUT_REQUIRED.md", v5_control / "AUTHOR_INPUT_REQUIRED.md")
    copy_file(
        repo / "SUBMISSION_METADATA_TEMPLATE_V5.md",
        v5_control / "SUBMISSION_METADATA_TEMPLATE_V5.md",
    )

    write_package_readme(
        output_root,
        package_status=package_status,
        source_commit=source_commit,
        main_pdf=main_pdf,
        supplement_pdf=supplement_pdf,
        rr3_zip=rr3_zip,
        rr3_bundle=rr3_bundle,
    )
    qa_path = v5_control / "PACKAGE_ASSEMBLY_QA_V5.json"
    safety_report_path = v5_control / "SUBMISSION_TREE_SAFETY_AUDIT_V5.json"
    safety_report = run_submission_tree_scan(repo, output_root, safety_report_path)
    pre_manifest_files = sum(path.is_file() for path in output_root.rglob("*"))
    qa = {
        "status": "smoke_only" if checklist else "pass",
        "assembled_at_utc": datetime.now(UTC).isoformat(),
        "source_commit": source_commit,
        "source_tracked_file_count": source_count,
        "editable_paper_file_count": editable_count,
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
        "smoke_allow_incomplete_scientific_gates": bool(
            args.smoke_allow_incomplete_scientific_gates
        ),
    }
    write_json(qa_path, qa)
    manifest_entries = build_manifest(output_root)

    outer_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(outer_zip, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(
            (value for value in output_root.rglob("*") if value.is_file()),
            key=lambda value: value.relative_to(output_root).as_posix(),
        ):
            zf.write(path, path.relative_to(output_root).as_posix())
    with zipfile.ZipFile(outer_zip) as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"outer ZIP CRC failure: {bad_member}")
    outer_hash = sha256(outer_zip)
    write_text(
        outer_zip.with_suffix(outer_zip.suffix + ".sha256"),
        f"{outer_hash}  {outer_zip.name}\n",
    )
    return {
        **qa,
        "manifest_entries": manifest_entries,
        "outer_zip": str(outer_zip),
        "outer_zip_sha256": outer_hash,
        "outer_zip_bytes": outer_zip.stat().st_size,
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
        help="Build a clearly marked smoke package despite incomplete non-author checklist gates.",
    )
    args = parser.parse_args()
    report = assemble(args)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

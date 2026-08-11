"""Independently verify a sealed MuRAC reviewer-driven V6 submission package."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from scripts.assemble_submission_package_v5 import (
    FROZEN_RR3_BUNDLE_SHA256,
    FROZEN_RR3_ZIP_SHA256,
    safe_extract_zip,
    sha256,
)
from scripts.audit_submission_tree_v5 import audit_tree

FINAL_PACKAGE_STATUS = "SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED"
SMOKE_PACKAGE_STATUS = "SMOKE ONLY - REQUIRED SCIENTIFIC GATES INCOMPLETE"

HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
SOURCE_ZIP = "MuRAC_Source_Reviewer_V6.zip"
SOURCE_BUNDLE = "MuRAC_Source_Reviewer_V6.bundle"
CURRENT_SOURCE_DATA_ROOT = "04_SOURCE_DATA_AND_AUDIT/source_data"
REQUIRED_CURRENT_SOURCE_DATA = {
    "all_learned_policy_operating_curves_v5.csv",
    "figure3_policy_frontiers_source.csv",
    "figure5_systems_source.csv",
}
CURRENT_SOURCE_EQUIVALENCE = {
    f"{CURRENT_SOURCE_DATA_ROOT}/all_learned_policy_operating_curves_v5.csv": (
        f"{CURRENT_SOURCE_DATA_ROOT}/figure3_policy_frontiers_source.csv",
        "02_EDITABLE_LATEX_SOURCE/figures/figure3_policy_frontiers_source.csv",
        "05_REPRODUCIBILITY/source/paper/figures/figure3_policy_frontiers_source.csv",
        "05_REPRODUCIBILITY/source/paper/source_data/current/"
        "all_learned_policy_operating_curves_v5.csv",
    ),
    f"{CURRENT_SOURCE_DATA_ROOT}/figure5_systems_source.csv": (
        "02_EDITABLE_LATEX_SOURCE/figures/figure5_systems_source.csv",
        "05_REPRODUCIBILITY/source/paper/figures/figure5_systems_source.csv",
        "05_REPRODUCIBILITY/source/paper/source_data/current/figure5_systems_source.csv",
    ),
}


def require_file(path: Path) -> Path:
    if path.is_symlink():
        raise FileNotFoundError(path)
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(require_file(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {path}")
    return value


def safe_relative(value: str) -> Path:
    pure = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or pure.is_absolute()
        or pure.as_posix() != value
        or any(
            part in {"", ".", ".."} or ":" in part or "\x00" in part
            for part in pure.parts
        )
    ):
        raise ValueError(f"unsafe relative path: {value!r}")
    return Path(*pure.parts)


def parse_sidecar(path: Path, expected_name: str) -> str:
    lines = require_file(path).read_text(encoding="utf-8").splitlines()
    if len(lines) != 1:
        raise RuntimeError(f"sidecar must contain exactly one line: {path}")
    parts = lines[0].split("  ", maxsplit=1)
    if len(parts) != 2:
        raise RuntimeError(f"malformed SHA-256 sidecar: {path}")
    expected, name = parts
    expected = expected.lower()
    if not HEX_SHA256.fullmatch(expected) or name != expected_name:
        raise RuntimeError(f"invalid SHA-256 sidecar identity: {path}")
    return expected


def verify_sidecar(payload: Path, sidecar: Path) -> str:
    payload = require_file(payload)
    expected = parse_sidecar(sidecar, payload.name)
    actual = sha256(payload)
    if actual != expected:
        raise RuntimeError(f"SHA-256 sidecar mismatch: {payload}")
    return actual


def verify_zip_crc_and_members(path: Path) -> set[str]:
    path = require_file(path)
    with zipfile.ZipFile(path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f"ZIP CRC failure: {path}: {bad_member}")
        names: set[str] = set()
        folded_names: set[str] = set()
        for entry in archive.infolist():
            pure = PurePosixPath(entry.filename)
            canonical = pure.as_posix()
            expected_name = f"{canonical}/" if entry.is_dir() else canonical
            if (
                "\\" in entry.filename
                or pure.is_absolute()
                or entry.filename != expected_name
                or any(
                    part in {"", ".", ".."} or ":" in part or "\x00" in part
                    for part in pure.parts
                )
            ):
                raise ValueError(f"unsafe ZIP member: {entry.filename}")
            folded = canonical.casefold()
            if entry.filename in names or folded in folded_names:
                raise RuntimeError(f"duplicate ZIP member: {entry.filename}")
            names.add(entry.filename)
            folded_names.add(folded)
            file_type = (entry.external_attr >> 16) & 0o170000
            if file_type == 0o120000:
                raise RuntimeError(f"symbolic-link ZIP member: {entry.filename}")
        return {name for name in names if not name.endswith("/")}


def parse_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    folded_paths: set[str] = set()
    lines = require_file(path).read_text(encoding="utf-8").splitlines()
    if not lines or lines != sorted(lines, key=lambda line: line.split("  ", 1)[-1]):
        raise RuntimeError("package manifest is empty or not path-sorted")
    for line in lines:
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2:
            raise RuntimeError(f"malformed manifest line: {line!r}")
        expected, relative = parts
        expected = expected.lower()
        safe_relative(relative)
        if not HEX_SHA256.fullmatch(expected):
            raise RuntimeError(f"invalid manifest SHA-256: {relative}")
        folded = relative.casefold()
        if relative in entries or folded in folded_paths:
            raise RuntimeError(f"duplicate manifest path: {relative}")
        entries[relative] = expected
        folded_paths.add(folded)
    return entries


def verify_manifest(root: Path) -> int:
    manifest = root / "MANIFEST_SHA256.txt"
    entries = parse_manifest(manifest)
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != manifest
    }
    if set(entries) != actual:
        missing = sorted(set(entries) - actual)
        unlisted = sorted(actual - set(entries))
        raise RuntimeError(
            f"manifest file-set mismatch: missing={missing!r}, unlisted={unlisted!r}"
        )
    for relative, expected in entries.items():
        if sha256(root / safe_relative(relative)) != expected:
            raise RuntimeError(f"manifest hash mismatch: {relative}")
    return len(entries)


def tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def compare_trees(left: Path, right: Path, label: str) -> int:
    left_hashes = tree_hashes(left)
    right_hashes = tree_hashes(right)
    if left_hashes != right_hashes:
        left_only = sorted(set(left_hashes) - set(right_hashes))
        right_only = sorted(set(right_hashes) - set(left_hashes))
        changed = sorted(
            path
            for path in set(left_hashes) & set(right_hashes)
            if left_hashes[path] != right_hashes[path]
        )
        raise RuntimeError(
            f"{label} tree mismatch: left_only={left_only!r}, "
            f"right_only={right_only!r}, changed={changed!r}"
        )
    return len(left_hashes)


def run_git(*args: str, cwd: Path | None = None) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"git command failed: git {' '.join(args)}: "
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )
    return completed.stdout


def verify_bundle_and_source(
    bundle: Path,
    source_commit: str,
    delivered_source: Path,
    temporary_root: Path,
) -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise RuntimeError(f"invalid source commit: {source_commit!r}")
    bare = temporary_root / "bundle-check.git"
    run_git("init", "--bare", str(bare))
    run_git("-C", str(bare), "bundle", "verify", str(bundle))
    run_git("-C", str(bare), "bundle", "unbundle", str(bundle))
    run_git("-C", str(bare), "cat-file", "-e", f"{source_commit}^{{commit}}")
    archive = temporary_root / "bundle-source.zip"
    run_git(
        "-c",
        "core.autocrlf=false",
        "-C",
        str(bare),
        "archive",
        "--format=zip",
        f"--output={archive}",
        source_commit,
    )
    verify_zip_crc_and_members(archive)
    extracted = temporary_root / "bundle-source"
    extracted.mkdir()
    safe_extract_zip(archive, extracted)
    return compare_trees(delivered_source, extracted, "Git-bundle source")


def verify_completion_records(
    qa: dict[str, Any], scientific: dict[str, Any], *, allow_smoke: bool
) -> str:
    if allow_smoke:
        valid = (
            qa.get("status") == "smoke_only"
            and qa.get("smoke_allow_incomplete_scientific_gates") is True
            and qa.get("scientific_completion_audit", {}).get("status") == scientific.get(
                "status"
            )
        )
        mode = "smoke_only"
    else:
        valid = (
            qa.get("status") == "pass"
            and qa.get("smoke_allow_incomplete_scientific_gates") is False
            and qa.get("incomplete_required_gates") == []
            and qa.get("scientific_completion_audit", {}).get("status") == "pass"
            and scientific.get("status") == "pass"
            and scientific.get("failure_count") == 0
        )
        mode = "final"
    if not valid:
        raise RuntimeError(f"package completion records are invalid for {mode} verification")
    return mode


def verify_package_readme_status(root: Path, package_mode: str) -> str:
    """Require the root reader-facing status to agree with the sealed mode."""

    readme = require_file(root / "00_READ_ME_FIRST.md").read_text(encoding="utf-8")
    expected = FINAL_PACKAGE_STATUS if package_mode == "final" else SMOKE_PACKAGE_STATUS
    marker = f"Status: **{expected}**"
    if marker not in readme:
        raise RuntimeError("package README status disagrees with verified package mode")
    alternate = SMOKE_PACKAGE_STATUS if package_mode == "final" else FINAL_PACKAGE_STATUS
    if f"Status: **{alternate}**" in readme:
        raise RuntimeError("package README contains conflicting status labels")
    return expected


def verify_frozen_rr3_records(qa: dict[str, Any]) -> dict[str, str]:
    expected = {
        "rr3_zip_sha256": FROZEN_RR3_ZIP_SHA256,
        "rr3_bundle_sha256": FROZEN_RR3_BUNDLE_SHA256,
    }
    if any(qa.get(key) != value for key, value in expected.items()):
        raise RuntimeError("assembly QA does not match the frozen RR3 input hashes")
    return expected


def verify_current_source_data(root: Path, qa: dict[str, Any]) -> int:
    source_root = root / CURRENT_SOURCE_DATA_ROOT
    if not source_root.is_dir():
        raise RuntimeError("current source-data directory is missing")
    names = {path.name for path in source_root.iterdir() if path.is_file()}
    expected_count = qa.get("current_source_data_file_count")
    if not isinstance(expected_count, int) or expected_count != len(names):
        raise RuntimeError("current source-data file count disagrees with assembly QA")
    missing = sorted(REQUIRED_CURRENT_SOURCE_DATA - names)
    if missing:
        raise RuntimeError(f"required current source-data files are missing: {missing!r}")
    for canonical_relative, copy_relatives in CURRENT_SOURCE_EQUIVALENCE.items():
        canonical_hash = sha256(require_file(root / canonical_relative))
        for relative in copy_relatives:
            if sha256(require_file(root / relative)) != canonical_hash:
                raise RuntimeError(
                    f"current source-data copy disagrees with canonical input: {relative}"
                )
    return len(names)


def hash_tree(root: Path) -> dict[str, str]:
    """Return a deterministic file-hash mapping for verifier tests and audits."""

    if not root.is_dir():
        raise RuntimeError(f"tree is missing: {root}")
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def hash_tree_sha256(snapshot: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for relative, value in sorted(snapshot.items()):
        digest.update(f"{value}  {relative}\n".encode())
    return digest.hexdigest()


def verify_route_b_namespace(root: Path, qa: dict[str, Any]) -> None:
    """Reject historical GPQA evidence or full-history source in Route B."""

    if qa.get("historical_archives_included") is not False:
        raise RuntimeError("Route-B QA must declare historical archives excluded")
    if qa.get("gpqa_route") != "B_REMOVAL_COMPLETE":
        raise RuntimeError("Route-B completion marker is missing")
    forbidden_roots = (
        root / "REVISION_CONTROL/REVIEWER_V5_HISTORICAL",
        root / "05_REPRODUCIBILITY/source/paper/legacy",
    )
    if any(path.exists() for path in forbidden_roots):
        raise RuntimeError("Route-B package contains a historical evidence tree")
    forbidden_named = [
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if "gpqa" in path.name.casefold()
    ]
    if forbidden_named:
        raise RuntimeError(f"Route-B package contains GPQA-named paths: {forbidden_named}")
    main_tex = require_file(root / "02_EDITABLE_LATEX_SOURCE/main.tex").read_text(
        encoding="utf-8"
    )
    if "gpqa" in main_tex.casefold():
        raise RuntimeError("Route-B main manuscript still contains GPQA reporting")
    for relative in (
        f"{CURRENT_SOURCE_DATA_ROOT}/all_learned_policy_operating_curves_v5.csv",
        f"{CURRENT_SOURCE_DATA_ROOT}/figure3_policy_frontiers_source.csv",
        f"{CURRENT_SOURCE_DATA_ROOT}/table_main_results.csv",
        "02_EDITABLE_LATEX_SOURCE/result_macros.tex",
    ):
        if "gpqa" in require_file(root / relative).read_text(
            encoding="utf-8-sig"
        ).casefold():
            raise RuntimeError(f"Route-B empirical source still contains GPQA: {relative}")


def verify_route_b_v4(root: Path, qa: dict[str, Any]) -> tuple[int, str]:
    evidence = root / f"{CURRENT_SOURCE_DATA_ROOT}/accepted_numeric_artifacts_v4"
    snapshot = hash_tree(evidence)
    if not snapshot:
        raise RuntimeError("filtered Route-B v4 evidence tree is empty")
    digest = hash_tree_sha256(snapshot)
    if qa.get("route_b_v4_file_count") != len(snapshot):
        raise RuntimeError("Route-B v4 file count disagrees with assembly QA")
    if qa.get("route_b_v4_tree_sha256") != digest:
        raise RuntimeError("Route-B v4 tree hash disagrees with assembly QA")
    for path in evidence.rglob("*"):
        if not path.is_file():
            continue
        if "gpqa" in path.relative_to(evidence).as_posix().casefold():
            raise RuntimeError("Route-B v4 tree contains a GPQA path")
        if b"gpqa" in path.read_bytes().lower():
            raise RuntimeError("Route-B v4 tree contains GPQA material")
    return len(snapshot), digest


def verify_package(
    outer_zip: Path, sidecar: Path, *, allow_smoke: bool = False
) -> dict[str, Any]:
    outer_zip = require_file(outer_zip)
    sidecar = require_file(sidecar)
    outer_sha256 = verify_sidecar(outer_zip, sidecar)
    outer_members = verify_zip_crc_and_members(outer_zip)
    with tempfile.TemporaryDirectory(prefix="murac-v6-package-verify-") as raw_temp:
        temporary_root = Path(raw_temp)
        extracted = temporary_root / "package"
        extracted.mkdir()
        safe_extract_zip(outer_zip, extracted)
        extracted_files = {
            path.relative_to(extracted).as_posix()
            for path in extracted.rglob("*")
            if path.is_file()
        }
        if outer_members != extracted_files:
            raise RuntimeError("outer ZIP member set changed during extraction")
        manifest_entries = verify_manifest(extracted)

        qa = read_json_object(
            extracted
            / "REVISION_CONTROL/REVIEWER_V6/PACKAGE_ASSEMBLY_QA_V6.json"
        )
        scientific = read_json_object(
            extracted
            / "REVISION_CONTROL/REVIEWER_V6/SCIENTIFIC_COMPLETION_AUDIT_V6.json"
        )
        package_mode = verify_completion_records(
            qa, scientific, allow_smoke=allow_smoke
        )
        package_status = verify_package_readme_status(extracted, package_mode)
        rr3_hashes = verify_frozen_rr3_records(qa)
        if manifest_entries != int(qa.get("pre_manifest_file_count", -2)) + 1:
            raise RuntimeError("package manifest count disagrees with assembly QA")

        manuscript = extracted / "01_MANUSCRIPT"
        main_pdf = manuscript / "MuRAC_Manuscript_REVIEWER_V6.pdf"
        supplement_pdf = manuscript / "MuRAC_Supplement_REVIEWER_V6.pdf"
        if sha256(require_file(main_pdf)) != qa.get("main_pdf_sha256"):
            raise RuntimeError("main PDF hash disagrees with assembly QA")
        if sha256(require_file(supplement_pdf)) != qa.get("supplement_pdf_sha256"):
            raise RuntimeError("supplement PDF hash disagrees with assembly QA")

        current_source_data_file_count = verify_current_source_data(extracted, qa)
        verify_route_b_namespace(extracted, qa)
        route_b_v4_file_count, route_b_v4_tree_sha256 = verify_route_b_v4(
            extracted, qa
        )

        reproducibility = extracted / "05_REPRODUCIBILITY"
        source_zip = reproducibility / SOURCE_ZIP
        source_bundle = reproducibility / SOURCE_BUNDLE
        source_zip_sha256 = verify_sidecar(
            source_zip, source_zip.with_suffix(source_zip.suffix + ".sha256")
        )
        source_bundle_sha256 = verify_sidecar(
            source_bundle,
            source_bundle.with_suffix(source_bundle.suffix + ".sha256"),
        )
        expected_archives = qa.get("source_archive_hashes", {})
        if expected_archives != {
            SOURCE_ZIP: source_zip_sha256,
            SOURCE_BUNDLE: source_bundle_sha256,
        }:
            raise RuntimeError("source archive hashes disagree with assembly QA")

        verify_zip_crc_and_members(source_zip)
        source_from_zip = temporary_root / "source-zip"
        source_from_zip.mkdir()
        safe_extract_zip(source_zip, source_from_zip)
        delivered_source = reproducibility / "source"
        source_file_count = compare_trees(
            delivered_source, source_from_zip, "source ZIP"
        )
        if source_file_count != qa.get("source_tracked_file_count"):
            raise RuntimeError("source file count disagrees with assembly QA")
        bundle_file_count = verify_bundle_and_source(
            source_bundle,
            str(qa.get("source_commit", "")),
            delivered_source,
            temporary_root,
        )
        if bundle_file_count != source_file_count:
            raise RuntimeError("Git-bundle and source ZIP file counts disagree")

        safety = audit_tree(extracted)
        if safety.get("status") != "pass" or safety.get("failure_count") != 0:
            raise RuntimeError("independent submission-tree safety audit failed")
        recorded_safety = qa.get("submission_tree_safety", {})
        if (
            recorded_safety.get("status") != "pass"
            or recorded_safety.get("failure_count") != 0
        ):
            raise RuntimeError("recorded submission-tree safety audit is not pass")

        return {
            "status": "pass",
            "package_mode": package_mode,
            "package_status": package_status,
            "outer_zip": str(outer_zip),
            "outer_zip_sha256": outer_sha256,
            "outer_zip_bytes": outer_zip.stat().st_size,
            "outer_zip_file_count": len(outer_members),
            "manifest_entry_count": manifest_entries,
            "source_commit": qa["source_commit"],
            "source_file_count": source_file_count,
            "source_zip_sha256": source_zip_sha256,
            "source_bundle_sha256": source_bundle_sha256,
            **rr3_hashes,
            "current_source_data_file_count": current_source_data_file_count,
            "historical_archives_included": False,
            "gpqa_route": "B_REMOVAL_COMPLETE",
            "route_b_v4_file_count": route_b_v4_file_count,
            "route_b_v4_tree_sha256": route_b_v4_tree_sha256,
            "independent_safety_file_count": safety["file_count"],
            "independent_safety_failure_count": safety["failure_count"],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer-zip", required=True, type=Path)
    parser.add_argument("--sidecar", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    report = verify_package(
        args.outer_zip, args.sidecar, allow_smoke=bool(args.allow_smoke)
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

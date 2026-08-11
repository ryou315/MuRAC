from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from scripts.assemble_submission_package_v5 import (
    build_manifest,
    incomplete_required_gates,
    run_submission_tree_scan,
    safe_extract_zip,
    sha256,
    target_within,
    verify_frozen_rr3_inputs,
)

ROOT = Path(__file__).resolve().parents[1]


def test_safe_extract_zip_accepts_nested_members(tmp_path: Path) -> None:
    archive = tmp_path / "safe.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("nested/evidence.txt", "frozen\n")
    output = tmp_path / "output"
    output.mkdir()
    safe_extract_zip(archive, output)
    assert (output / "nested/evidence.txt").read_text(encoding="utf-8") == "frozen\n"


def test_safe_extract_zip_rejects_parent_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "forbidden\n")
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(ValueError, match="unsafe ZIP member"):
        safe_extract_zip(archive, output)
    assert not (tmp_path / "escape.txt").exists()


def test_target_within_rejects_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes package root"):
        target_within(tmp_path / "package", "../outside")


def test_manifest_is_sorted_and_self_verifying(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested/a.txt").write_text("a\n", encoding="utf-8")
    assert build_manifest(tmp_path) == 2
    lines = (tmp_path / "MANIFEST_SHA256.txt").read_text(encoding="utf-8").splitlines()
    assert lines == [
        f"{sha256(tmp_path / 'b.txt')}  b.txt",
        f"{sha256(tmp_path / 'nested/a.txt')}  nested/a.txt",
    ]


def test_frozen_rr3_hash_gate_accepts_only_exact_inputs(tmp_path: Path) -> None:
    rr3_zip = tmp_path / "rr3.zip"
    rr3_bundle = tmp_path / "rr3.bundle"
    rr3_zip.write_bytes(b"frozen zip")
    rr3_bundle.write_bytes(b"frozen bundle")
    expected_zip = sha256(rr3_zip)
    expected_bundle = sha256(rr3_bundle)
    assert verify_frozen_rr3_inputs(
        rr3_zip,
        rr3_bundle,
        expected_zip_sha256=expected_zip.upper(),
        expected_bundle_sha256=expected_bundle.upper(),
    ) == {
        "rr3_zip_sha256": expected_zip,
        "rr3_bundle_sha256": expected_bundle,
    }
    rr3_zip.write_bytes(b"tampered zip")
    with pytest.raises(RuntimeError, match="rr3_zip_sha256"):
        verify_frozen_rr3_inputs(
            rr3_zip,
            rr3_bundle,
            expected_zip_sha256=expected_zip,
            expected_bundle_sha256=expected_bundle,
        )


def test_incomplete_required_gates_excludes_author_fields() -> None:
    checklist = """## Scientific completion
- [x] Finished experiment.
- [ ] Missing formal report.
## Author-controlled fields
- [ ] Author names.
## Validation and packaging
- [ ] Missing final PDF audit.
"""
    assert incomplete_required_gates(checklist) == [
        "Scientific completion: Missing formal report.",
        "Validation and packaging: Missing final PDF audit.",
    ]


def test_embedded_submission_tree_scan_passes_safe_tree(tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "report.txt").write_text("aggregate evidence\n", encoding="utf-8")
    report_path = tmp_path / "safety.json"
    report = run_submission_tree_scan(ROOT, package, report_path)
    assert report["status"] == "pass"
    assert report["failure_count"] == 0
    assert report_path.is_file()

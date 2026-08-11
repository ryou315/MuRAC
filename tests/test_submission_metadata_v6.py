from __future__ import annotations

from pathlib import Path

import pytest

from scripts.audit_neurocomputing_metadata_v5 import audit
from scripts.build_submission_metadata_v6 import build_metadata


def manuscript_paths() -> tuple[Path, Path]:
    repo = Path(__file__).resolve().parents[1]
    return repo / "paper/main.tex", repo / "paper/highlights.txt"


def test_generated_v6_metadata_is_synchronized_and_author_gated(tmp_path: Path) -> None:
    main, highlights = manuscript_paths()
    value = build_metadata(main, highlights, "in-progress")
    metadata = tmp_path / "metadata.md"
    metadata.write_text(value, encoding="utf-8", newline="\n")

    report = audit(main, highlights, metadata)

    assert report["status"] == "pass"
    assert "SCIENTIFIC REVISION IN PROGRESS — AUTHOR INPUT REQUIRED" in value
    assert "GPQA route: `ROUTE B REMOVAL IMPLEMENTED`" in value
    assert "Public repository URL and immutable release identifier" in value
    assert "Persistent DOI/accession: `[RECOMMENDED IF AVAILABLE" in value
    assert "AI-assisted tools for code review and" in value
    assert "no generative-image model generated or altered" in value
    assert "SE-412 96 Gothenburg, Sweden" in value
    assert "Zhi Ling; Zhuo Chen; Shuhao Liu; Yu Yan; Ziyi Kuang" in value
    assert "0009-0007-7510-8648" in value
    assert "Zhuo Chen (`zhuoc@chalmers.se`)" in value


def test_scientifically_complete_metadata_retains_author_gate() -> None:
    main, highlights = manuscript_paths()

    value = build_metadata(main, highlights, "scientific-complete")

    assert "SCIENTIFIC REVISION COMPLETE — AUTHOR INPUT REQUIRED" in value
    assert "Do not upload until the remaining repository and originality" in value


def test_metadata_builder_rejects_unknown_status() -> None:
    main, highlights = manuscript_paths()

    with pytest.raises(ValueError, match="unsupported V6 metadata status"):
        build_metadata(main, highlights, "portal-ready")

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_reviewer_v5_source_hashes import build_ledger, sha256_file


def test_build_ledger_hashes_every_non_documentation_file(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("documentation\n", encoding="utf-8")
    (tmp_path / "b.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "a.csv").write_text("value\n1\n", encoding="utf-8")
    hashes = build_ledger(tmp_path)
    assert list(hashes) == ["a.csv", "b.json"]
    assert hashes["a.csv"] == sha256_file(tmp_path / "a.csv")
    assert (tmp_path / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() == [
        f"{hashes['a.csv']}  a.csv",
        f"{hashes['b.json']}  b.json",
    ]


def test_build_ledger_rejects_empty_source_directory(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("documentation only\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="empty"):
        build_ledger(tmp_path)

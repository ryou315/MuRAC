from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/audit_neurocomputing_metadata_v5.py"


def command(*, highlights: Path) -> list[str]:
    return [
        sys.executable,
        str(SCRIPT),
        "--main",
        str(ROOT / "paper/main.tex"),
        "--highlights",
        str(highlights),
        "--metadata",
        str(ROOT / "SUBMISSION_METADATA_TEMPLATE_V6.md"),
    ]


def test_current_neurocomputing_metadata_passes() -> None:
    result = subprocess.run(
        command(highlights=ROOT / "paper/highlights.txt"),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"abstract_word_count": 231' in result.stdout
    assert '"status": "pass"' in result.stdout


def test_overlong_highlight_fails(tmp_path: Path) -> None:
    highlights = tmp_path / "highlights.txt"
    original = (ROOT / "paper/highlights.txt").read_text(encoding="utf-8")
    highlights.write_text(original + "x" * 86 + "\n", encoding="utf-8")
    result = subprocess.run(
        command(highlights=highlights),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 1
    assert '"highlight_count_between_3_and_5": false' in result.stdout
    assert '"status": "fail"' in result.stdout

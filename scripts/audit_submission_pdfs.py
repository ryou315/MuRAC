"""Audit submission PDFs for unresolved markers and extraction failures."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from pypdf import PdfReader

PATTERNS = {
    "unresolved cross-reference": re.compile(r"\?\?"),
    "pending marker": re.compile(r"\bpending\b", re.IGNORECASE),
    "placeholder marker": re.compile(r"\bplaceholder\b", re.IGNORECASE),
    "TODO marker": re.compile(r"\bTODO\b"),
    "TBD marker": re.compile(r"\bTBD\b"),
    "Unicode replacement character": re.compile("\N{REPLACEMENT CHARACTER}"),
    "tool reference token": re.compile(r"\b(?:turn|search)\d+", re.IGNORECASE),
}


def audit_pdf(path: Path) -> bool:
    """Print an audit summary and return whether all checks pass."""
    reader = PdfReader(path)
    page_text = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(page_text)
    counts = {label: len(pattern.findall(text)) for label, pattern in PATTERNS.items()}

    print(f"{path}: {len(reader.pages)} pages, {len(text):,} extracted characters")
    for label, count in counts.items():
        print(f"  {label}: {count}")

    empty_pages = [index for index, value in enumerate(page_text, start=1) if not value.strip()]
    print(f"  empty extracted pages: {empty_pages or 'none'}")
    return not any(counts.values()) and not empty_pages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="+", type=Path)
    args = parser.parse_args()
    return 0 if all(audit_pdf(path) for path in args.pdf) else 1


if __name__ == "__main__":
    raise SystemExit(main())

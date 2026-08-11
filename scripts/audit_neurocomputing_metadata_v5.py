"""Audit Neurocomputing title, abstract, keywords, highlights, and metadata sync."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def normalize_text(value: str) -> str:
    """Normalize source wrapping and the small TeX subset used in metadata."""

    value = value.replace(r"\%", "%").replace(r"\\", " ")
    return re.sub(r"\s+", " ", value).strip()


def markdown_section(text: str, heading: str, next_heading: str) -> str:
    pattern = rf"^## {re.escape(heading)}\s*$\s*(.*?)\s*^## {re.escape(next_heading)}\s*$"
    match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError(f"missing metadata section: {heading}")
    return match.group(1).strip()


def extract_title(main: str) -> str:
    match = re.search(r"\\title\{(.*?)\}\s*\\author", main, flags=re.DOTALL)
    if match is None:
        raise ValueError("main manuscript title not found")
    return normalize_text(match.group(1))


def extract_abstract(main: str) -> str:
    match = re.search(
        r"\\begin\{abstract\}\s*(.*?)\s*\\end\{abstract\}", main, flags=re.DOTALL
    )
    if match is None:
        raise ValueError("main manuscript abstract not found")
    return normalize_text(match.group(1))


def extract_keywords(main: str) -> list[str]:
    match = re.search(
        r"\\begin\{keyword\}\s*(.*?)\s*\\end\{keyword\}", main, flags=re.DOTALL
    )
    if match is None:
        raise ValueError("main manuscript keywords not found")
    return [normalize_text(value) for value in re.split(r"\\sep", match.group(1)) if value.strip()]


def word_count(value: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", value))


def numbered_markdown_items(value: str) -> list[str]:
    return [
        normalize_text(match.group(1))
        for line in value.splitlines()
        if (match := re.match(r"^\s*\d+\.\s+(.*?)\s*$", line)) is not None
    ]


def audit(main_path: Path, highlights_path: Path, metadata_path: Path) -> dict[str, Any]:
    main = main_path.read_text(encoding="utf-8")
    metadata = metadata_path.read_text(encoding="utf-8")
    title = extract_title(main)
    abstract = extract_abstract(main)
    keywords = extract_keywords(main)
    highlights = [
        normalize_text(line)
        for line in highlights_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metadata_title = normalize_text(markdown_section(metadata, "Title", "Abstract"))
    metadata_abstract = normalize_text(markdown_section(metadata, "Abstract", "Keywords"))
    metadata_abstract = re.sub(
        r"\s*Abstract word count at this checkpoint:.*$",
        "",
        metadata_abstract,
        flags=re.DOTALL,
    ).strip()
    metadata_keywords = numbered_markdown_items(
        markdown_section(metadata, "Keywords", "Highlights")
    )
    metadata_highlights = numbered_markdown_items(
        markdown_section(metadata, "Highlights", "Authors and affiliations")
    )

    checks = {
        "title_matches_metadata": title == metadata_title,
        "abstract_matches_metadata": abstract == metadata_abstract,
        "abstract_at_most_250_words": word_count(abstract) <= 250,
        "keyword_count_between_1_and_7": 1 <= len(keywords) <= 7,
        "keywords_match_metadata": keywords == metadata_keywords,
        "highlight_count_between_3_and_5": 3 <= len(highlights) <= 5,
        "all_highlights_at_most_85_characters": all(len(value) <= 85 for value in highlights),
        "highlights_match_metadata": highlights == metadata_highlights,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "abstract_word_count": word_count(abstract),
        "keyword_count": len(keywords),
        "highlight_count": len(highlights),
        "highlight_character_counts": [len(value) for value in highlights],
        "title": title,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True, type=Path)
    parser.add_argument("--highlights", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit(args.main, args.highlights, args.metadata)
    encoded = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded, encoding="utf-8", newline="\n")
    print(encoded, end="")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

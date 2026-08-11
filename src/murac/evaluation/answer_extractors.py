"""Deterministic answer extraction without substring judging."""

from __future__ import annotations

import re
from collections.abc import Iterable

_FINAL_PATTERNS = (
    re.compile(r"(?is)(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n]+)"),
    re.compile(r"(?is)\btherefore\b[^\n]*?([^\s.,;]+)\s*[.!]?$"),
)


def _boxed_contents(text: str) -> list[str]:
    results: list[str] = []
    marker = r"\boxed{"
    start = 0
    while (position := text.find(marker, start)) >= 0:
        cursor = position + len(marker)
        depth = 1
        while cursor < len(text) and depth:
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
            cursor += 1
        if depth == 0:
            results.append(text[position + len(marker) : cursor - 1].strip())
        start = max(cursor, position + len(marker))
    return results


def extract_math_answer(text: str) -> str | None:
    boxed = _boxed_contents(text)
    if boxed:
        return boxed[-1]
    for pattern in _FINAL_PATTERNS:
        matches = list(pattern.finditer(text))
        if matches:
            return matches[-1].group(1).strip().rstrip(".。")
    nonempty = [line.strip() for line in text.splitlines() if line.strip()]
    return nonempty[-1].rstrip(".。") if nonempty else None


def extract_boxed_math_answer(text: str) -> str | None:
    """Extract only a balanced boxed answer for strict intervention scoring."""

    boxed = _boxed_contents(text)
    return boxed[-1] if boxed else None


def extract_aime_answer(text: str) -> str | None:
    candidate = extract_math_answer(text)
    if candidate is None:
        return None
    integers = re.findall(r"(?<![\d.])-?\d+(?![\d.])", candidate.replace(",", ""))
    if not integers:
        return None
    value = int(integers[-1])
    return f"{value:03d}" if 0 <= value <= 999 else None


def extract_gpqa_answer(text: str) -> str | None:
    candidate = extract_math_answer(text)
    if candidate is None:
        return None
    explicit = re.findall(r"(?i)(?:option|choice|answer)\s*[:=]?\s*\(?([ABCD])\)?", candidate)
    if explicit:
        return explicit[-1].upper()
    stripped = candidate.strip().upper()
    match = re.fullmatch(r"\(?([ABCD])\)?", stripped)
    return match.group(1) if match else None


def normalize_collection(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(value.strip() for value in values))

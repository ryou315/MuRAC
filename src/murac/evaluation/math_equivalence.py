"""Conservative symbolic equivalence for normalized mathematical answers."""

from __future__ import annotations

import re

import sympy


def normalize_math_text(value: str) -> str:
    text = value.strip()
    text = re.sub(r"^\$|\$$", "", text)
    text = text.replace(r"\,", "").replace(" ", "")
    text = text.replace(r"\%", "%")
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", text)
    if text.endswith("%"):
        text = f"({text[:-1]})/100"
    return text


def math_equivalent(left: str, right: str) -> bool:
    normalized_left = normalize_math_text(left)
    normalized_right = normalize_math_text(right)
    if normalized_left == normalized_right:
        return True
    try:
        difference = sympy.simplify(
            sympy.sympify(normalized_left) - sympy.sympify(normalized_right)
        )
    except (sympy.SympifyError, TypeError, ValueError):
        return False
    return bool(difference == 0)


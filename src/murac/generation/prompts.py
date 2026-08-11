"""Versioned prompts for trajectory generation and forced finalization."""

from __future__ import annotations

REASONING_PROMPT_VERSION = "math-reasoning-v1"
FINALIZATION_PROMPT_VERSION = "forced-finalization-v1"


def math_user_prompt(question: str) -> str:
    return (
        "Solve the following problem carefully. Show your reasoning, then give exactly one "
        "final answer in the form \\boxed{answer}.\n\nProblem:\n"
        f"{question.strip()}"
    )


def gpqa_user_prompt(question: str) -> str:
    return (
        "Answer the following multiple-choice science question. Reason carefully, then give "
        "exactly one final line in the form Answer: X, where X is A, B, C, or D.\n\n"
        f"Question:\n{question.strip()}"
    )


def reasoning_user_prompt(question: str, *, task: str) -> str:
    if task == "math":
        return math_user_prompt(question)
    if task == "gpqa":
        return gpqa_user_prompt(question)
    raise ValueError(f"unknown prompt task: {task!r}")


def forced_finalization_prompt(*, task: str = "math") -> str:
    if task == "math":
        return (
            "Stop extending the reasoning. Based only on the work above, give your best current "
            "answer now. Return exactly one line in the form \\boxed{answer}."
        )
    if task == "gpqa":
        return (
            "Stop extending the reasoning. Based only on the work above, give your best current "
            "choice now. Return exactly one line in the form Answer: X, where X is A, B, C, or D."
        )
    raise ValueError(f"unknown prompt task: {task!r}")


def finalization_assistant_prefix(*, task: str) -> str:
    if task == "math":
        return r"\boxed{"
    if task == "gpqa":
        return ""
    raise ValueError(f"unknown prompt task: {task!r}")

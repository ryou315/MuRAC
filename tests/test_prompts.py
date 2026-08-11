import pytest

from murac.generation.prompts import (
    finalization_assistant_prefix,
    forced_finalization_prompt,
    reasoning_user_prompt,
)


def test_gpqa_prompts_require_one_explicit_choice() -> None:
    prompt = reasoning_user_prompt("Question\n(A) one", task="gpqa")
    finalization = forced_finalization_prompt(task="gpqa")
    assert "Answer: X" in prompt
    assert "A, B, C, or D" in finalization
    assert finalization_assistant_prefix(task="gpqa") == ""


def test_prompt_dispatch_rejects_unknown_task() -> None:
    with pytest.raises(ValueError, match="unknown prompt task"):
        reasoning_user_prompt("question", task="essay")

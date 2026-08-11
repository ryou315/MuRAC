from __future__ import annotations

from typing import Any

import torch

from murac.generation.model_runner import CheckpointModelRunner, GeneratedSequence


class InlineTokenizer:
    def decode(self, values: tuple[int, ...], *, skip_special_tokens: bool) -> str:
        assert values == (20, 21)
        assert skip_special_tokens
        return "sampled reasoning."

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert text == "\n</think>\n\\boxed{"
        assert not add_special_tokens
        return [30, 31]


def test_inline_finalization_preserves_exact_reasoning_token_prefix() -> None:
    runner = CheckpointModelRunner.__new__(CheckpointModelRunner)
    runner._torch = torch
    runner.device = "cpu"
    runner.tokenizer = InlineTokenizer()
    observed: dict[str, Any] = {}

    def chat_ids(messages: list[dict[str, str]], *, enable_thinking: bool) -> Any:
        observed["messages"] = messages
        observed["enable_thinking"] = enable_thinking
        return torch.tensor([[10, 11]], dtype=torch.long)

    def generate(input_ids: Any, **kwargs: Any) -> GeneratedSequence:
        observed["input_ids"] = input_ids.tolist()
        observed["generation"] = kwargs
        return GeneratedSequence((40,), "42}", 1.0, 0, True)

    runner._chat_ids = chat_ids
    runner._generate = generate
    result = runner.finalize_prefix_inline(
        prompt="problem prompt",
        reasoning_prefix_ids=(20, 21),
        seed=7,
        max_new_tokens=32,
    )

    assert observed["messages"] == [{"role": "user", "content": "problem prompt"}]
    assert observed["enable_thinking"] is True
    assert observed["input_ids"] == [[10, 11, 20, 21, 30, 31]]
    assert observed["generation"]["do_sample"] is False
    assert result.text == "\\boxed{42}"

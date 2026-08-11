"""Checkpoint-aware Hugging Face runner used by the M1 reliability pilot."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from murac.generation.prompts import (
    finalization_assistant_prefix,
    forced_finalization_prompt,
    reasoning_user_prompt,
)
from murac.hashing import sha256_text
from murac.reproducibility import seed_everything


@dataclass(frozen=True)
class GeneratedSequence:
    token_ids: tuple[int, ...]
    text: str
    elapsed_ms: float
    peak_memory_bytes: int
    natural_termination: bool
    mean_token_log_probability: float | None = None
    mean_token_entropy: float | None = None


@dataclass(frozen=True)
class ForwardSnapshot:
    hidden_states: tuple[Any, ...]
    logits: Any
    elapsed_ms: float
    peak_memory_bytes: int


class CheckpointModelRunner:
    """A narrow text-only runner; imports heavy dependencies only at construction."""

    def __init__(
        self,
        *,
        model_id: str,
        revision: str,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            PreTrainedTokenizerFast,
        )

        dtype_value = getattr(torch, dtype)
        self._torch = torch
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            local_files_only=local_files_only,
        )
        boundary_probe = "alpha beta\ngamma"
        probe_ids = self.tokenizer.encode(boundary_probe, add_special_tokens=False)
        if self.tokenizer.decode(probe_ids) != boundary_probe:
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                model_id,
                revision=revision,
                local_files_only=local_files_only,
            )
            fallback_ids = self.tokenizer.encode(boundary_probe, add_special_tokens=False)
            if self.tokenizer.decode(fallback_ids) != boundary_probe:
                raise RuntimeError("tokenizer cannot preserve spaces/newlines in round-trip probe")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=dtype_value,
            device_map=device,
            local_files_only=local_files_only,
        )
        self.model.eval()

    def _chat_ids(self, messages: list[dict[str, str]], *, enable_thinking: bool) -> Any:
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return self.tokenizer(rendered, return_tensors="pt").input_ids.to(self.device)

    def _continued_chat_ids(self, messages: list[dict[str, str]], *, enable_thinking: bool) -> Any:
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            continue_final_message=True,
            enable_thinking=enable_thinking,
        )
        return self.tokenizer(rendered, return_tensors="pt").input_ids.to(self.device)

    def _gpqa_choice_token_ids(
        self, messages: list[dict[str, str]], input_ids: Any
    ) -> tuple[int, ...]:
        """Resolve A--D as one-token continuations of the exact chat boundary."""

        if messages[-1] != {"role": "assistant", "content": ""}:
            raise ValueError("GPQA constrained decoding requires an empty assistant prefix")
        token_ids = []
        for label in "ABCD":
            labeled_messages = [
                *messages[:-1],
                {"role": "assistant", "content": label},
            ]
            labeled_ids = self._continued_chat_ids(labeled_messages, enable_thinking=False)
            if labeled_ids.shape[1] != input_ids.shape[1] + 1 or not self._torch.equal(
                labeled_ids[:, :-1], input_ids
            ):
                raise RuntimeError(
                    f"GPQA label {label} is not a one-token continuation of the chat boundary"
                )
            token_id = int(labeled_ids[0, -1])
            if self.tokenizer.decode([token_id], skip_special_tokens=True).strip() != label:
                raise RuntimeError(f"GPQA label token does not round-trip: {label}")
            token_ids.append(token_id)
        if len(set(token_ids)) != 4:
            raise RuntimeError("GPQA labels do not map to four distinct token IDs")
        return tuple(token_ids)

    def generate_reasoning(
        self,
        question: str,
        *,
        seed: int,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        task: str = "math",
    ) -> tuple[str, GeneratedSequence]:
        seed_everything(seed)
        prompt = reasoning_user_prompt(question, task=task)
        input_ids = self._chat_ids([{"role": "user", "content": prompt}], enable_thinking=True)
        return prompt, self._generate(
            input_ids,
            seed=seed,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )

    def finalize_prefix(
        self,
        *,
        prompt: str,
        reasoning_prefix_ids: tuple[int, ...],
        seed: int,
        max_new_tokens: int,
        task: str = "math",
    ) -> GeneratedSequence:
        """Deterministically intervene with a new user turn and request the current answer."""

        prefix_text = self.tokenizer.decode(reasoning_prefix_ids, skip_special_tokens=True)
        assistant_prefix = finalization_assistant_prefix(task=task)
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": prefix_text},
            {"role": "user", "content": forced_finalization_prompt(task=task)},
            {"role": "assistant", "content": assistant_prefix},
        ]
        input_ids = self._continued_chat_ids(messages, enable_thinking=False)
        if task == "gpqa":
            if max_new_tokens != 1:
                raise ValueError("GPQA constrained finalization requires exactly one token")
            generated = self._generate_choice(
                input_ids,
                seed=seed,
                allowed_token_ids=self._gpqa_choice_token_ids(messages, input_ids),
            )
        else:
            generated = self._generate(
                input_ids,
                seed=seed,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                capture_token_statistics=True,
            )
        return GeneratedSequence(
            token_ids=generated.token_ids,
            text=assistant_prefix + generated.text,
            elapsed_ms=generated.elapsed_ms,
            peak_memory_bytes=generated.peak_memory_bytes,
            natural_termination=generated.natural_termination,
            mean_token_log_probability=generated.mean_token_log_probability,
            mean_token_entropy=generated.mean_token_entropy,
        )

    def finalize_prefix_inline(
        self,
        *,
        prompt: str,
        reasoning_prefix_ids: tuple[int, ...],
        seed: int,
        max_new_tokens: int,
        task: str = "math",
    ) -> GeneratedSequence:
        """Greedily answer by closing the same assistant reasoning turn."""

        if task != "math":
            raise ValueError("inline finalization currently supports math only")
        prefix_text = self.tokenizer.decode(reasoning_prefix_ids, skip_special_tokens=True)
        if "</think>" in prefix_text:
            raise ValueError("inline reasoning prefix must end before the thinking stop marker")
        chat_ids = self._chat_ids(
            [{"role": "user", "content": prompt}],
            enable_thinking=True,
        )
        reasoning_ids = self._torch.tensor(
            [list(reasoning_prefix_ids)],
            dtype=chat_ids.dtype,
            device=self.device,
        )
        suffix_ids = self._torch.tensor(
            [
                self.tokenizer.encode(
                    "\n</think>\n\\boxed{",
                    add_special_tokens=False,
                )
            ],
            dtype=chat_ids.dtype,
            device=self.device,
        )
        # Preserve the sampled reasoning tokens exactly. Rendering the partial
        # assistant message through a chat template is not reliable: Qwen3's
        # template may strip the thinking span when ``enable_thinking=False``.
        input_ids = self._torch.cat((chat_ids, reasoning_ids, suffix_ids), dim=1)
        generated = self._generate(
            input_ids,
            seed=seed,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            capture_token_statistics=True,
        )
        return GeneratedSequence(
            token_ids=generated.token_ids,
            text="\\boxed{" + generated.text,
            elapsed_ms=generated.elapsed_ms,
            peak_memory_bytes=generated.peak_memory_bytes,
            natural_termination=generated.natural_termination,
            mean_token_log_probability=generated.mean_token_log_probability,
            mean_token_entropy=generated.mean_token_entropy,
        )

    def continue_reasoning(
        self,
        *,
        prompt: str,
        reasoning_prefix_ids: tuple[int, ...],
        seed: int,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> GeneratedSequence:
        """Resume the exact assistant prefix for a nested future rollout."""

        input_ids = self._chat_ids([{"role": "user", "content": prompt}], enable_thinking=True)
        prefix_tensor = self._torch.tensor(
            [reasoning_prefix_ids], dtype=input_ids.dtype, device=self.device
        )
        resumed_ids = self._torch.cat((input_ids, prefix_tensor), dim=1)
        return self._generate(
            resumed_ids,
            seed=seed,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )

    def continue_reasoning_batch(
        self,
        *,
        prompt: str,
        reasoning_prefix_ids: tuple[int, ...],
        seeds: tuple[int, ...],
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> tuple[GeneratedSequence, ...]:
        """Resume one prefix with a reproducible batch of stochastic continuations."""

        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be non-empty and unique")
        input_ids = self._chat_ids([{"role": "user", "content": prompt}], enable_thinking=True)
        prefix_tensor = self._torch.tensor(
            [reasoning_prefix_ids], dtype=input_ids.dtype, device=self.device
        )
        resumed_ids = self._torch.cat((input_ids, prefix_tensor), dim=1)
        resumed_ids = resumed_ids.expand(len(seeds), -1)
        batch_seed = int(sha256_text(",".join(str(seed) for seed in seeds))[:8], 16)
        return self._generate_batch(
            resumed_ids,
            attention_mask=self._torch.ones_like(resumed_ids),
            seed=batch_seed,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )

    def finalize_prefix_batch(
        self,
        *,
        prompt: str,
        reasoning_prefix_ids: tuple[tuple[int, ...], ...],
        seed: int,
        max_new_tokens: int,
        task: str = "math",
    ) -> tuple[GeneratedSequence, ...]:
        """Finalize several suffix samples together with identical deterministic decoding."""

        if not reasoning_prefix_ids:
            raise ValueError("reasoning_prefix_ids must not be empty")
        if task == "gpqa":
            return tuple(
                self.finalize_prefix(
                    prompt=prompt,
                    reasoning_prefix_ids=prefix,
                    seed=seed,
                    max_new_tokens=max_new_tokens,
                    task=task,
                )
                for prefix in reasoning_prefix_ids
            )
        rendered = []
        assistant_prefix = finalization_assistant_prefix(task=task)
        for prefix in reasoning_prefix_ids:
            prefix_text = self.tokenizer.decode(prefix, skip_special_tokens=True)
            messages = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": prefix_text},
                {"role": "user", "content": forced_finalization_prompt(task=task)},
                {"role": "assistant", "content": assistant_prefix},
            ]
            rendered.append(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    continue_final_message=True,
                    enable_thinking=False,
                )
            )
        encoded = self.tokenizer(rendered, return_tensors="pt", padding=True)
        sequences = self._generate_batch(
            encoded.input_ids.to(self.device),
            attention_mask=encoded.attention_mask.to(self.device),
            seed=seed,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
        )
        return tuple(
            GeneratedSequence(
                token_ids=value.token_ids,
                text=assistant_prefix + value.text,
                elapsed_ms=value.elapsed_ms,
                peak_memory_bytes=value.peak_memory_bytes,
                natural_termination=value.natural_termination,
            )
            for value in sequences
        )

    def forward_checkpoint(
        self,
        *,
        prompt: str,
        reasoning_prefix_ids: tuple[int, ...],
        logits_to_keep: int = 16,
    ) -> ForwardSnapshot:
        """Run one frozen checkpoint forward pass with hidden states and recent logits."""

        if not reasoning_prefix_ids:
            raise ValueError("reasoning_prefix_ids must not be empty")
        input_ids = self._chat_ids([{"role": "user", "content": prompt}], enable_thinking=True)
        prefix_tensor = self._torch.tensor(
            [reasoning_prefix_ids], dtype=input_ids.dtype, device=self.device
        )
        checkpoint_ids = self._torch.cat((input_ids, prefix_tensor), dim=1)
        torch = self._torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model(
                input_ids=checkpoint_ids,
                attention_mask=torch.ones_like(checkpoint_ids),
                output_hidden_states=True,
                use_cache=False,
                logits_to_keep=logits_to_keep,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        return ForwardSnapshot(
            hidden_states=tuple(output.hidden_states),
            logits=output.logits,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            peak_memory_bytes=(
                int(torch.cuda.max_memory_allocated(self.device))
                if torch.cuda.is_available()
                else 0
            ),
        )

    def _generate(
        self,
        input_ids: Any,
        *,
        seed: int,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        capture_token_statistics: bool = False,
    ) -> GeneratedSequence:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        seed_everything(seed)
        torch = self._torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            kwargs.update({"temperature": temperature, "top_p": top_p})
        if capture_token_statistics:
            kwargs.update({"return_dict_in_generate": True, "output_scores": True})
        with torch.inference_mode():
            output = self.model.generate(**kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        sequences = output.sequences if capture_token_statistics else output
        new_ids = sequences[0, input_ids.shape[1] :].tolist()
        natural = bool(new_ids and new_ids[-1] == self.tokenizer.eos_token_id)
        memory = (
            int(torch.cuda.max_memory_allocated(self.device)) if torch.cuda.is_available() else 0
        )
        mean_log_probability = None
        mean_entropy = None
        if capture_token_statistics and output.scores:
            log_probabilities = []
            entropies = []
            for token_id, logits in zip(new_ids, output.scores, strict=True):
                log_probs = torch.log_softmax(logits[0].float(), dim=-1)
                probabilities = torch.exp(log_probs)
                log_probabilities.append(float(log_probs[int(token_id)]))
                entropies.append(float(-(probabilities * log_probs).sum()))
            mean_log_probability = sum(log_probabilities) / len(log_probabilities)
            mean_entropy = sum(entropies) / len(entropies)
        return GeneratedSequence(
            token_ids=tuple(int(value) for value in new_ids),
            text=self.tokenizer.decode(new_ids, skip_special_tokens=True),
            elapsed_ms=elapsed_ms,
            peak_memory_bytes=memory,
            natural_termination=natural,
            mean_token_log_probability=mean_log_probability,
            mean_token_entropy=mean_entropy,
        )

    def _generate_choice(
        self,
        input_ids: Any,
        *,
        seed: int,
        allowed_token_ids: tuple[int, ...],
    ) -> GeneratedSequence:
        """Select one deterministic GPQA label from an explicit token allow-list."""

        if len(allowed_token_ids) != 4 or len(set(allowed_token_ids)) != 4:
            raise ValueError("allowed_token_ids must contain four distinct choices")
        seed_everything(seed)
        torch = self._torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                use_cache=False,
                logits_to_keep=1,
            )
            logits = output.logits[0, -1].float()
            allowed = torch.tensor(allowed_token_ids, device=logits.device)
            selected = int(allowed[torch.argmax(logits[allowed])])
            log_probabilities = torch.log_softmax(logits, dim=-1)
            probabilities = torch.exp(log_probabilities)
            selected_log_probability = float(log_probabilities[selected])
            entropy = float(-(probabilities * log_probabilities).sum())
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        text = self.tokenizer.decode([selected], skip_special_tokens=True).strip()
        if text not in {"A", "B", "C", "D"}:
            raise RuntimeError(f"constrained GPQA token decoded to an invalid label: {text!r}")
        return GeneratedSequence(
            token_ids=(selected,),
            text=text,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
            peak_memory_bytes=(
                int(torch.cuda.max_memory_allocated(self.device))
                if torch.cuda.is_available()
                else 0
            ),
            natural_termination=False,
            mean_token_log_probability=selected_log_probability,
            mean_token_entropy=entropy,
        )

    def _generate_batch(
        self,
        input_ids: Any,
        *,
        attention_mask: Any,
        seed: int,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> tuple[GeneratedSequence, ...]:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        seed_everything(seed)
        torch = self._torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            kwargs.update({"temperature": temperature, "top_p": top_p})
        with torch.inference_mode():
            output = self.model.generate(**kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        memory = (
            int(torch.cuda.max_memory_allocated(self.device)) if torch.cuda.is_available() else 0
        )
        results = []
        for row in output:
            new_ids = [int(value) for value in row[input_ids.shape[1] :].tolist()]
            natural = self.tokenizer.eos_token_id in new_ids
            if natural:
                new_ids = new_ids[: new_ids.index(self.tokenizer.eos_token_id) + 1]
            results.append(
                GeneratedSequence(
                    token_ids=tuple(new_ids),
                    text=self.tokenizer.decode(new_ids, skip_special_tokens=True),
                    elapsed_ms=elapsed_ms,
                    peak_memory_bytes=memory,
                    natural_termination=natural,
                )
            )
        return tuple(results)

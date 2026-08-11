"""Integrated KV-cached serving benchmark for frozen checkpoint policies."""

from __future__ import annotations

import json
import multiprocessing as mp
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

from murac.features.extract import SCALAR_FEATURE_NAMES
from murac.features.scalars import (
    relative_layer_indices,
    repeated_ngram_ratio,
    text_structure_features,
)
from murac.generation.model_runner import CheckpointModelRunner
from murac.hashing import sha256_json, sha256_text
from murac.reproducibility import atomic_write_json, atomic_write_text, git_commit


def causal_budget_scalars(current_tokens: int, maximum_tokens: int) -> tuple[float, float]:
    """Return the two online budget scalars without trajectory-future information."""

    if maximum_tokens <= 0 or not 0 <= current_tokens <= maximum_tokens:
        raise ValueError("current and maximum token counts are inconsistent")
    fraction = current_tokens / maximum_tokens
    return fraction, 1.0 - fraction


def select_benchmark_rows(
    rows: list[dict[str, Any]], *, item_count: int, warmup_count: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select an outcome-blind, one-seed-per-item systems subset."""

    if item_count <= 0 or warmup_count <= 0:
        raise ValueError("item and warmup counts must be positive")
    by_item: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = str(row["item_id"])
        if int(row["seed"]) == 0:
            by_item.setdefault(item_id, row)
    ordered = sorted(
        by_item.values(),
        key=lambda row: sha256_text(f"murac-systems-v1\0{row['item_id']}"),
    )
    required = item_count + warmup_count
    if len(ordered) < required:
        raise RuntimeError(f"systems benchmark requires {required} unique seed-0 items")
    return ordered[:item_count], ordered[item_count:required]


class _EnergySampler:
    def __init__(self, device_index: int, interval_seconds: float) -> None:
        self.device_index = device_index
        self.interval_seconds = interval_seconds
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle: Any | None = None

    def start(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception:
            self._handle = None
            return
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def _sample_loop(self) -> None:
        assert self._handle is not None
        while not self._stop.is_set():
            timestamp = time.perf_counter()
            try:
                watts = float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
                self.samples.append((timestamp, watts))
            except Exception:
                break
            self._stop.wait(self.interval_seconds)

    def stop(self) -> tuple[float | None, int]:
        if self._handle is None:
            return None, 0
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 4))
        try:
            self._pynvml.nvmlShutdown()
        except Exception:
            pass
        if len(self.samples) < 2:
            return None, len(self.samples)
        timestamps = np.asarray([row[0] for row in self.samples], dtype=np.float64)
        watts = np.asarray([row[1] for row in self.samples], dtype=np.float64)
        return float(np.trapezoid(watts, timestamps)), len(self.samples)


def _device_index(device: str) -> int:
    if not device.startswith("cuda:"):
        raise ValueError("integrated systems benchmark requires an explicit CUDA device")
    return int(device.split(":", maxsplit=1)[1])


def _sample_token(
    logits: Any,
    *,
    torch: Any,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> Any:
    if not do_sample:
        return torch.argmax(logits, dim=-1, keepdim=True)
    scaled = logits.float() / temperature
    sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    removed = cumulative > top_p
    removed[..., 1:] = removed[..., :-1].clone()
    removed[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(removed, -torch.inf)
    probabilities = torch.softmax(sorted_logits, dim=-1)
    selected = torch.multinomial(probabilities, num_samples=1)
    return sorted_indices.gather(-1, selected)


def _load_policy_models(config: dict[str, Any], device: str) -> dict[str, dict[str, Any]]:
    import torch
    from safetensors.torch import load_file

    from murac.model.controller import ControllerConfig, MuRACController
    from murac.model.lynx import LYNXConfig, LYNXProbe
    from murac.model.reforc import ReFORCConfig, ReFORCForecaster

    loaded: dict[str, dict[str, Any]] = {}
    for policy in config["policies"]:
        name = str(policy["name"])
        kind = str(policy["kind"])
        entry: dict[str, Any] = {
            **policy,
            "maximum_reasoning_tokens": int(
                policy.get(
                    "maximum_reasoning_tokens",
                    config["maximum_reasoning_tokens"],
                )
            ),
        }
        if kind == "murac":
            report = json.loads(Path(policy["training_report"]).read_text(encoding="utf-8"))
            model = MuRACController(ControllerConfig(**report["controller_config"]))
            model.load_state_dict(load_file(policy["weights"], device=device))
            entry.update(
                {
                    "model": model.to(device).eval(),
                    "normalizer_mean": np.asarray(report["normalizer"]["mean"], np.float32),
                    "normalizer_scale": np.asarray(report["normalizer"]["scale"], np.float32),
                }
            )
        elif kind == "reforc":
            report = json.loads(Path(policy["training_report"]).read_text(encoding="utf-8"))
            model = ReFORCForecaster(ReFORCConfig(**report["model_config"]))
            model.load_state_dict(load_file(policy["weights"], device=device))
            entry["model"] = model.to(device).eval()
        elif kind == "lynx":
            report = json.loads(Path(policy["training_report"]).read_text(encoding="utf-8"))
            model = LYNXProbe(LYNXConfig(**report["model_config"]))
            model.load_state_dict(load_file(policy["weights"], device=device))
            entry["model"] = model.to(device).eval()
        elif kind == "fixed":
            if int(policy["budget"]) <= 0:
                raise ValueError("fixed policy budget must be positive")
        else:
            raise ValueError(f"unknown systems policy kind: {kind}")
        loaded[name] = entry
    if len(loaded) != len(config["policies"]):
        raise ValueError("systems policy names must be unique")
    torch.cuda.synchronize(device)
    return loaded


def _checkpoint_features(
    *,
    runner: CheckpointModelRunner,
    token_ids: list[int],
    layer_windows: list[deque[Any]],
    entropy_window: deque[Any],
    current_logits: Any,
    previous_last: Any | None,
    checkpoint_index: int,
    maximum_tokens: int,
) -> tuple[Any, np.ndarray, Any, float, float]:
    torch = runner._torch
    started = time.perf_counter()
    per_layer = []
    for window in layer_windows:
        stacked = torch.stack(tuple(window))
        per_layer.append(
            torch.stack((stacked[-1], stacked.mean(dim=0), stacked.std(dim=0, unbiased=False)))
        )
    hidden = torch.stack(per_layer)
    deepest_last = layer_windows[-1][-1].float()
    if previous_last is None:
        cosine_drift = 0.0
        l2_drift = 0.0
    else:
        cosine_drift = float(
            1.0 - torch.nn.functional.cosine_similarity(deepest_last, previous_last, dim=0)
        )
        l2_drift = float(
            torch.linalg.vector_norm(deepest_last - previous_last) / np.sqrt(deepest_last.numel())
        )
    probabilities = torch.softmax(current_logits.float(), dim=-1)
    top2 = torch.topk(probabilities, k=2).values
    entropies = torch.stack(tuple(entropy_window)).float()
    decoded = runner.tokenizer.decode(token_ids, skip_special_tokens=True)
    structure = text_structure_features(decoded, len(token_ids))
    normalized, remaining = causal_budget_scalars(len(token_ids), maximum_tokens)
    values = {
        "normalized_reasoning_length": normalized,
        "next_token_entropy": float(entropies[-1]),
        "top1_top2_margin": float(top2[0] - top2[1]),
        "mean_entropy_last16": float(entropies.mean()),
        "entropy_variance_last16": float(entropies.var(unbiased=False)),
        "hidden_cosine_drift": cosine_drift,
        "hidden_l2_drift": l2_drift,
        "repeated_3gram_ratio": repeated_ngram_ratio(token_ids, 3),
        "repeated_4gram_ratio": repeated_ngram_ratio(token_ids, 4),
        **structure,
        "checkpoint_index": float(checkpoint_index),
        "remaining_budget_fraction": remaining,
    }
    torch.cuda.synchronize(runner.device)
    feature_ms = (time.perf_counter() - started) * 1000.0
    transfer_started = time.perf_counter()
    scalar_array = np.asarray([values[name] for name in SCALAR_FEATURE_NAMES], np.float32)
    torch.cuda.synchronize(runner.device)
    transfer_ms = (time.perf_counter() - transfer_started) * 1000.0
    return hidden, scalar_array, deepest_last.detach(), feature_ms, transfer_ms


def _policy_decision(
    policy: dict[str, Any],
    *,
    hidden_history: list[Any],
    scalar_history: list[np.ndarray],
    checkpoint_index: int,
    checkpoint_budgets: list[int],
    actual_tokens: int,
    final: bool,
    state: dict[str, Any],
    device: str,
) -> tuple[bool, float, dict[str, Any]]:
    import torch

    kind = str(policy["kind"])
    if kind == "fixed":
        return final or actual_tokens >= int(policy["budget"]), 0.0, {}
    hidden = torch.stack(hidden_history).unsqueeze(0).to(device=device, dtype=torch.float32)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    metadata: dict[str, Any] = {}
    with torch.inference_mode():
        if kind == "murac":
            raw_scalars = np.stack(scalar_history)
            normalized = (raw_scalars - policy["normalizer_mean"]) / policy["normalizer_scale"]
            scalars = torch.from_numpy(normalized).unsqueeze(0).to(device)
            mask = torch.ones((1, len(hidden_history)), dtype=torch.bool, device=device)
            outputs = policy["model"](hidden, scalars, checkpoint_mask=mask)
            values = outputs["action_values"][0, -1]
            stop_value = float(values[0])
            continue_value = float(values[1]) if not final else -float("inf")
            margin = float(policy["stop_margin"])
            stop = final or stop_value >= continue_value + margin
            metadata = {
                "stop_value": stop_value,
                "continue_value": None if final else continue_value,
                "continue_value_defined": not final,
                "continue_value_undefined_reason": (
                    "no_continuation_action_available" if final else None
                ),
            }
        elif kind == "lynx":
            score = float(torch.sigmoid(policy["model"](hidden)[0, -1]))
            stop = final or score >= float(policy["threshold"])
            metadata = {"score": score}
        elif kind == "reforc":
            forecast = policy["model"](hidden)["mean"][0, -1]
            current = float(forecast[checkpoint_index])
            best_reward = max(float(state.get("best_reward", 0.0)), current)
            state["best_reward"] = best_reward
            future = np.arange(checkpoint_index + 1, len(checkpoint_budgets))
            if final or not len(future):
                stop = True
                max_gittins = -float("inf")
            else:
                probabilities = np.clip(forecast[future].detach().cpu().numpy(), 1e-8, 1.0)
                budgets = np.asarray(checkpoint_budgets, np.float64)
                costs = (budgets[future] - actual_tokens) / float(
                    policy["maximum_reasoning_tokens"]
                )
                gittins = 1.0 - float(policy["lambda_cost"]) * costs / probabilities
                max_gittins = float(np.max(gittins))
                stop = max_gittins <= best_reward
            gittins_defined = not (final or not len(future))
            metadata = {
                "best_reward": best_reward,
                "max_gittins": max_gittins if gittins_defined else None,
                "max_gittins_defined": gittins_defined,
                "max_gittins_undefined_reason": (
                    None if gittins_defined else "no_continuation_action_available"
                ),
            }
        else:
            raise ValueError(f"unknown policy kind: {kind}")
    torch.cuda.synchronize(device)
    return stop, (time.perf_counter() - started) * 1000.0, metadata


def _finalize_online(
    runner: CheckpointModelRunner,
    *,
    prompt: str,
    reasoning_prefix_ids: tuple[int, ...],
    seed: int,
    maximum_tokens: int,
) -> tuple[int, str, float]:
    from murac.generation.prompts import forced_finalization_prompt
    from murac.reproducibility import seed_everything

    torch = runner._torch
    prefix_text = runner.tokenizer.decode(reasoning_prefix_ids, skip_special_tokens=True)
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": prefix_text},
        {"role": "user", "content": forced_finalization_prompt()},
        {"role": "assistant", "content": r"\boxed{"},
    ]
    input_ids = runner._continued_chat_ids(messages, enable_thinking=False)
    seed_everything(seed)
    torch.cuda.synchronize(runner.device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = runner.model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=maximum_tokens,
            do_sample=False,
            pad_token_id=runner.tokenizer.eos_token_id,
        )
    torch.cuda.synchronize(runner.device)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    new_ids = [int(value) for value in output[0, input_ids.shape[1] :].tolist()]
    if runner.tokenizer.eos_token_id in new_ids:
        new_ids = new_ids[: new_ids.index(runner.tokenizer.eos_token_id) + 1]
    text = r"\boxed{" + runner.tokenizer.decode(new_ids, skip_special_tokens=True)
    return len(new_ids), sha256_text(text), elapsed_ms


def _run_request(
    runner: CheckpointModelRunner,
    policy: dict[str, Any],
    row: dict[str, Any],
    *,
    config: dict[str, Any],
    replica: int,
) -> dict[str, Any]:
    from murac.reproducibility import seed_everything

    torch = runner._torch
    device = runner.device
    device_index = _device_index(device)
    checkpoints = [int(value) for value in config["checkpoints"]]
    maximum_tokens = int(config["maximum_reasoning_tokens"])
    sampling = config["sampling"]
    capture_hidden = str(policy["kind"]) != "fixed"
    seed = int(sampling["seed"])
    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    energy = _EnergySampler(device_index, float(config["energy_sample_interval_seconds"]))
    energy.start()
    request_started_ns = time.time_ns()
    total_started = time.perf_counter()

    prompt = str(row["prompt"])
    prompt_ids = runner._chat_ids([{"role": "user", "content": prompt}], enable_thinking=True)
    torch.cuda.synchronize(device)
    prefill_started = time.perf_counter()
    with torch.inference_mode():
        output = runner.model(
            input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            output_hidden_states=False,
            use_cache=True,
        )
    torch.cuda.synchronize(device)
    prefill_ms = (time.perf_counter() - prefill_started) * 1000.0
    past = output.past_key_values
    current_logits = output.logits[0, -1]
    del output

    layer_indices = relative_layer_indices(int(runner.model.config.num_hidden_layers))
    layer_windows: list[deque[Any]] = [deque(maxlen=32) for _ in layer_indices]
    entropy_window: deque[Any] = deque(maxlen=16)
    token_ids: list[int] = []
    hidden_history: list[Any] = []
    scalar_history: list[np.ndarray] = []
    previous_last: Any | None = None
    decode_ms = 0.0
    feature_ms = 0.0
    transfer_ms = 0.0
    controller_ms = 0.0
    prefix_hashes: dict[str, str] = {}
    decisions: list[dict[str, Any]] = []
    natural = False
    policy_state: dict[str, Any] = {}
    stop_index = len(checkpoints) - 1

    for checkpoint_index, target in enumerate(checkpoints):
        while len(token_ids) < target and len(token_ids) < maximum_tokens:
            token_started = time.perf_counter()
            sampled = _sample_token(
                current_logits,
                torch=torch,
                do_sample=bool(sampling["do_sample"]),
                temperature=float(sampling["temperature"]),
                top_p=float(sampling["top_p"]),
            )
            token_id = int(sampled.item())
            token_ids.append(token_id)
            with torch.inference_mode():
                output = runner.model(
                    input_ids=sampled.reshape(1, 1),
                    attention_mask=None,
                    past_key_values=past,
                    output_hidden_states=capture_hidden,
                    use_cache=True,
                )
            past = output.past_key_values
            current_logits = output.logits[0, -1]
            probabilities = torch.softmax(current_logits.float(), dim=-1)
            entropy_window.append(
                -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum()
            )
            if capture_hidden:
                assert output.hidden_states is not None
                for window, layer_index in zip(layer_windows, layer_indices, strict=True):
                    window.append(output.hidden_states[layer_index + 1][0, -1].detach())
            torch.cuda.synchronize(device)
            decode_ms += (time.perf_counter() - token_started) * 1000.0
            del output, probabilities
            if token_id == runner.tokenizer.eos_token_id:
                natural = True
                break

        prefix_hashes[str(len(token_ids))] = sha256_json(token_ids)
        final = (
            natural or len(token_ids) >= maximum_tokens or checkpoint_index == len(checkpoints) - 1
        )
        if capture_hidden:
            hidden, scalars, previous_last, current_feature_ms, current_transfer_ms = (
                _checkpoint_features(
                    runner=runner,
                    token_ids=token_ids,
                    layer_windows=layer_windows,
                    entropy_window=entropy_window,
                    current_logits=current_logits,
                    previous_last=previous_last,
                    checkpoint_index=checkpoint_index,
                    maximum_tokens=maximum_tokens,
                )
            )
            hidden_history.append(hidden)
            scalar_history.append(scalars)
            feature_ms += current_feature_ms
            transfer_ms += current_transfer_ms
        stop, decision_ms, metadata = _policy_decision(
            policy,
            hidden_history=hidden_history,
            scalar_history=scalar_history,
            checkpoint_index=checkpoint_index,
            checkpoint_budgets=checkpoints,
            actual_tokens=len(token_ids),
            final=final,
            state=policy_state,
            device=device,
        )
        controller_ms += decision_ms
        decisions.append(
            {
                "checkpoint_index": checkpoint_index,
                "reasoning_tokens": len(token_ids),
                "stop": stop,
                **metadata,
            }
        )
        if stop:
            stop_index = checkpoint_index
            break

    answer_tokens, answer_hash, finalization_ms = _finalize_online(
        runner,
        prompt=prompt,
        reasoning_prefix_ids=tuple(token_ids),
        seed=int(config["finalization_seed"]),
        maximum_tokens=int(config["maximum_finalization_tokens"]),
    )
    torch.cuda.synchronize(device)
    service_ms = (time.perf_counter() - total_started) * 1000.0
    request_ended_ns = time.time_ns()
    energy_joules, power_samples = energy.stop()
    peak_memory_bytes = int(torch.cuda.max_memory_allocated(device))
    llm_ms = prefill_ms + decode_ms + finalization_ms
    synchronization_ms = max(
        0.0,
        service_ms - llm_ms - feature_ms - transfer_ms - controller_ms,
    )
    return {
        "item_id": str(row["item_id"]),
        "model_id": runner.model_id,
        "model_revision": runner.revision,
        "policy": str(policy["name"]),
        "policy_kind": str(policy["kind"]),
        "replica": replica,
        "device": device,
        "request_started_ns": request_started_ns,
        "request_ended_ns": request_ended_ns,
        "prompt_tokens": int(prompt_ids.shape[1]),
        "reasoning_tokens": len(token_ids),
        "answer_tokens": answer_tokens,
        "total_tokens": len(token_ids) + answer_tokens,
        "stop_index": stop_index,
        "natural_termination": natural,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "finalization_ms": finalization_ms,
        "llm_ms": llm_ms,
        "feature_ms": feature_ms,
        "host_transfer_ms": transfer_ms,
        "controller_ms": controller_ms,
        "synchronization_and_cache_ms": synchronization_ms,
        "queue_ms": 0.0,
        "service_ms": service_ms,
        "end_to_end_ms": service_ms,
        "peak_memory_bytes": peak_memory_bytes,
        "energy_joules": energy_joules,
        "power_sample_count": power_samples,
        "cache_preserved": True,
        "cache_rebuild_count": 0,
        "answer_hash": answer_hash,
        "reasoning_hash": sha256_json(token_ids),
        "prefix_hashes": prefix_hashes,
        "decisions": decisions,
    }


def _worker(
    config: dict[str, Any],
    replica: int,
    rows: list[dict[str, Any]],
    warmups: list[dict[str, Any]],
    barrier: Any,
) -> None:
    device = str(config["devices"][replica])
    model_config = config["model"]
    runner = CheckpointModelRunner(
        model_id=str(model_config["id"]),
        revision=str(model_config["revision"]),
        device=device,
        dtype=str(model_config.get("dtype", "bfloat16")),
        local_files_only=bool(model_config.get("local_files_only", False)),
    )
    policies = _load_policy_models(config, device)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for policy_config in config["policies"]:
        policy = policies[str(policy_config["name"])]
        for warmup in warmups:
            _run_request(runner, policy, warmup, config=config, replica=replica)
        barrier.wait()
        for row in rows:
            results.append(_run_request(runner, policy, row, config=config, replica=replica))
        barrier.wait()
    atomic_write_text(
        output_dir / f"requests-replica-{replica}.jsonl",
        "".join(
            json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in results
        ),
    )


def _bootstrap_interval(values: np.ndarray, statistic: str) -> dict[str, float]:
    if not len(values):
        raise ValueError("cannot bootstrap an empty metric")
    rng = np.random.default_rng(20260804)
    indices = rng.integers(0, len(values), size=(10_000, len(values)))
    samples = values[indices]
    if statistic == "mean":
        estimates = samples.mean(axis=1)
        estimate = float(values.mean())
    else:
        quantile = float(statistic.removeprefix("p")) / 100.0
        estimates = np.quantile(samples, quantile, axis=1)
        estimate = float(np.quantile(values, quantile))
    return {
        "estimate": estimate,
        "lower": float(np.quantile(estimates, 0.025)),
        "upper": float(np.quantile(estimates, 0.975)),
    }


def validate_common_prefixes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["item_id"])].append(row)
    comparisons = 0
    for item_rows in grouped.values():
        hashes: dict[str, set[str]] = defaultdict(set)
        for row in item_rows:
            for budget, value in row["prefix_hashes"].items():
                hashes[str(budget)].add(str(value))
        for values in hashes.values():
            if len(values) > 1:
                raise RuntimeError("policies produced different common prefixes for one item")
            if len(item_rows) > 1:
                comparisons += 1
    return {"status": "ok", "item_count": len(grouped), "checkpoint_groups": comparisons}


def summarize_system_rows(rows: list[dict[str, Any]], *, replicas: int) -> dict[str, Any]:
    if not rows:
        raise ValueError("systems benchmark contains no request rows")
    methods: dict[str, Any] = {}
    for policy in sorted({str(row["policy"]) for row in rows}):
        selected = [row for row in rows if row["policy"] == policy]
        latency = np.asarray([row["end_to_end_ms"] for row in selected], np.float64)
        energy = np.asarray(
            [row["energy_joules"] for row in selected if row["energy_joules"] is not None],
            np.float64,
        )
        elapsed_seconds = (
            max(row["request_ended_ns"] for row in selected)
            - min(row["request_started_ns"] for row in selected)
        ) / 1e9
        methods[policy] = {
            "requests": len(selected),
            "replicas": replicas,
            "mean_end_to_end_ms": _bootstrap_interval(latency, "mean"),
            "p50_end_to_end_ms": _bootstrap_interval(latency, "p50"),
            "p95_end_to_end_ms": _bootstrap_interval(latency, "p95"),
            "p99_end_to_end_ms": _bootstrap_interval(latency, "p99"),
            "throughput_requests_per_second": len(selected) / elapsed_seconds,
            "mean_total_tokens": float(np.mean([row["total_tokens"] for row in selected])),
            "mean_reasoning_tokens": float(np.mean([row["reasoning_tokens"] for row in selected])),
            "mean_energy_joules": (
                _bootstrap_interval(energy, "mean") if len(energy) == len(selected) else None
            ),
            "peak_memory_bytes": int(max(row["peak_memory_bytes"] for row in selected)),
            "component_mean_ms": {
                name: float(np.mean([row[name] for row in selected]))
                for name in (
                    "prefill_ms",
                    "decode_ms",
                    "finalization_ms",
                    "feature_ms",
                    "host_transfer_ms",
                    "controller_ms",
                    "synchronization_and_cache_ms",
                    "queue_ms",
                )
            },
        }
    return {
        "status": "ok",
        "request_count": len(rows),
        "replicas": replicas,
        "common_prefix_audit": validate_common_prefixes(rows),
        "cache_audit": {
            "all_requests_preserved_cache": all(row["cache_preserved"] for row in rows),
            "maximum_rebuild_count": max(row["cache_rebuild_count"] for row in rows),
        },
        "methods": methods,
    }


def benchmark_serving(config: dict[str, Any]) -> dict[str, Any]:
    """Run one frozen batch-1 or replica-concurrent integrated benchmark."""

    replicas = int(config["replicas"])
    devices = [str(value) for value in config["devices"]]
    if replicas <= 0 or len(devices) != replicas or len(set(devices)) != replicas:
        raise ValueError("replicas require the same number of unique CUDA devices")
    if int(config["maximum_reasoning_tokens"]) != int(config["checkpoints"][-1]):
        raise ValueError("final checkpoint must equal maximum reasoning tokens")
    source_rows = [
        json.loads(line)
        for line in Path(config["trajectory_records"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows, warmups = select_benchmark_rows(
        source_rows,
        item_count=int(config["item_count"]),
        warmup_count=int(config["warmup_item_count"]),
    )
    assignments = [rows[index::replicas] for index in range(replicas)]
    context = mp.get_context("spawn")
    barrier = context.Barrier(replicas)
    processes = [
        context.Process(
            target=_worker,
            args=(config, replica, assignments[replica], warmups, barrier),
        )
        for replica in range(replicas)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failures = [process.exitcode for process in processes if process.exitcode != 0]
    if failures:
        raise RuntimeError(f"systems benchmark worker failures: {failures}")

    output_dir = Path(config["output_dir"])
    request_rows = []
    for replica in range(replicas):
        request_rows.extend(
            json.loads(line)
            for line in (output_dir / f"requests-replica-{replica}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
    atomic_write_text(
        output_dir / "request_rows.jsonl",
        "".join(
            json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
            for row in request_rows
        ),
    )
    summary = summarize_system_rows(request_rows, replicas=replicas)
    report = {
        **summary,
        "run_id": str(config["run_id"]),
        "code_commit": git_commit(),
        "config_hash": sha256_json(config),
        "model": config["model"],
        "devices": devices,
        "item_ids": [str(row["item_id"]) for row in rows],
        "warmup_item_ids": [str(row["item_id"]) for row in warmups],
        "energy_sample_interval_seconds": float(config["energy_sample_interval_seconds"]),
        "concurrency_definition": "one persistent model replica per listed GPU",
    }
    atomic_write_json(output_dir / "systems_report.json", report)
    return report

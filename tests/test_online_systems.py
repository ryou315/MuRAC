from __future__ import annotations

import pytest

from murac.inference.online import (
    causal_budget_scalars,
    select_benchmark_rows,
    summarize_system_rows,
    validate_common_prefixes,
)


def test_causal_budget_scalars_use_configured_maximum() -> None:
    assert causal_budget_scalars(256, 1024) == (0.25, 0.75)
    with pytest.raises(ValueError):
        causal_budget_scalars(1025, 1024)


def test_system_subset_is_seed_zero_unique_and_outcome_blind() -> None:
    rows = [
        {"item_id": f"item-{index}", "seed": seed, "correct": bool(index % 2)}
        for index in range(8)
        for seed in (0, 1)
    ]
    measured, warmup = select_benchmark_rows(rows, item_count=4, warmup_count=2)
    selected = [*measured, *warmup]
    assert len({row["item_id"] for row in selected}) == 6
    assert {row["seed"] for row in selected} == {0}


def _systems_row(item: str, policy: str, start: int, latency: float) -> dict:
    return {
        "item_id": item,
        "policy": policy,
        "end_to_end_ms": latency,
        "energy_joules": latency / 10,
        "request_started_ns": start,
        "request_ended_ns": start + int(latency * 1e6),
        "total_tokens": 100,
        "reasoning_tokens": 96,
        "peak_memory_bytes": 123,
        "prefill_ms": 1.0,
        "decode_ms": latency - 5.0,
        "finalization_ms": 1.0,
        "feature_ms": 1.0,
        "host_transfer_ms": 0.0,
        "controller_ms": 1.0,
        "synchronization_and_cache_ms": 1.0,
        "queue_ms": 0.0,
        "cache_preserved": True,
        "cache_rebuild_count": 0,
        "prefix_hashes": {"128": f"hash-{item}"},
    }


def test_system_summary_and_common_prefix_audit() -> None:
    rows = [
        _systems_row(item, policy, index * 1_000_000_000, 100.0 + index)
        for index, item in enumerate(("a", "b"))
        for policy in ("murac", "fixed-512")
    ]
    report = summarize_system_rows(rows, replicas=1)
    assert report["status"] == "ok"
    assert report["cache_audit"]["maximum_rebuild_count"] == 0
    assert report["methods"]["murac"]["requests"] == 2


def test_common_prefix_mismatch_fails_closed() -> None:
    rows = [
        _systems_row("a", "murac", 0, 100.0),
        _systems_row("a", "fixed-512", 1, 100.0),
    ]
    rows[1]["prefix_hashes"]["128"] = "different"
    with pytest.raises(RuntimeError, match="different common prefixes"):
        validate_common_prefixes(rows)

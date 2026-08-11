"""Aggregation of complete online cost ledgers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from murac.schemas import CostLedger


def aggregate_costs(rows: Iterable[CostLedger]) -> dict[str, float]:
    records = list(rows)
    if not records:
        raise ValueError("at least one cost ledger is required")
    latencies = np.asarray([row.end_to_end_ms for row in records], dtype=float)
    return {
        "requests": float(len(records)),
        "mean_total_tokens": float(np.mean([row.total_tokens for row in records])),
        "mean_service_ms": float(np.mean([row.service_ms for row in records])),
        "p50_end_to_end_ms": float(np.quantile(latencies, 0.50)),
        "p90_end_to_end_ms": float(np.quantile(latencies, 0.90)),
        "p95_end_to_end_ms": float(np.quantile(latencies, 0.95)),
        "p99_end_to_end_ms": float(np.quantile(latencies, 0.99)),
        "peak_memory_bytes": float(max(row.peak_memory_bytes for row in records)),
    }


"""Deterministic manifests for source datasets and derived records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from murac.hashing import sha256_json


def build_manifest(
    rows: Iterable[Mapping[str, Any]],
    *,
    dataset: str,
    revision: str,
) -> dict[str, Any]:
    normalized = sorted((dict(row) for row in rows), key=lambda row: str(row["item_id"]))
    ids = [str(row["item_id"]) for row in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("manifest contains duplicate item_id values")
    payload = {"dataset": dataset, "revision": revision, "items": normalized}
    return {**payload, "manifest_hash": sha256_json(payload)}


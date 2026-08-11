"""Stable item-level splits; trajectories from one item can never cross splits."""

from __future__ import annotations

from collections.abc import Iterable

from murac.hashing import sha256_text
from murac.schemas import SplitName


def stable_split(
    item_id: str,
    *,
    namespace: str,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> SplitName:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 <= validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1")
    digest = sha256_text(f"{namespace}\0{item_id}")
    unit = int(digest[:16], 16) / float(16**16)
    if unit < train_ratio:
        return SplitName.TRAIN
    if unit < train_ratio + validation_ratio:
        return SplitName.VALIDATION
    return SplitName.INTERNAL_TEST


def assert_group_disjoint(rows: Iterable[tuple[str, SplitName]]) -> None:
    observed: dict[str, SplitName] = {}
    for item_id, split in rows:
        previous = observed.setdefault(item_id, split)
        if previous != split:
            raise ValueError(f"item_id {item_id!r} appears in both {previous} and {split}")


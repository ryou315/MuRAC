"""Frozen dataset registry and canonical training-item adapters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from murac.data.splits import stable_split
from murac.evaluation.answer_extractors import extract_boxed_math_answer
from murac.hashing import sha256_text
from murac.schemas import SplitName


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    repository: str
    revision: str
    config: str | None
    source_split: str
    evaluation_only: bool = False
    configs: tuple[str, ...] | None = None


@dataclass(frozen=True)
class DatasetItem:
    item_id: str
    dataset: str
    dataset_revision: str
    question: str
    gold_answer: str
    derived_split: SplitName
    metadata: dict[str, Any]


DATASETS: dict[str, DatasetSpec] = {
    "gsm8k": DatasetSpec(
        key="gsm8k",
        repository="openai/gsm8k",
        revision="740312add88f781978c0658806c59bc2815b9866",
        config="main",
        source_split="train",
    ),
    "math": DatasetSpec(
        key="math",
        repository="EleutherAI/hendrycks_math",
        revision="21a5633873b6a120296cce3e2df9d5550074f4a3",
        config=None,
        source_split="train",
        configs=(
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ),
    ),
    "math_test_confirmation": DatasetSpec(
        key="math_test_confirmation",
        repository="EleutherAI/hendrycks_math",
        revision="21a5633873b6a120296cce3e2df9d5550074f4a3",
        config=None,
        source_split="test",
        evaluation_only=True,
        configs=(
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ),
    ),
    "math500": DatasetSpec(
        key="math500",
        repository="HuggingFaceH4/MATH-500",
        revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        config="default",
        source_split="test",
        evaluation_only=True,
    ),
    "aime_2022_2025": DatasetSpec(
        key="aime_2022_2025",
        repository="allenai/aime-2022-2025",
        revision="73e1eba765ad5847cdb5d1e2e7aaf7b22b585798",
        config="default",
        source_split="train",
        evaluation_only=True,
    ),
    "gpqa_diamond": DatasetSpec(
        key="gpqa_diamond",
        repository="Idavidrein/gpqa",
        revision="633f5ee89ab8ad4522a9f850766b73f62147ffdd",
        config="gpqa_diamond",
        source_split="train",
        evaluation_only=True,
    ),
}


def parse_gsm8k_gold(answer: str) -> str:
    """Extract the canonical answer after GSM8K's final #### marker."""

    parts = answer.rsplit("####", maxsplit=1)
    if len(parts) != 2:
        raise ValueError("GSM8K answer does not contain a final #### marker")
    value = parts[1].strip().replace(",", "")
    if not re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", value):
        raise ValueError(f"unsupported GSM8K gold answer: {value!r}")
    return value


def adapt_gsm8k(row: dict[str, Any]) -> DatasetItem:
    question = str(row["question"]).strip()
    item_id = f"gsm8k-{sha256_text(question)[:20]}"
    return DatasetItem(
        item_id=item_id,
        dataset="openai/gsm8k",
        dataset_revision=DATASETS["gsm8k"].revision,
        question=question,
        gold_answer=parse_gsm8k_gold(str(row["answer"])),
        derived_split=stable_split(item_id, namespace="murac/openai-gsm8k/v1"),
        metadata={},
    )


def adapt_math(row: dict[str, Any]) -> DatasetItem:
    problem = str(row["problem"]).strip()
    gold_answer = extract_boxed_math_answer(str(row["solution"]))
    if gold_answer is None:
        raise ValueError("MATH solution does not contain a balanced boxed answer")
    item_id = f"math-{sha256_text(problem)[:20]}"
    return DatasetItem(
        item_id=item_id,
        dataset="EleutherAI/hendrycks_math",
        dataset_revision=DATASETS["math"].revision,
        question=problem,
        gold_answer=gold_answer,
        derived_split=stable_split(item_id, namespace="murac/hendrycks-math/v1"),
        metadata={
            "level": row.get("level"),
            "type": row.get("type"),
        },
    )


def adapt_math_test_confirmation(row: dict[str, Any]) -> DatasetItem:
    """Adapt an untouched MATH test item without deriving a development role."""

    problem = str(row["problem"]).strip()
    gold_answer = extract_boxed_math_answer(str(row["solution"]))
    if gold_answer is None:
        raise ValueError("MATH confirmation solution lacks a balanced boxed answer")
    return DatasetItem(
        item_id=f"math-confirmation-{sha256_text(problem)[:20]}",
        dataset="EleutherAI/hendrycks_math",
        dataset_revision=DATASETS["math_test_confirmation"].revision,
        question=problem,
        gold_answer=gold_answer,
        derived_split=SplitName.FINAL_TEST,
        metadata={
            "level": row.get("level"),
            "type": row.get("type"),
        },
    )


def adapt_math500(row: dict[str, Any]) -> DatasetItem:
    problem = str(row["problem"]).strip()
    unique_id = str(row["unique_id"]).strip()
    return DatasetItem(
        item_id=f"math500-{sha256_text(unique_id)[:20]}",
        dataset="HuggingFaceH4/MATH-500",
        dataset_revision=DATASETS["math500"].revision,
        question=problem,
        gold_answer=str(row["answer"]).strip(),
        derived_split=SplitName.FINAL_TEST,
        metadata={
            "level": row.get("level"),
            "subject": row.get("subject"),
            "source_unique_id": unique_id,
        },
    )


def adapt_aime(row: dict[str, Any]) -> DatasetItem:
    problem = str(row["problem"]).strip()
    year = int(row["year"])
    source_id = int(row["id"])
    return DatasetItem(
        item_id=f"aime-{year}-{source_id:03d}",
        dataset="allenai/aime-2022-2025",
        dataset_revision=DATASETS["aime_2022_2025"].revision,
        question=problem,
        gold_answer=str(row["answer"]).strip(),
        derived_split=SplitName.FINAL_TEST,
        metadata={"source_id": source_id, "source_url": row.get("url"), "year": year},
    )


def adapt_gpqa(row: dict[str, Any]) -> DatasetItem:
    """Build a deterministic four-choice GPQA item without a fixed answer position."""

    question = str(row["Question"]).strip()
    correct_answer = str(row["Correct Answer"]).strip()
    choices = [
        ("correct", correct_answer, True),
        ("incorrect_1", str(row["Incorrect Answer 1"]).strip(), False),
        ("incorrect_2", str(row["Incorrect Answer 2"]).strip(), False),
        ("incorrect_3", str(row["Incorrect Answer 3"]).strip(), False),
    ]
    if any(not option for _, option, _ in choices):
        raise ValueError("GPQA item must contain four nonempty options")
    distractors = [option for _, option, is_correct in choices if not is_correct]
    if correct_answer in distractors:
        raise ValueError("GPQA correct answer must be distinct from every distractor")
    item_id = f"gpqa-{sha256_text(question)[:20]}"
    ordered = sorted(
        choices,
        key=lambda choice: (
            sha256_text(f"murac-gpqa-option-order-v1\0{item_id}\0{choice[1]}"),
            choice[0],
        ),
    )
    labels = "ABCD"
    gold_answer = next(
        label for label, (_, _, is_correct) in zip(labels, ordered, strict=True) if is_correct
    )
    rendered = "\n".join(
        [question, "", "Options:"]
        + [f"({label}) {option}" for label, (_, option, _) in zip(labels, ordered, strict=True)]
    )
    return DatasetItem(
        item_id=item_id,
        dataset="Idavidrein/gpqa",
        dataset_revision=DATASETS["gpqa_diamond"].revision,
        question=rendered,
        gold_answer=gold_answer,
        derived_split=SplitName.FINAL_TEST,
        metadata={
            "high_level_domain": row.get("High-level domain"),
            "subdomain": row.get("Subdomain"),
            "option_order_hash": sha256_text("\0".join(option for _, option, _ in ordered)),
            "duplicate_distractor_count": len(distractors) - len(set(distractors)),
        },
    )


ADAPTERS = {
    "gsm8k": adapt_gsm8k,
    "math": adapt_math,
    "math_test_confirmation": adapt_math_test_confirmation,
    "math500": adapt_math500,
    "aime_2022_2025": adapt_aime,
    "gpqa_diamond": adapt_gpqa,
}


def _load_source_rows(spec: DatasetSpec) -> list[dict[str, Any]]:
    from datasets import load_dataset

    if spec.configs:
        return [
            dict(row)
            for config in spec.configs
            for row in load_dataset(
                spec.repository,
                config,
                split=spec.source_split,
                revision=spec.revision,
            )
        ]
    dataset = load_dataset(
        spec.repository,
        spec.config,
        split=spec.source_split,
        revision=spec.revision,
    )
    return [dict(row) for row in dataset]


def load_training_items(
    key: str,
    *,
    derived_split: SplitName,
    limit: int | None = None,
) -> list[DatasetItem]:
    """Load a frozen source revision and deterministically select a derived split."""

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    try:
        spec = DATASETS[key]
    except KeyError as error:
        raise ValueError(f"unknown dataset key: {key!r}") from error
    if spec.evaluation_only:
        raise ValueError(f"dataset {key!r} is frozen for final evaluation")

    adapter = ADAPTERS[key]
    selected = []
    for row in _load_source_rows(spec):
        try:
            selected.append(adapter(row))
        except ValueError:
            if key != "math":
                raise
            # A development example without a balanced, extractable MATH gold
            # cannot provide a valid supervised or reliability target.  The
            # frozen source revision and deterministic selection below make
            # this exclusion reproducible; final-evaluation adapters remain
            # fail-closed and are not routed through this training-only path.
            continue
    selected = [item for item in selected if item.derived_split == derived_split]
    selected.sort(key=lambda item: sha256_text(f"murac-selection-v1\0{item.item_id}"))
    return selected[:limit]


def load_final_evaluation_items(
    key: str,
    *,
    metadata_filters: dict[str, tuple[Any, ...]] | None = None,
    limit: int | None = None,
) -> list[DatasetItem]:
    """Load a pinned, evaluation-only benchmark without deriving a train split."""

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    try:
        spec = DATASETS[key]
    except KeyError as error:
        raise ValueError(f"unknown dataset key: {key!r}") from error
    if not spec.evaluation_only:
        raise ValueError(f"dataset {key!r} is not registered as final evaluation data")

    selected = [ADAPTERS[key](row) for row in _load_source_rows(spec)]
    for field, accepted_values in (metadata_filters or {}).items():
        accepted = set(accepted_values)
        selected = [item for item in selected if item.metadata.get(field) in accepted]
    selected.sort(key=lambda item: item.item_id)
    return selected[:limit]

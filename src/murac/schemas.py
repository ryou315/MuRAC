"""Versioned, validation-first records used throughout MuRAC."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrozenRecord(BaseModel):
    """Immutable base record so experimental provenance cannot drift in memory."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class SplitName(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    INTERNAL_TEST = "internal_test"
    FINAL_TEST = "final_test"


class ControllerAction(StrEnum):
    STOP = "stop"
    CONTINUE_SHORT = "continue_short"
    CONTINUE_LONG = "continue_long"


class TrajectoryRecord(FrozenRecord):
    schema_version: str = "1.0"
    run_id: str
    dataset: str
    dataset_revision: str
    split: SplitName
    item_id: str
    model_id: str
    model_revision: str
    seed: int = Field(ge=0)
    prompt_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    prompt_text: str
    gold_answer: str
    generated_token_ids: tuple[int, ...]
    reasoning_text: str
    final_answer_text: str
    generation_config: dict[str, Any]
    code_commit: str


class CheckpointRecord(FrozenRecord):
    schema_version: str = "1.0"
    run_id: str
    item_id: str
    trajectory_seed: int = Field(ge=0)
    checkpoint_index: int = Field(ge=0)
    token_budget: int = Field(gt=0)
    prefix_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    stop_answer: str | None
    stop_correct: bool | None
    short_correct: bool | None
    long_correct: bool | None
    damage_short: bool | None
    damage_long: bool | None
    repair_short: bool | None
    repair_long: bool | None
    scalar_features: dict[str, float]
    feature_file: str | None = None
    natural_termination: bool = False
    exclusion_reason: str | None = None

    @field_validator("damage_short", "repair_short")
    @classmethod
    def short_labels_require_outcomes(cls, value: bool | None, info: Any) -> bool | None:
        if value is not None:
            data = info.data
            if data.get("stop_correct") is None or data.get("short_correct") is None:
                raise ValueError("short flip labels require stop_correct and short_correct")
        return value

    @field_validator("damage_long", "repair_long")
    @classmethod
    def long_labels_require_outcomes(cls, value: bool | None, info: Any) -> bool | None:
        if value is not None:
            data = info.data
            if data.get("stop_correct") is None or data.get("long_correct") is None:
                raise ValueError("long flip labels require stop_correct and long_correct")
        return value


class CostLedger(FrozenRecord):
    reasoning_tokens: int = Field(ge=0)
    answer_tokens: int = Field(ge=0)
    llm_ms: float = Field(ge=0)
    feature_ms: float = Field(ge=0)
    controller_ms: float = Field(ge=0)
    synchronization_ms: float = Field(ge=0)
    queue_ms: float = Field(ge=0)
    peak_memory_bytes: int = Field(ge=0)
    energy_joules: float | None = Field(default=None, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.reasoning_tokens + self.answer_tokens

    @property
    def service_ms(self) -> float:
        return self.llm_ms + self.feature_ms + self.controller_ms + self.synchronization_ms

    @property
    def end_to_end_ms(self) -> float:
        return self.queue_ms + self.service_ms


class ExperimentRecord(FrozenRecord):
    schema_version: str = "1.0"
    experiment_id: str
    git_commit: str
    config_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_manifest_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_revision: str
    start_time: datetime
    end_time: datetime | None = None
    status: str
    output_paths: tuple[str, ...] = ()


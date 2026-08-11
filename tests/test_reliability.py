import pytest

from murac.generation.model_runner import GeneratedSequence
from murac.generation.reliability import (
    _evaluate_prefix,
    audit_reliability_records,
    summarize_reliability,
)


def test_reliability_summary_respects_prefix_nesting() -> None:
    records = [
        {
            "item_id": "item-1",
            "current_correct": False,
            "realized_short_correct": True,
            "rollouts": [
                {"short": {"correct": True, "answer": "1"}, "long": None},
                {"short": {"correct": True, "answer": "1"}, "long": None},
                {"short": {"correct": False, "answer": "2"}, "long": None},
            ],
        }
    ]
    result = summarize_reliability(records, config_hash="c", input_hash="i")
    assert result["prefix_count"] == 1
    assert result["rollout_count"] == 3
    assert result["short_correct_rate"] == 2 / 3
    assert result["mean_within_prefix_majority_agreement"] == 2 / 3
    assert result["realized_short_vs_majority_agreement"] == 1.0


class _BatchRunner:
    def __init__(self) -> None:
        self.continuation_calls = 0
        self.finalization_calls = 0

    def continue_reasoning_batch(self, **kwargs):
        self.continuation_calls += 1
        return tuple(
            GeneratedSequence(tuple(range(384)), "", 1.0, 0, False)
            for _ in kwargs["seeds"]
        )

    def finalize_prefix_batch(self, **kwargs):
        self.finalization_calls += 1
        return tuple(
            GeneratedSequence((1,), r"\boxed{1}", 1.0, 0, True)
            for _ in kwargs["reasoning_prefix_ids"]
        )


def test_evaluate_prefix_batches_rollouts_and_all_future_horizons() -> None:
    runner = _BatchRunner()
    row = {
        "item_id": "item",
        "seed": 0,
        "prompt": "question",
        "gold_answer": "1",
        "trajectory_token_ids": list(range(512)),
        "checkpoints": [
            {
                "token_budget": 128,
                "stop_correct": False,
                "short_correct": True,
                "long_correct": True,
            },
            {
                "token_budget": 256,
                "stop_correct": True,
                "short_correct": True,
                "long_correct": None,
            },
            {
                "token_budget": 512,
                "stop_correct": True,
                "short_correct": None,
                "long_correct": None,
            },
        ],
    }
    result = _evaluate_prefix(
        row,
        checkpoint_index=0,
        runner=runner,
        rollout_seeds=(10, 11),
        generation={
            "temperature": 0.6,
            "top_p": 0.95,
            "finalization_seed": 7,
            "max_finalization_tokens": 8,
        },
    )
    assert runner.continuation_calls == 1
    assert runner.finalization_calls == 2
    assert [len(value["future_checkpoints"]) for value in result["rollouts"]] == [2, 2]


def test_reliability_audit_requires_complete_nested_horizons() -> None:
    def rollout(seed: int, indices: list[int]) -> dict:
        return {
            "rollout_seed": seed,
            "future_checkpoints": [
                {"checkpoint_index": index, "token_budget": 2**index, "answer": "1"}
                for index in indices
            ],
        }

    records = [
        {
            "item_id": "x",
            "trajectory_seed": 0,
            "checkpoint_index": 0,
            "code_commit": "abc",
            "config_hash": "one",
            "rollouts": [rollout(11, [1, 2]), rollout(12, [1, 2])],
        },
        {
            "item_id": "x",
            "trajectory_seed": 0,
            "checkpoint_index": 1,
            "code_commit": "abc",
            "config_hash": "one",
            "rollouts": [rollout(11, [2]), rollout(12, [2])],
        },
    ]
    result = audit_reliability_records(records)
    assert result["trajectory_count"] == 1
    assert result["future_finalization_count"] == 6
    with pytest.raises(ValueError, match="complete future horizon"):
        audit_reliability_records(
            [
                {
                    **records[0],
                    "rollouts": [rollout(11, [1]), rollout(12, [1])],
                },
                records[1],
            ]
        )

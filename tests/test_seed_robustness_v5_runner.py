from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from murac.data.registry import DatasetItem
from murac.schemas import SplitName


def _runner() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "run_seed_robustness_v5.py"
    spec = importlib.util.spec_from_file_location("run_seed_robustness_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _orchestrator() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "orchestrate_seed_robustness_v5.py"
    spec = importlib.util.spec_from_file_location("orchestrate_seed_robustness_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _long_budget_orchestrator() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "orchestrate_long_budget_v5.py"
    spec = importlib.util.spec_from_file_location("orchestrate_long_budget_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _confirmation_freezer() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "freeze_confirmation_cohort_v5.py"
    spec = importlib.util.spec_from_file_location("freeze_confirmation_cohort_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_analyzer() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "analyze_seed_robustness_v5.py"
    spec = importlib.util.spec_from_file_location("analyze_seed_robustness_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _long_budget_analyzer() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "analyze_long_budget_v5.py"
    spec = importlib.util.spec_from_file_location("analyze_long_budget_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _long_budget_replay_orchestrator() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "orchestrate_long_budget_replays_v5.py"
    spec = importlib.util.spec_from_file_location("orchestrate_long_budget_replays_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _confirmation_orchestrator() -> ModuleType:
    path = Path(__file__).parents[1] / "scripts" / "orchestrate_confirmation_v5.py"
    spec = importlib.util.spec_from_file_location("orchestrate_confirmation_v5", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_long_budget_csv_schema_unions_heterogeneous_metric_fields() -> None:
    analyzer = _long_budget_analyzer()
    rows = [
        {"job": "math", "metric": "prevalence", "estimate": 0.1},
        {
            "job": "aime",
            "metric": "auroc",
            "estimate": None,
            "metric_defined": False,
            "interval_defined": False,
            "undefined_reason": "single_class_labels",
        },
    ]

    assert analyzer.csv_fieldnames(rows) == [
        "job",
        "metric",
        "estimate",
        "metric_defined",
        "interval_defined",
        "undefined_reason",
    ]


def test_long_budget_csv_schema_rejects_empty_rows() -> None:
    analyzer = _long_budget_analyzer()
    with pytest.raises(ValueError, match="empty CSV row set"):
        analyzer.csv_fieldnames([])


def test_feature_manifest_resolution_changes_only_path(tmp_path: Path) -> None:
    runner = _runner()
    frozen = tmp_path / "frozen"
    feature = frozen / "arrays" / "row.npz"
    feature.parent.mkdir(parents=True)
    feature.write_bytes(b"frozen-feature")
    source = frozen / "manifest.jsonl"
    original = {
        "record_id": "item-seed0",
        "feature_file": "arrays/row.npz",
        "source_feature_sha256": "abc123",
    }
    source.write_text(json.dumps(original) + "\n", encoding="utf-8")

    destination = tmp_path / "resolved" / "manifest.jsonl"
    _, provenance = runner.resolve_feature_manifest(
        source,
        frozen_root=frozen,
        destination=destination,
    )

    resolved = json.loads(destination.read_text(encoding="utf-8"))
    assert Path(resolved.pop("feature_file")) == feature
    assert resolved.pop("v5_derivation") == "absolute-path-resolution-only"
    assert resolved == {key: value for key, value in original.items() if key != "feature_file"}
    assert json.loads(source.read_text(encoding="utf-8")) == original
    assert provenance["record_count"] == 1
    assert provenance["derivation"] == "only feature_file was resolved against frozen_root"


def test_canonical_hash_is_mapping_order_invariant() -> None:
    runner = _runner()
    assert runner.canonical_hash({"a": 1, "b": [2, 3]}) == runner.canonical_hash(
        {"b": [2, 3], "a": 1}
    )


def test_resume_requires_matching_frozen_revision(tmp_path: Path) -> None:
    orchestrator = _orchestrator()
    attempt = tmp_path / "attempt-1"
    attempt.mkdir()
    (attempt / "COMPLETED.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "code_commit": "commit-a",
                "manifest_sha256": "manifest-a",
            }
        ),
        encoding="utf-8",
    )
    assert orchestrator.completed_for_revision(
        tmp_path,
        code_commit="commit-a",
        manifest_sha256="manifest-a",
    )
    assert not orchestrator.completed_for_revision(
        tmp_path,
        code_commit="commit-b",
        manifest_sha256="manifest-a",
    )


def test_long_budget_common_prefix_audit_detects_drift(tmp_path: Path) -> None:
    orchestrator = _long_budget_orchestrator()
    old = {
        "item_id": "item-1",
        "seed": 0,
        "checkpoints": [
            {
                "token_budget": 128,
                "prefix_hash": "same",
                "stop_correct": True,
                "stop_text": "answer",
            }
        ],
    }
    new = {
        **old,
        "checkpoints": [
            {
                **old["checkpoints"][0],
                "prefix_hash": "different",
            }
        ],
    }
    old_path = tmp_path / "old.jsonl"
    new_path = tmp_path / "new.jsonl"
    old_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
    new_path.write_text(json.dumps(new) + "\n", encoding="utf-8")

    report = orchestrator.audit_common_prefixes(new_path, old_path)

    assert report["status"] == "mismatch"
    assert report["comparison_count"] == 1
    assert report["mismatch_count"] == 1


def test_confirmation_selection_is_outcome_blind_and_excludes_overlap() -> None:
    freezer = _confirmation_freezer()

    def item(item_id: str, question: str, answer: str) -> DatasetItem:
        return DatasetItem(
            item_id=item_id,
            dataset="example",
            dataset_revision="revision",
            question=question,
            gold_answer=answer,
            derived_split=SplitName.FINAL_TEST,
            metadata={},
        )

    candidates = [
        item("item-a", "overlap", "ignored-a"),
        item("item-b", "candidate-b", "ignored-b"),
        item("item-c", "candidate-c", "ignored-c"),
    ]
    selected, overlap_count = freezer.select_cohort(
        candidates,
        [item("excluded", "overlap", "different-answer")],
        count=2,
        namespace="frozen-namespace",
    )
    assert overlap_count == 1
    assert {value.item_id for value in selected} == {"item-b", "item-c"}


def test_seed_summary_uses_sample_standard_deviation() -> None:
    analyzer = _seed_analyzer()
    summary = analyzer.summarize_seed_values([1.0, 2.0, 3.0])
    assert summary == {"mean": 2.0, "sample_sd": 1.0, "min": 1.0, "max": 3.0}


def test_long_budget_analysis_separates_harm_and_repair() -> None:
    analyzer = _long_budget_analyzer()
    trajectories = [
        {
            "item_id": "item-a",
            "seed": 0,
            "checkpoints": [
                {"token_budget": 1024, "stop_correct": True},
                {"token_budget": 2048, "stop_correct": False},
                {"token_budget": 4096, "stop_correct": False},
            ],
        },
        {
            "item_id": "item-b",
            "seed": 0,
            "checkpoints": [
                {"token_budget": 1024, "stop_correct": False},
                {"token_budget": 2048, "stop_correct": True},
                {"token_budget": 4096, "stop_correct": True},
            ],
        },
    ]

    report = analyzer.transition_existence(trajectories, [1024, 2048, 4096])

    pair = report["pairwise_transitions"]["1024_to_2048"]
    assert pair["quadrant_counts"] == {"CI": 1, "IC": 1}
    assert pair["harmful_absolute"]["estimate"] == 0.5
    assert pair["harmful_conditional_on_start_correct"]["estimate"] == 1.0
    assert pair["repair_absolute"]["estimate"] == 0.5
    assert pair["repair_conditional_on_start_incorrect"]["estimate"] == 1.0


def test_long_budget_analysis_carries_verified_natural_terminal_state() -> None:
    analyzer = _long_budget_analyzer()
    trajectories = [
        {
            "item_id": "item-natural",
            "seed": 0,
            "trajectory_natural_termination": True,
            "checkpoints": [
                {"token_budget": 1024, "stop_correct": True},
                {"token_budget": 1500, "stop_correct": False},
            ],
        },
        {
            "item_id": "item-full",
            "seed": 0,
            "trajectory_natural_termination": False,
            "checkpoints": [
                {"token_budget": 1024, "stop_correct": False},
                {"token_budget": 2048, "stop_correct": True},
                {"token_budget": 4096, "stop_correct": True},
            ],
        },
    ]
    report = analyzer.transition_existence(trajectories, [1024, 2048, 4096])
    horizon = report["fixed_budget_accuracy"]["2048"]
    assert horizon["estimate"] == 0.5
    assert horizon["trajectory_count"] == 2
    assert horizon["item_count"] == 2
    assert horizon["defined"] is True
    assert horizon["exact_checkpoint_trajectory_count"] == 1
    assert horizon["carried_forward_natural_termination_count"] == 1
    assert report["fixed_budget_accuracy"]["4096"][
        "carried_forward_natural_termination_count"
    ] == 1
    assert report["pairwise_transitions"]["1024_to_2048"]["quadrant_counts"] == {
        "CI": 1,
        "IC": 1,
    }


def test_long_budget_analysis_rejects_unexplained_missing_horizon() -> None:
    analyzer = _long_budget_analyzer()
    trajectory = {
        "item_id": "item-truncated",
        "seed": 0,
        "trajectory_natural_termination": False,
        "checkpoints": [{"token_budget": 1024, "stop_correct": True}],
    }
    with pytest.raises(RuntimeError, match="without an earlier natural terminal state"):
        analyzer.transition_existence([trajectory], [1024, 2048, 4096])


def test_long_budget_replay_resume_requires_all_provenance(tmp_path: Path) -> None:
    orchestrator = _long_budget_replay_orchestrator()
    attempt = tmp_path / "attempt-1"
    attempt.mkdir()
    (attempt / "COMPLETED.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "code_commit": "replay",
                "long_manifest_sha256": "long-manifest",
                "seed_manifest_sha256": "seed-manifest",
                "long_data_code_commit": "long-data",
                "seed_experiment_code_commit": "seed-experiment",
            }
        ),
        encoding="utf-8",
    )
    frozen = {
        "code_commit": "replay",
        "long_manifest_sha256": "long-manifest",
        "seed_manifest_sha256": "seed-manifest",
        "long_data_code_commit": "long-data",
        "seed_experiment_code_commit": "seed-experiment",
    }
    assert orchestrator._completed_for_revision(tmp_path, **frozen)
    assert not orchestrator._completed_for_revision(
        tmp_path,
        **{**frozen, "long_data_code_commit": "different"},
    )


def test_confirmation_start_gate_is_immutable(tmp_path: Path) -> None:
    orchestrator = _confirmation_orchestrator()
    gate = orchestrator.ensure_start_gate(
        tmp_path,
        revision="frozen-commit",
        execution_manifest_sha256="execution-hash",
        cohort_lock_sha256="cohort-hash",
    )
    assert gate["status"] == "locked_before_confirmation_outcomes"
    assert (
        orchestrator.ensure_start_gate(
            tmp_path,
            revision="frozen-commit",
            execution_manifest_sha256="execution-hash",
            cohort_lock_sha256="cohort-hash",
        )
        == gate
    )
    with pytest.raises(RuntimeError, match="start gate mismatch"):
        orchestrator.ensure_start_gate(
            tmp_path,
            revision="different-commit",
            execution_manifest_sha256="execution-hash",
            cohort_lock_sha256="cohort-hash",
        )


def test_long_budget_start_gate_is_immutable(tmp_path: Path) -> None:
    orchestrator = _long_budget_orchestrator()
    frozen_inputs = {"math-qwen": "input-hash"}
    gate = orchestrator.ensure_start_gate(
        tmp_path,
        revision="frozen-commit",
        manifest_sha256="manifest-hash",
        frozen_input_sha256=frozen_inputs,
    )
    assert gate["status"] == "locked_before_long_budget_outcomes"
    assert (
        orchestrator.ensure_start_gate(
            tmp_path,
            revision="frozen-commit",
            manifest_sha256="manifest-hash",
            frozen_input_sha256=frozen_inputs,
        )
        == gate
    )
    with pytest.raises(RuntimeError, match="start gate mismatch"):
        orchestrator.ensure_start_gate(
            tmp_path,
            revision="frozen-commit",
            manifest_sha256="manifest-hash",
            frozen_input_sha256={"math-qwen": "different-hash"},
        )

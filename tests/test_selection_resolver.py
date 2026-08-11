from __future__ import annotations

from pathlib import Path

import pytest

import murac.evaluation.selection_resolver as resolver_module
from murac.evaluation.selection_resolver import (
    SelectionIsolationError,
    SelectionRequest,
    SelectionResolutionError,
    resolve_frozen_selection,
)

PROTOCOL_RELATIVE = (
    "05_REPRODUCIBILITY/source/docs/FROZEN_OPERATING_POINTS.md"
)
CONFIG_PREFIX = (
    "05_REPRODUCIBILITY/source/configs/experiment/corrective_v3/"
)
FINAL_AGGREGATE = (
    "04_SOURCE_DATA_AND_AUDIT/source_data/"
    "all_learned_policy_operating_curves_v5.csv"
)

PROTOCOL = """# Frozen Operating Points for External Evaluation

| Method | Frozen operating point |
|---|---|
| Re-FORC-compatible | `lambda_cost=0.8` |
| LYNX-compatible | confidence `0.80` |
| TERMINATOR-compatible | threshold `0.5`, window `1` |
| Conformal Thinking-compatible | `balanced` risk level |
| LearnStop-8-compatible | alpha `0.15` |

## DeepSeek-R1-Distill-Llama-8B replication

| Method | Frozen operating point |
|---|---|
| Re-FORC-compatible | `lambda_cost=0.8` |
| LYNX-compatible | confidence `0.80` |
| TERMINATOR-compatible | threshold `0.9`, window `2` |
| Conformal Thinking-compatible | `balanced` risk level |
| LearnStop-8-compatible | alpha `0.15` |
"""

FAMILY_CONFIGS = {
    "reforc_shared_forecaster": (
        "m4_reforc_final_math500_qwen_causal_v3.yaml",
        "lambda_cost:\n  - 0.0\n  - 0.8\n",
        "reforc-c0.8",
    ),
    "lynx_fixed_probe": (
        "m4_lynx_final_math500_qwen_causal_v3.yaml",
        "confidence:\n  - 0.8\n  - 0.9\n",
        "lynx-c0.8",
    ),
    "terminator_checkpoint_adaptation": (
        "m4_terminator_final_math500_qwen_causal_v3.yaml",
        "threshold:\n  - 0.5\n  - 0.9\nwindow:\n  - 1\n  - 2\n",
        "terminator-t0.5-w1",
    ),
    "conformal_fixed_probe": (
        "m4_conformal_thinking_final_math500_qwen_causal_v3.yaml",
        "calibration:\n  risk_levels:\n    - name: balanced\n    - name: conservative\n",
        "conformal-thinking-balanced",
    ),
    "learnstop_scalar": (
        "m4_learnstop_final_math500_qwen_causal_v3.yaml",
        "risk_calibration:\n  alpha:\n    - 0.15\n    - 0.2\n",
        "learnstop-a0.15",
    ),
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _comparator_request(
    root: Path, family: str, *, model: str = "qwen3-8b"
) -> tuple[SelectionRequest, str]:
    filename, source_text, expected = FAMILY_CONFIGS[family]
    if model == "deepseek-r1-distill-llama-8b" and family == (
        "terminator_checkpoint_adaptation"
    ):
        filename = filename.replace("qwen", "deepseek_llama")
        expected = "terminator-t0.9-w2"
    protocol = root / PROTOCOL_RELATIVE
    source_relative = CONFIG_PREFIX + filename
    comparison_relative = (
        CONFIG_PREFIX
        + "m4_compare_final_math500_"
        + ("deepseek_llama" if model.startswith("deepseek") else "qwen")
        + "_causal_v3.yaml"
    )
    _write(protocol, PROTOCOL)
    _write(root / source_relative, source_text)
    _write(root / comparison_relative, f"baseline_methods:\n  - {expected}\n")
    return (
        SelectionRequest(
            model_id=model,
            dataset_id="math500",
            method_family=family,
            evidence_files=(
                PROTOCOL_RELATIVE,
                source_relative,
                comparison_relative,
            ),
        ),
        expected,
    )


@pytest.mark.parametrize("family", sorted(FAMILY_CONFIGS))
def test_comparator_resolves_from_protocol_and_frozen_configs(
    tmp_path: Path, family: str
) -> None:
    request, expected = _comparator_request(tmp_path, family)
    resolution = resolve_frozen_selection(tmp_path, request)
    assert resolution.selected_method_id == expected
    assert len(resolution.accessed_paths) == 3
    assert resolution.final_outcome_paths_accessed == ()
    assert resolution.expected_selections_used_as_answer_source is False


def test_model_specific_terminator_value_comes_from_protocol(tmp_path: Path) -> None:
    request, expected = _comparator_request(
        tmp_path,
        "terminator_checkpoint_adaptation",
        model="deepseek-r1-distill-llama-8b",
    )
    assert resolve_frozen_selection(tmp_path, request).selected_method_id == expected


def test_murac_resolves_from_validation_calibration_only(tmp_path: Path) -> None:
    relative = (
        "04_SOURCE_DATA_AND_AUDIT/source_data/accepted_numeric_artifacts_v4/"
        "accepted_development/development-qwen/damage-matrix/damage-full/"
        "evaluation/replay_report.json"
    )
    _write(
        tmp_path / relative,
        '{"evaluation_split":"validation","calibration":{"selected":'
        '{"stop_margin":0.0}}}\n',
    )
    request = SelectionRequest(
        model_id="qwen3-8b",
        dataset_id="math500",
        method_family="murac_open_loop",
        evidence_files=(relative,),
    )
    resolution = resolve_frozen_selection(tmp_path, request)
    assert resolution.selected_method_id == "murac-open-loop-v4-margin-0"
    assert resolution.accessed_paths == (relative,)


def test_final_outcome_path_cannot_be_declared_as_evidence(tmp_path: Path) -> None:
    _write(tmp_path / FINAL_AGGREGATE, "selected,true\n")
    request = SelectionRequest(
        model_id="qwen3-8b",
        dataset_id="math500",
        method_family="lynx_fixed_probe",
        evidence_files=(FINAL_AGGREGATE,),
    )
    with pytest.raises(SelectionIsolationError, match="final/outcome"):
        resolve_frozen_selection(tmp_path, request)


def test_open_guard_blocks_final_read_on_real_resolver_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request, _ = _comparator_request(tmp_path, "lynx_fixed_probe")
    _write(tmp_path / FINAL_AGGREGATE, "selected,true\n")
    original = resolver_module._resolve_inside_guard

    def injected(root: Path, guarded_request: SelectionRequest) -> object:
        (root / FINAL_AGGREGATE).read_text(encoding="utf-8")
        return original(root, guarded_request)

    monkeypatch.setattr(resolver_module, "_resolve_inside_guard", injected)
    with pytest.raises(SelectionIsolationError, match="final/outcome"):
        resolve_frozen_selection(tmp_path, request)


def test_missing_referenced_evidence_path_fails(tmp_path: Path) -> None:
    request, _ = _comparator_request(tmp_path, "lynx_fixed_probe")
    (tmp_path / request.evidence_files[-1]).unlink()
    with pytest.raises(FileNotFoundError):
        resolve_frozen_selection(tmp_path, request)


def test_missing_protocol_evidence_fails(tmp_path: Path) -> None:
    request, _ = _comparator_request(tmp_path, "lynx_fixed_probe")
    incomplete = SelectionRequest(
        model_id=request.model_id,
        dataset_id=request.dataset_id,
        method_family=request.method_family,
        evidence_files=request.evidence_files[1:],
    )
    with pytest.raises(SelectionResolutionError, match="one protocol"):
        resolve_frozen_selection(tmp_path, incomplete)


def test_frozen_source_grid_tamper_fails(tmp_path: Path) -> None:
    request, _ = _comparator_request(tmp_path, "lynx_fixed_probe")
    source = tmp_path / request.evidence_files[1]
    source.write_text("confidence:\n  - 0.9\n", encoding="utf-8")
    with pytest.raises(SelectionResolutionError, match="source grid"):
        resolve_frozen_selection(tmp_path, request)

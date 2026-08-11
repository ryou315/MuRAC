"""Fail-closed production resolver for frozen operating-point selections.

The resolver accepts only development/calibration or outcome-free prespecified
evidence.  Final-test reports, rows, comparisons, current aggregates, and a
current frozen-selection answer are outside both its API and its filesystem
allowlist.
"""

from __future__ import annotations

import builtins
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any

import yaml


class SelectionIsolationError(ValueError):
    """Raised when selection attempts to leave its frozen evidence boundary."""


class SelectionResolutionError(ValueError):
    """Raised when frozen evidence cannot uniquely resolve a selected method."""


@dataclass(frozen=True)
class SelectionRequest:
    """Outcome-free inputs required to resolve one frozen operating point."""

    model_id: str
    dataset_id: str
    method_family: str
    evidence_files: tuple[str, ...]


@dataclass(frozen=True)
class SelectionResolution:
    """Resolved method and an auditable record of every evidence file opened."""

    selected_method_id: str
    selection_role: str
    selection_rule: str
    selection_evidence_scope: str
    accessed_paths: tuple[str, ...]
    final_outcome_paths_accessed: tuple[str, ...]
    expected_selections_used_as_answer_source: bool = False


_PROTOCOL = (
    "05_REPRODUCIBILITY/source/docs/FROZEN_OPERATING_POINTS.md"
)
_CONFIG_PREFIX = (
    "05_REPRODUCIBILITY/source/configs/experiment/corrective_v3/"
)
_DEVELOPMENT_MARKER = (
    "04_SOURCE_DATA_AND_AUDIT/source_data/accepted_numeric_artifacts_v4/"
    "accepted_development/"
)

_PROTOCOL_LABELS = {
    "reforc_shared_forecaster": "Re-FORC-compatible",
    "lynx_fixed_probe": "LYNX-compatible",
    "terminator_checkpoint_adaptation": "TERMINATOR-compatible",
    "conformal_fixed_probe": "Conformal Thinking-compatible",
    "learnstop_scalar": "LearnStop-8-compatible",
}


def _normalize_relative(path: str) -> str:
    normalized = path.replace("\\", "/").removeprefix("./")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or ".." in pure.parts or not normalized:
        raise SelectionIsolationError(f"invalid evidence path: {path}")
    if re.match(r"^[A-Za-z]:", normalized):
        raise SelectionIsolationError(f"absolute evidence path: {path}")
    return pure.as_posix()


def _evidence_kind(relative: str, family: str) -> str | None:
    if relative == _PROTOCOL:
        return "frozen_protocol"
    if relative.startswith(_CONFIG_PREFIX) and relative.endswith((".yaml", ".yml")):
        return "prespecified_config"
    if (
        family == "murac_open_loop"
        and _DEVELOPMENT_MARKER in relative
        and relative.endswith("/evaluation/replay_report.json")
    ):
        return "development_validation_report"
    return None


def _looks_like_final_outcome(relative: str) -> bool:
    lowered = relative.lower()
    markers = (
        "/final_replays/",
        "/accepted_numeric_artifacts_v4/analysis/",
        "all_learned_policy_operating_curves",
        "all_learned_policy_rows",
        "frozen_operating_point_selections",
        "figure3_policy_frontiers_source",
        "primary_comparison.json",
        "policy_rows.jsonl",
        "operating_curve_rows.jsonl",
        "reforc_report.json",
        "lynx_report.json",
        "terminator_report.json",
        "conformal_thinking_report.json",
        "learnstop_report.json",
    )
    return any(marker in lowered for marker in markers)


class EvidenceOpenGuard:
    """Intercept and audit actual opens while a selection is being resolved."""

    def __init__(
        self,
        package_root: Path,
        evidence_files: tuple[str, ...],
        method_family: str,
    ) -> None:
        self.root = package_root.resolve()
        self.method_family = method_family
        self.allowed: dict[Path, str] = {}
        for raw in evidence_files:
            relative = _normalize_relative(raw)
            kind = _evidence_kind(relative, method_family)
            if kind is None:
                qualifier = (
                    "final/outcome"
                    if _looks_like_final_outcome(relative)
                    else "non-evidence"
                )
                raise SelectionIsolationError(
                    f"{qualifier} path is not permitted selection evidence: {relative}"
                )
            absolute = (self.root / relative).resolve()
            if self.root not in absolute.parents:
                raise SelectionIsolationError(f"evidence escapes package root: {relative}")
            self.allowed[absolute] = relative
        self.access_log: list[str] = []
        self.denied_paths: list[str] = []
        self._builtins_open = builtins.open
        self._io_open = io.open

    def _check(self, file: Any, mode: str) -> tuple[Path, str]:
        if isinstance(file, int):
            raise SelectionIsolationError("file descriptors are not valid evidence inputs")
        path = Path(file).resolve()
        try:
            relative = path.relative_to(self.root).as_posix()
        except ValueError:
            relative = str(path)
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            self.denied_paths.append(relative)
            raise SelectionIsolationError(f"selection evidence is read-only: {relative}")
        if path not in self.allowed:
            self.denied_paths.append(relative)
            category = "final/outcome" if _looks_like_final_outcome(relative) else "unlisted"
            raise SelectionIsolationError(
                f"{category} path open denied during selection: {relative}"
            )
        self.access_log.append(self.allowed[path])
        return path, relative

    def _guarded_builtins_open(self, file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        self._check(file, mode)
        return self._builtins_open(file, mode, *args, **kwargs)

    def _guarded_io_open(self, file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        self._check(file, mode)
        return self._io_open(file, mode, *args, **kwargs)

    def __enter__(self) -> EvidenceOpenGuard:
        builtins.open = self._guarded_builtins_open
        io.open = self._guarded_io_open
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        builtins.open = self._builtins_open
        io.open = self._io_open


def _strict_json_text(text: str, context: str) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise SelectionResolutionError(f"non-standard JSON constant in {context}: {value}")

    value = json.loads(text, parse_constant=reject)
    if not isinstance(value, dict):
        raise SelectionResolutionError(f"expected JSON mapping: {context}")
    return value


def _yaml_text(text: str, context: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise SelectionResolutionError(f"expected YAML mapping: {context}")
    return value


def _scalar(value: float | str) -> str:
    return f"{float(value):g}"


def _protocol_cell(protocol: str, model_id: str, family: str) -> str:
    marker = "## DeepSeek-R1-Distill-Llama-8B replication"
    if marker not in protocol:
        raise SelectionResolutionError("frozen protocol lacks the DeepSeek section")
    before, after = protocol.split(marker, maxsplit=1)
    section = after if model_id == "deepseek-r1-distill-llama-8b" else before
    if model_id not in {"qwen3-8b", "deepseek-r1-distill-llama-8b"}:
        raise SelectionResolutionError(f"unsupported model in frozen protocol: {model_id}")
    label = _PROTOCOL_LABELS[family]
    matches = []
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0] == label:
            matches.append(cells[1])
    if len(matches) != 1:
        raise SelectionResolutionError(
            f"expected one frozen protocol row for {model_id}/{family}, found {len(matches)}"
        )
    return matches[0]


def _method_from_protocol(protocol: str, model_id: str, family: str) -> str:
    cell = _protocol_cell(protocol, model_id, family)
    if family == "reforc_shared_forecaster":
        match = re.search(r"lambda_cost=([0-9.]+)", cell)
        if match:
            return f"reforc-c{_scalar(match.group(1))}"
    elif family == "lynx_fixed_probe":
        match = re.search(r"confidence\s+`?([0-9.]+)`?", cell)
        if match:
            return f"lynx-c{_scalar(match.group(1))}"
    elif family == "terminator_checkpoint_adaptation":
        match = re.search(
            r"threshold\s+`?([0-9.]+)`?,\s*window\s+`?([0-9]+)`?",
            cell,
        )
        if match:
            return f"terminator-t{_scalar(match.group(1))}-w{int(match.group(2))}"
    elif family == "conformal_fixed_probe":
        match = re.search(r"`([^`]+)`\s+risk level", cell)
        if match:
            return f"conformal-thinking-{match.group(1)}"
    elif family == "learnstop_scalar":
        match = re.search(r"alpha\s+`?([0-9.]+)`?", cell)
        if match:
            return f"learnstop-a{_scalar(match.group(1))}"
    raise SelectionResolutionError(
        f"cannot parse frozen protocol value for {model_id}/{family}: {cell}"
    )


def _validate_source_grid(
    config: dict[str, Any], family: str, selected_method: str
) -> None:
    if family == "reforc_shared_forecaster":
        values = [f"reforc-c{_scalar(value)}" for value in config.get("lambda_cost", [])]
    elif family == "lynx_fixed_probe":
        values = [f"lynx-c{_scalar(value)}" for value in config.get("confidence", [])]
    elif family == "terminator_checkpoint_adaptation":
        values = [
            f"terminator-t{_scalar(threshold)}-w{int(window)}"
            for threshold in config.get("threshold", [])
            for window in config.get("window", [])
        ]
    elif family == "conformal_fixed_probe":
        calibration = config.get("calibration", {})
        values = [
            f"conformal-thinking-{item.get('name')}"
            for item in calibration.get("risk_levels", [])
            if isinstance(item, dict)
        ]
    elif family == "learnstop_scalar":
        calibration = config.get("risk_calibration", {})
        values = [f"learnstop-a{_scalar(value)}" for value in calibration.get("alpha", [])]
    else:
        raise SelectionResolutionError(f"unsupported comparator family: {family}")
    if values.count(selected_method) != 1:
        raise SelectionResolutionError(
            f"selected method is not uniquely present in frozen source grid: {selected_method}"
        )


def _metadata(family: str) -> tuple[str, str, str]:
    values = {
        "murac_open_loop": (
            "development_only_calibration",
            "maximize archived development utility within the recorded 0.01 tolerance",
            "development_only",
        ),
        "reforc_shared_forecaster": (
            "outcome_free_prespecification",
            "fixed cost coefficient 0.8 declared before final evaluation",
            "no_outcomes_consulted",
        ),
        "lynx_fixed_probe": (
            "prespecified_confidence_with_development_calibration",
            "confidence 0.8 was fixed before final evaluation; its threshold uses calibration data",
            "development_calibration_only",
        ),
        "terminator_checkpoint_adaptation": (
            "outcome_free_model_stratified_prespecification",
            "model-specific threshold/window declared before final evaluation",
            "no_final_outcomes_consulted",
        ),
        "conformal_fixed_probe": (
            "prespecified_risk_profile_with_development_calibration",
            "balanced profile fixed before final evaluation; exits calibrated on development data",
            "development_calibration_only",
        ),
        "learnstop_scalar": (
            "prespecified_alpha_with_development_calibration",
            "alpha 0.15 fixed before final evaluation; score threshold calibrated "
            "on development data",
            "development_calibration_only",
        ),
    }
    try:
        return values[family]
    except KeyError as error:
        raise SelectionResolutionError(f"unsupported method family: {family}") from error


def _resolve_inside_guard(
    package_root: Path, request: SelectionRequest
) -> tuple[str, str, str, str]:
    paths = {
        relative: package_root / relative for relative in request.evidence_files
    }
    if request.method_family == "murac_open_loop":
        reports = [
            path
            for relative, path in paths.items()
            if _evidence_kind(relative, request.method_family)
            == "development_validation_report"
        ]
        if len(reports) != 1 or len(paths) != 1:
            raise SelectionResolutionError(
                "MuRAC resolution requires exactly one development validation report"
            )
        report = _strict_json_text(
            reports[0].read_text(encoding="utf-8"), str(reports[0])
        )
        if report.get("evaluation_split") != "validation":
            raise SelectionResolutionError("MuRAC evidence is not validation-only")
        try:
            margin = float(report["calibration"]["selected"]["stop_margin"])
        except (KeyError, TypeError, ValueError) as error:
            raise SelectionResolutionError(
                "MuRAC development evidence lacks a selected stop margin"
            ) from error
        selected = f"murac-open-loop-v4-margin-{margin:g}"
    else:
        protocols = [path for relative, path in paths.items() if relative == _PROTOCOL]
        configs = [
            (relative, path)
            for relative, path in paths.items()
            if _evidence_kind(relative, request.method_family) == "prespecified_config"
        ]
        source_configs = [item for item in configs if "/m4_compare_" not in item[0]]
        comparison_configs = [item for item in configs if "/m4_compare_" in item[0]]
        if len(protocols) != 1 or len(source_configs) != 1 or len(comparison_configs) != 1:
            raise SelectionResolutionError(
                "comparator resolution requires one protocol, source config, and comparison config"
            )
        protocol = protocols[0].read_text(encoding="utf-8")
        selected = _method_from_protocol(
            protocol, request.model_id, request.method_family
        )
        source_relative, source_path = source_configs[0]
        source = _yaml_text(source_path.read_text(encoding="utf-8"), source_relative)
        _validate_source_grid(source, request.method_family, selected)
        compare_relative, compare_path = comparison_configs[0]
        comparison = _yaml_text(
            compare_path.read_text(encoding="utf-8"), compare_relative
        )
        candidates = list(comparison.get("baseline_methods", []))
        if candidates.count(selected) != 1:
            raise SelectionResolutionError(
                f"protocol method is not uniquely prespecified in comparison config: {selected}"
            )
    role, rule, scope = _metadata(request.method_family)
    return selected, role, rule, scope


def resolve_frozen_selection(
    package_root: Path, request: SelectionRequest
) -> SelectionResolution:
    """Resolve one selection while enforcing an actual filesystem open boundary."""

    root = package_root.resolve()
    normalized = tuple(_normalize_relative(path) for path in request.evidence_files)
    if len(normalized) != len(set(normalized)):
        raise SelectionResolutionError("duplicate selection evidence path")
    normalized_request = SelectionRequest(
        model_id=request.model_id,
        dataset_id=request.dataset_id,
        method_family=request.method_family,
        evidence_files=normalized,
    )
    for relative in normalized:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
    guard = EvidenceOpenGuard(root, normalized, request.method_family)
    with guard:
        selected, role, rule, scope = _resolve_inside_guard(root, normalized_request)
    final_accesses = tuple(
        path for path in guard.access_log if _looks_like_final_outcome(path)
    )
    if final_accesses:
        raise SelectionIsolationError(
            f"final outcome path was accessed during selection: {final_accesses[0]}"
        )
    return SelectionResolution(
        selected_method_id=selected,
        selection_role=role,
        selection_rule=rule,
        selection_evidence_scope=scope,
        accessed_paths=tuple(guard.access_log),
        final_outcome_paths_accessed=final_accesses,
    )

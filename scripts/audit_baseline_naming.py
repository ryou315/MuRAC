"""Audit native-method citations versus adaptation-scoped empirical labels.

Every file in the six mandatory submission-package roots receives an explicit
coverage record.  Reader-facing/current empirical material is inspected while
native names in literature, implementation identifiers, frozen evidence, and
explicitly marked legacy material are recorded with a documented exclusion.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from pypdf import PdfReader

MANDATORY_ROOTS = (
    "01_MANUSCRIPT",
    "02_EDITABLE_LATEX_SOURCE",
    "03_SEPARATE_FIGURE_FILES",
    "04_SOURCE_DATA_AND_AUDIT",
    "05_REPRODUCIBILITY",
    "REVISION_CONTROL",
)

EMPIRICAL_NAMES = {
    "MuRAC": "MuRAC open-loop surrogate",
    "Re-FORC": "Re-FORC-style forecaster",
    "LYNX": "LYNX-style fixed-checkpoint probe",
    "TERMINATOR": "TERMINATOR-style checkpoint predictor",
    "Conformal Thinking": "Conformal Thinking-style fixed-checkpoint probe",
    "LearnStop": "LearnStop-style scalar policy",
}

BARE_COMPARATOR_PATTERNS = {
    name: re.compile(rf"(?<![\w-]){re.escape(name)}(?!-style|-compatible)")
    for name in EMPIRICAL_NAMES
    if name != "MuRAC"
}
BARE_MURAC = re.compile(r"(?<![\w-])MuRAC(?! open-loop surrogate)")
MURAC_EMPIRICAL_LINE = re.compile(
    r"(?:^|\n)\s*(?:\\textbf\{)?MuRAC(?:\})?(?=\s*(?:&|\||\t|,|\d|Qwen|DeepSeek))"
)

SYSTEM_LABELS = {
    "murac-open-loop-v4": "MuRAC open-loop surrogate",
    "reforc-c0.8": "Re-FORC-style forecaster",
    "lynx-c0.8": "LYNX-style fixed-checkpoint probe",
    "fixed-512": "Fixed 512",
    "fixed-1024": "Fixed 1024",
}

TEXT_SUFFIXES = {
    ".bib",
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".jsonl",
    ".log",
    ".md",
    ".py",
    ".svg",
    ".tex",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


def manuscript_segments(main_text: str) -> list[tuple[str, str]]:
    introduction = main_text.find(r"\section{Introduction}")
    experiments = main_text.find(r"\section{Experimental design}")
    if introduction < 0 or experiments < 0:
        raise ValueError("could not locate manuscript audit boundaries")
    return [
        ("main:abstract", main_text[:introduction]),
        ("main:experimental_design_and_after", main_text[experiments:]),
    ]


def remove_reader_native_matrix(text: str) -> str:
    matrix = re.compile(
        r"\\begin\{sidewaystable\}.*?"
        r"\\label\{tab:s-novelty-matrix(?:-boundary(?:-continued)?)?\}.*?"
        r"\\end\{sidewaystable\}",
        flags=re.DOTALL,
    )
    cleaned, count = matrix.subn("", text)
    if count != 3:
        raise ValueError(f"expected three supplementary novelty matrices, found {count}")
    return cleaned


def remove_svg_metadata(text: str) -> str:
    """Remove non-rendered creator metadata before auditing visible SVG labels."""

    return re.sub(r"<metadata\b.*?</metadata>", "", text, flags=re.DOTALL | re.IGNORECASE)


def add_violations(
    violations: list[dict[str, Any]],
    context: str,
    text: str,
    *,
    strict_murac: bool = False,
) -> None:
    for native_name, pattern in BARE_COMPARATOR_PATTERNS.items():
        for match in pattern.finditer(text):
            violations.append(
                {
                    "context": context,
                    "line": text.count("\n", 0, match.start()) + 1,
                    "unscoped_name": native_name,
                }
            )
    murac_pattern = BARE_MURAC if strict_murac else MURAC_EMPIRICAL_LINE
    for match in murac_pattern.finditer(text):
        violations.append(
            {
                "context": context,
                "line": text.count("\n", 0, match.start()) + 1,
                "unscoped_name": "MuRAC",
            }
        )


def add_pdf_empirical_violations(
    violations: list[dict[str, Any]], context: str, text: str, *, strict_murac: bool = False
) -> None:
    """Inspect extracted display/table rows without treating references as results."""
    text = text.replace("-\n", "-")
    empirical_signal = re.compile(
        r"(?:\d+\.\d+|\baccuracy\b|\btokens?\b|\blatency\b|\benergy\b|\bbatch\b)",
        re.IGNORECASE,
    )
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if "arXiv" in line or "doi:" in line or "Re-FORC Token horizons" in line:
            continue
        if not empirical_signal.search(line) and stripped not in EMPIRICAL_NAMES:
            continue
        line_violations: list[dict[str, Any]] = []
        add_violations(
            line_violations,
            context,
            line,
            strict_murac=strict_murac,
        )
        for violation in line_violations:
            violation["line"] = line_number
            violations.append(violation)


def add_current_claim_violations(
    violations: list[dict[str, Any]], context: str, text: str
) -> None:
    empirical_signal = re.compile(
        r"(?:\d+\.\d+|accuracy|tokens?|latency|energy|result|outperform|save|loss|gain)",
        re.IGNORECASE,
    )
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not empirical_signal.search(line):
            continue
        line_violations: list[dict[str, Any]] = []
        add_violations(line_violations, context, line)
        for violation in line_violations:
            violation["line"] = line_number
            violations.append(violation)


def read_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    return "\n".join(node.text or "" for node in root.iter() if node.tag.endswith("}t"))


def read_pdf(path: Path) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def read_text_stream(path: Path) -> str:
    if path.stat().st_size <= 8 * 1024 * 1024:
        return path.read_text(encoding="utf-8", errors="replace")
    chunks: list[str] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if any(name in line for name in EMPIRICAL_NAMES):
                chunks.append(line)
    return "".join(chunks)


def is_literature_context(relative: str) -> bool:
    lower = relative.lower()
    return any(
        token in lower
        for token in (
            "references.bib",
            "citation",
            "related_work",
            "related-work",
            "novelty_matrix",
            "editorial_review",
        )
    )


def legacy_reason(relative: str) -> str | None:
    path = Path(relative)
    lower = relative.lower()
    if relative.startswith("REVISION_CONTROL/") and any(
        token in path.name.lower() for token in ("rr2", "rereview2", "rereview_revision")
    ):
        return "prior-round record retained for history; outside the RR3 claim graph"
    if "/paper/legacy/" in lower:
        return "explicitly housed under paper/legacy; outside the current build graph"
    legacy_source = "05_REPRODUCIBILITY/source/paper/source_data/"
    if relative.startswith(legacy_source) and "/current/" not in relative:
        if path.name.lower() != "readme.md":
            return "explicitly marked legacy by paper/source_data/README.md; outside current graph"
    if "/paper/output/" in lower:
        return "historical generated output; current submission PDFs are in 01_MANUSCRIPT"
    return None


def audit_mode(relative: str, path: Path) -> tuple[str, str | None]:
    lower = relative.lower()
    suffix = path.suffix.lower()
    if is_literature_context(relative):
        return "literature_native_names_allowed", "native method names are required citations"
    if lower.endswith("revision_control/baseline_naming_map.csv"):
        return "naming_contract", "native-to-scoped mapping necessarily contains both forms"
    if lower.endswith("revision_control/selection_dataflow_inventory_rr3.md"):
        return (
            "selection_implementation_provenance",
            "native family identifiers describe resolver inputs, not empirical displays",
        )
    if relative.startswith("REVISION_CONTROL/") and suffix == ".json":
        return (
            "machine_audit_record",
            "structured empirical display fields are checked by dedicated source validators",
        )
    if suffix in {".png", ".tif", ".tiff", ".safetensors"}:
        return (
            "binary_filename_metadata_only",
            "non-extractable binary; labels audited in source/PDF",
        )
    if suffix == ".docx":
        return "docx_extracted_reader_facing", None
    if suffix == ".pdf":
        return "pdf_extracted_reader_facing", None
    if lower.endswith("main.tex"):
        return "manuscript_segmented", None
    if lower.endswith("supplement.tex"):
        return "supplement_segmented", None
    if "figure1_method" in lower:
        return "current_method_diagram", None
    if "/tables/" in lower or "/figures/" in lower:
        return "strict_empirical_display", None
    if any(
        token in lower
        for token in (
            "accepted_numeric_artifacts",
            "/configs/",
            "/src/",
            "/tests/",
            "/scripts/",
            "/docs/",
        )
    ):
        return (
            "implementation_protocol_or_frozen_evidence",
            "native identifiers are not reader-facing display labels",
        )
    if suffix in TEXT_SUFFIXES:
        return "current_text_claim_scan", None
    return "unrecognized_binary_metadata_only", "no extractable reader-facing text"


def audit_curve_source(
    source: Path, mappings: list[dict[str, str]], violations: list[dict[str, Any]]
) -> int:
    by_family = {row["family_id"]: row for row in mappings}
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for line, row in enumerate(rows, start=2):
        mapping = by_family.get(row.get("method_family", ""))
        if mapping is None:
            violations.append(
                {"context": source.as_posix(), "line": line, "unscoped_name": "unknown family"}
            )
            continue
        if row.get("method_display_name") != mapping["empirical_display_name"]:
            violations.append(
                {
                    "context": source.as_posix(),
                    "line": line,
                    "unscoped_name": row.get("method_display_name"),
                    "expected": mapping["empirical_display_name"],
                }
            )
        if re.fullmatch(mapping["method_id_pattern"], row.get("method_id", "")) is None:
            violations.append(
                {
                    "context": source.as_posix(),
                    "line": line,
                    "unscoped_name": row.get("method_id"),
                    "expected_pattern": mapping["method_id_pattern"],
                }
            )
    return len(rows)


def audit_system_source(source: Path, violations: list[dict[str, Any]]) -> int:
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for line, row in enumerate(rows, start=2):
        expected = SYSTEM_LABELS.get(row.get("method_id", ""))
        if expected is None or row.get("method") != expected:
            violations.append(
                {
                    "context": source.as_posix(),
                    "line": line,
                    "unscoped_name": row.get("method"),
                    "expected": expected or "known method_id",
                }
            )
    return len(rows)


def mandatory_omissions(coverage: Iterable[dict[str, Any]]) -> list[str]:
    covered = {entry["scope"] for entry in coverage}
    return [root for root in MANDATORY_ROOTS if root not in covered]


def fault_tests() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def record(name: str, passed: bool) -> None:
        results.append({"name": name, "passed": passed})

    sample: list[dict[str, Any]] = []
    add_violations(sample, "tracked_table", r"Re-FORC & 72.0", strict_murac=True)
    record("tracked table bare Re-FORC fails", bool(sample))
    synthetic = [{"scope": root} for root in MANDATORY_ROOTS if root != "05_REPRODUCIBILITY"]
    record("removing 05 coverage fails", mandatory_omissions(synthetic) == ["05_REPRODUCIBILITY"])
    record("literature native name allowed", is_literature_context("paper/references.bib"))
    record(
        "legacy is explicit and outside current graph",
        legacy_reason("05_REPRODUCIBILITY/source/paper/source_data/old.json") is not None,
    )
    sample = []
    add_violations(sample, "empirical.pdf", "MuRAC 73.0", strict_murac=True)
    record("PDF empirical bare name fails", bool(sample))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.package_root.resolve()
    mapping_path = root / "REVISION_CONTROL/BASELINE_NAMING_MAP.csv"
    with mapping_path.open(encoding="utf-8", newline="") as handle:
        mappings = list(csv.DictReader(handle))
    if len(mappings) != 6:
        raise ValueError(f"expected six naming contracts, found {len(mappings)}")

    violations: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    for scope in MANDATORY_ROOTS:
        scope_root = root / scope
        if not scope_root.is_dir():
            continue
        for path in sorted(scope_root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            legacy = legacy_reason(relative)
            if legacy:
                coverage.append(
                    {
                        "path": relative,
                        "scope": scope,
                        "classification": "legacy",
                        "mode": "explicit_legacy_outside_current_graph",
                        "result": "excluded",
                        "exclusion_reason": legacy,
                    }
                )
                continue
            mode, exclusion = audit_mode(relative, path)
            result = "excluded" if exclusion else "pass"
            entry = {
                "path": relative,
                "scope": scope,
                "classification": "current",
                "mode": mode,
                "result": result,
                "exclusion_reason": exclusion,
            }
            before = len(violations)
            try:
                if not exclusion:
                    if mode == "docx_extracted_reader_facing":
                        add_violations(violations, relative, read_docx(path))
                    elif mode == "pdf_extracted_reader_facing":
                        strict = (
                            scope == "03_SEPARATE_FIGURE_FILES" and path.name != "Figure_1.pdf"
                        )
                        add_pdf_empirical_violations(
                            violations, relative, read_pdf(path), strict_murac=strict
                        )
                    elif mode == "manuscript_segmented":
                        for segment, text in manuscript_segments(read_text_stream(path)):
                            add_violations(violations, f"{relative}:{segment}", text)
                    elif mode == "supplement_segmented":
                        add_violations(
                            violations,
                            relative,
                            remove_reader_native_matrix(read_text_stream(path)),
                        )
                    else:
                        text = read_text_stream(path)
                        if path.suffix.lower() == ".svg":
                            text = remove_svg_metadata(text)
                        if mode == "current_text_claim_scan":
                            add_current_claim_violations(violations, relative, text)
                        else:
                            add_violations(
                                violations,
                                relative,
                                text,
                                strict_murac=mode == "strict_empirical_display",
                            )
            except Exception as exc:  # audit must record unreadable mandatory inputs
                violations.append(
                    {"context": relative, "unscoped_name": "AUDIT_READ_FAILURE", "error": str(exc)}
                )
            if len(violations) > before:
                entry["result"] = "fail"
            coverage.append(entry)

    curve_candidates = (
        "04_SOURCE_DATA_AND_AUDIT/source_data/all_learned_policy_operating_curves_v5.csv",
        "04_SOURCE_DATA_AND_AUDIT/source_data/figure3_policy_frontiers_source.csv",
        "02_EDITABLE_LATEX_SOURCE/figures/figure3_policy_frontiers_source.csv",
        "05_REPRODUCIBILITY/source/paper/figures/figure3_policy_frontiers_source.csv",
        "05_REPRODUCIBILITY/source/paper/source_data/current/all_learned_policy_operating_curves_v5.csv",
    )
    system_candidates = (
        "04_SOURCE_DATA_AND_AUDIT/source_data/figure5_systems_source.csv",
        "02_EDITABLE_LATEX_SOURCE/figures/figure5_systems_source.csv",
        "05_REPRODUCIBILITY/source/paper/figures/figure5_systems_source.csv",
        "05_REPRODUCIBILITY/source/paper/source_data/current/figure5_systems_source.csv",
    )
    curve_rows: dict[str, int] = {}
    system_rows: dict[str, int] = {}
    for relative in curve_candidates:
        path = root / relative
        if path.is_file():
            curve_rows[relative] = audit_curve_source(path, mappings, violations)
    for relative in system_candidates:
        path = root / relative
        if path.is_file():
            system_rows[relative] = audit_system_source(path, violations)

    omissions = mandatory_omissions(coverage)
    tests = fault_tests()
    fault_failures = [test["name"] for test in tests if not test["passed"]]
    status = "pass" if not violations and not omissions and not fault_failures else "fail"
    report = {
        "status": status,
        "mapping_count": len(mappings),
        "mandatory_roots": list(MANDATORY_ROOTS),
        "mandatory_scope_omission_count": len(omissions),
        "mandatory_scope_omissions": omissions,
        "coverage_file_count": len(coverage),
        "coverage": coverage,
        "curve_source_rows_checked_by_file": curve_rows,
        "system_source_rows_checked_by_file": system_rows,
        "citation_context_rule": (
            "native names are allowed in literature/native-method contexts; current empirical "
            "display labels must use the adaptation-scoped naming contract"
        ),
        "fault_test_count": len(tests),
        "fault_test_failure_count": len(fault_failures),
        "fault_tests": tests,
        "violation_count": len(violations),
        "violations": violations,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "coverage"}))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Audit the separation between the empirical controller and oracle diagnostics."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def add_check(
    checks: list[dict[str, Any]], name: str, passed: bool, evidence: str
) -> None:
    checks.append({"name": name, "passed": passed, "evidence": evidence})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.package_root.resolve()
    source = root / "05_REPRODUCIBILITY/source"

    train_path = source / "src/murac/training/train.py"
    targets_path = source / "src/murac/labels/training_targets.py"
    train = train_path.read_text(encoding="utf-8")
    targets = targets_path.read_text(encoding="utf-8")
    checks: list[dict[str, Any]] = []

    add_check(
        checks,
        "primary_training_description_is_open_loop",
        "open-loop-surrogate controller" in train
        and "Bellman-value predictor" not in train,
        train_path.relative_to(root).as_posix(),
    )
    add_check(
        checks,
        "empirical_bellman_target_label_removed",
        "empirical Bellman targets" not in targets,
        targets_path.relative_to(root).as_posix(),
    )
    add_check(
        checks,
        "realized_suffix_oracle_is_primary_api",
        "def build_realized_suffix_oracle_targets(" in targets,
        targets_path.relative_to(root).as_posix(),
    )
    legacy_alias_match = re.search(
        r"def build_realized_bellman_targets\([\s\S]+?deprecated legacy alias",
        targets,
        flags=re.IGNORECASE,
    )
    add_check(
        checks,
        "old_target_name_is_deprecated_alias_only",
        legacy_alias_match is not None,
        "The old public name remains callable only for archived-config compatibility.",
    )
    add_check(
        checks,
        "legacy_config_key_is_explicitly_quarantined",
        'if "bellman" in config:' in train
        and "legacy compatibility" in train.lower()
        and '"bellman_legacy_compatibility"' in train,
        train_path.relative_to(root).as_posix(),
    )

    v4_root = source / "configs/experiment/major_revision_v4"
    v4_files = sorted(v4_root.rglob("*.yaml"))
    bellman_occurrences: list[dict[str, Any]] = []
    primary_controllers: list[dict[str, Any]] = []
    for path in v4_files:
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), start=1):
            if "bellman" in line.lower():
                bellman_occurrences.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "line": line_number,
                        "text": line.strip(),
                    }
                )
        if path.name in {"m3_controller_qwen_v4.yaml", "m3_controller_deepseek_v4.yaml"}:
            primary_controllers.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "has_top_level_utility": bool(re.search(r"(?m)^utility:\s*$", text)),
                }
            )
    add_check(
        checks,
        "v4_configs_use_no_bellman_namespace",
        not bellman_occurrences,
        f"checked {len(v4_files)} version-4 YAML files",
    )
    add_check(
        checks,
        "primary_v4_controllers_use_utility_namespace",
        len(primary_controllers) == 2
        and all(row["has_top_level_utility"] for row in primary_controllers),
        json.dumps(primary_controllers, sort_keys=True),
    )

    legacy_protocol = source / "docs/RESEARCH_PROTOCOL_AMENDMENT_v2.md"
    legacy_text = legacy_protocol.read_text(encoding="utf-8")
    add_check(
        checks,
        "historical_protocol_is_marked_superseded",
        "SUPERSEDED LEGACY RECORD" in legacy_text,
        legacy_protocol.relative_to(root).as_posix(),
    )

    diagnostic_files = [
        source / "src/murac/labels/oracle.py",
        source / "src/murac/analysis/oracle_feasibility.py",
        source / "tests/test_oracle.py",
    ]
    diagnostic_occurrences = sum(
        path.read_text(encoding="utf-8").lower().count("bellman")
        for path in diagnostic_files
    )
    add_check(
        checks,
        "bellman_word_is_retained_for_true_clairvoyant_diagnostic",
        diagnostic_occurrences > 0,
        f"{diagnostic_occurrences} occurrences across explicit oracle diagnostic code/tests",
    )

    failures = [check for check in checks if not check["passed"]]
    report = {
        "status": "pass" if not failures else "fail",
        "scope": (
            "Primary empirical training/configuration versus explicitly quarantined "
            "clairvoyant oracle diagnostics and legacy compatibility surfaces"
        ),
        "checks": checks,
        "v4_bellman_occurrences": bellman_occurrences,
        "failure_count": len(failures),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

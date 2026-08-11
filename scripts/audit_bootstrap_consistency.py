"""Check calculation parameters against reader-visible bootstrap statements."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import yaml


def require(text: str, pattern: str, context: str) -> None:
    if re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL) is None:
        raise ValueError(f"missing bootstrap statement in {context}: {pattern}")


def audit(root: Path) -> dict[str, Any]:
    curve_path = root / (
        "04_SOURCE_DATA_AND_AUDIT/source_data/all_learned_policy_operating_curves_v5.csv"
    )
    with curve_path.open(encoding="utf-8", newline="") as handle:
        curves = list(csv.DictReader(handle))
    resamples = {int(row["bootstrap_resamples"]) for row in curves}
    seeds = {int(row["bootstrap_seed"]) for row in curves}
    units = {row["bootstrap_unit"] for row in curves}
    if len(curves) != 204 or resamples != {2000} or seeds != {20260804}:
        raise ValueError("curve artifact bootstrap fields are inconsistent")
    if units != {"item; decoder seeds nested within item"}:
        raise ValueError("curve artifact bootstrap unit is inconsistent")

    source_root = root / "05_REPRODUCIBILITY/source"
    builder = (source_root / "scripts/build_all_policy_curves.py").read_text(encoding="utf-8")
    cluster = (source_root / "src/murac/statistics/cluster_bootstrap.py").read_text(
        encoding="utf-8"
    )
    if "BOOTSTRAP_RESAMPLES = 2000" not in builder or "BOOTSTRAP_SEED = 20260804" not in builder:
        raise ValueError("curve builder constants do not match the artifact")
    require(cluster, r"resamples:\s*int\s*=\s*2000", "cluster_bootstrap.py")
    require(cluster, r"seed:\s*int\s*=\s*20260804", "cluster_bootstrap.py")

    comparison_configs = sorted(
        (source_root / "configs/experiment/corrective_v3").glob(
            "m4_compare_final_*_causal_v3.yaml"
        )
    )
    if len(comparison_configs) != 6:
        raise ValueError(
            f"expected six primary comparison configs, found {len(comparison_configs)}"
        )
    for path in comparison_configs:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if config["bootstrap_resamples"] != 10000 or config["bootstrap_seed"] != 20260804:
            raise ValueError(f"paired comparison bootstrap mismatch: {path}")

    main = (root / "02_EDITABLE_LATEX_SOURCE/main.tex").read_text(encoding="utf-8")
    supplement = (root / "02_EDITABLE_LATEX_SOURCE/supplement.tex").read_text(
        encoding="utf-8"
    )
    protocol = (root / "REVISION_CONTROL/OPERATING_CURVE_PROTOCOL.md").read_text(
        encoding="utf-8"
    )
    if "Each interval uses 10,000" in supplement:
        raise ValueError("supplement still overgeneralizes the 10,000-replicate protocol")
    require(main, r"paired primary table analyses.*10,000 replicates", "main Methods")
    require(main, r"operating-curve intervals.*2,000", "main Methods")
    require(main, r"Error bars.*2,000 replicates", "Figure 3 caption")
    require(supplement, r"Paired primary-table.*10,000 samples", "supplement statistics")
    require(supplement, r"operating-curve intervals use\s*2,000", "supplement statistics")
    if supplement.count("2,000-replicate") + supplement.count("2,000 replicates") < 6:
        raise ValueError("not all supplementary curve captions expose the 2,000 protocol")
    require(
        protocol,
        r"Accuracy, reasoning-token, total-token.*2,000 resamples, seed 20260804",
        "operating-curve protocol",
    )

    return {
        "status": "pass",
        "selected_path": "A",
        "curve_protocol": {
            "point_count": len(curves),
            "resamples": 2000,
            "seed": 20260804,
            "unit": "item; decoder seeds nested within item",
            "metrics": [
                "accuracy", "reasoning_tokens", "total_tokens", "four event rates"
            ],
        },
        "paired_primary_protocol": {
            "config_count": len(comparison_configs),
            "resamples": 10000,
            "seed": 20260804,
        },
        "reader_visible_files_checked": [
            "02_EDITABLE_LATEX_SOURCE/main.tex",
            "02_EDITABLE_LATEX_SOURCE/supplement.tex",
            "REVISION_CONTROL/OPERATING_CURVE_PROTOCOL.md",
        ],
        "unqualified_each_interval_10000_count": supplement.count("Each interval uses 10,000"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.package_root.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

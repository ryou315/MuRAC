"""Migrate legacy non-finite system-row sentinels to strict JSON nulls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(value: Any, path: tuple[str, ...] = ()) -> tuple[Any, list[str]]:
    replacements: list[str] = []
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        undefined_fields: list[str] = []
        for key, child in value.items():
            normalized, child_paths = normalize(child, (*path, str(key)))
            output[str(key)] = normalized
            replacements.extend(child_paths)
            if isinstance(child, float) and not math.isfinite(child):
                undefined_fields.append(str(key))
        for field in undefined_fields:
            output[f"{field}_defined"] = False
            output[f"{field}_undefined_reason"] = "no_continuation_action_available"
        if undefined_fields:
            output["metric_defined"] = False
            output["undefined_reason"] = "no_continuation_action_available"
        return output, replacements
    if isinstance(value, list):
        output_list = []
        for index, child in enumerate(value):
            normalized, child_paths = normalize(child, (*path, str(index)))
            output_list.append(normalized)
            replacements.extend(child_paths)
        return output_list, replacements
    if isinstance(value, float) and not math.isfinite(value):
        return None, [".".join(path)]
    return value, replacements


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.package_root.resolve()
    records = []
    for path in sorted(root.rglob("*.jsonl")):
        before = sha256(path)
        output_lines = []
        replacements = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                normalized, paths = normalize(value)
                replacements.extend(f"line:{line_number}:{item}" for item in paths)
                output_lines.append(
                    json.dumps(
                        normalized,
                        ensure_ascii=False,
                        sort_keys=True,
                        allow_nan=False,
                    )
                )
        if not replacements:
            continue
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
        os.replace(temporary, path)
        records.append(
            {
                "file": path.relative_to(root).as_posix(),
                "before_sha256": before,
                "after_sha256": sha256(path),
                "replacement_count": len(replacements),
                "replacement_paths": replacements,
                "replacement_value": None,
                "metric_defined": False,
                "undefined_reason": "no_continuation_action_available",
            }
        )
    report = {
        "status": "ok",
        "package_root": root.name,
        "changed_file_count": len(records),
        "replacement_count": sum(record["replacement_count"] for record in records),
        "files": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

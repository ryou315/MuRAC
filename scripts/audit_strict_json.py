"""Fail on non-standard JSON constants in package JSON and JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NoReturn


def reject_constant(value: str) -> NoReturn:
    raise ValueError(f"non-standard JSON constant: {value}")


def parse_json(path: Path) -> int:
    json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    return 1


def parse_jsonl(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                json.loads(line, parse_constant=reject_constant)
            except Exception as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.package_root.resolve()
    json_files = sorted(root.rglob("*.json"))
    jsonl_files = sorted(root.rglob("*.jsonl"))
    json_documents = sum(parse_json(path) for path in json_files)
    jsonl_records = sum(parse_jsonl(path) for path in jsonl_files)
    print(
        json.dumps(
            {
                "status": "pass",
                "json_files": json_documents,
                "jsonl_files": len(jsonl_files),
                "jsonl_records": jsonl_records,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

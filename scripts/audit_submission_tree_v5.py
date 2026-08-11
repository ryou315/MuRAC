"""Audit a submission tree for credentials, caches, and restricted GPQA payloads."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

TEXT_SUFFIXES = {
    "",
    ".bib",
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".jsonl",
    ".log",
    ".md",
    ".py",
    ".sha256",
    ".tex",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
FORBIDDEN_DIRECTORY_PARTS = {".git", ".codex_qa", "__pycache__", ".venv", "node_modules"}
FORBIDDEN_FILE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519"}
FORBIDDEN_KEY_SUFFIXES = {".key", ".p12", ".pem", ".pfx"}
SECRET_PATTERNS = {
    "Hugging Face access token": re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{20,}"),
    "OpenAI-style secret": re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),
    "GitHub access token": re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}"),
    "AWS access key": re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
    "Bearer credential": re.compile(r"\bBearer\s+[A-Za-z0-9._~-]{20,}", re.IGNORECASE),
    "private key material": re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"),
}
RESTRICTED_GPQA_KEYS = {
    "answer",
    "choices",
    "correct_answer",
    "final_answer",
    "generated_text",
    "generation",
    "gold_answer",
    "options",
    "problem",
    "prompt",
    "question",
    "reasoning_text",
    "solution",
    "stop_answer",
}
RESTRICTED_GPQA_PATH_TERMS = {
    "generation",
    "generations",
    "m1_records",
    "prompts",
    "questions",
    "raw",
    "trajectories",
    "trajectory_records",
}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def nested_keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key).lower()
            yield from nested_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from nested_keys(child)


def restricted_gpqa_keys(path: Path) -> set[str]:
    if path.suffix.lower() == ".jsonl":
        found = set()
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    found.update(set(nested_keys(json.loads(line))) & RESTRICTED_GPQA_KEYS)
        return found
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        return set(nested_keys(value)) & RESTRICTED_GPQA_KEYS
    return set()


def audit_tree(root: Path) -> dict[str, Any]:
    root = root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    failures: list[dict[str, Any]] = []
    files = sorted(path for path in root.rglob("*") if path.is_file())
    text_file_count = 0
    text_bytes_scanned = 0
    gpqa_json_file_count = 0
    for path in files:
        relative = path.relative_to(root)
        lower_parts = {part.lower() for part in relative.parts}
        lower_name = path.name.lower()
        if lower_parts & FORBIDDEN_DIRECTORY_PARTS:
            failures.append({"path": relative.as_posix(), "reason": "forbidden directory"})
        if lower_name in FORBIDDEN_FILE_NAMES or path.suffix.lower() in FORBIDDEN_KEY_SUFFIXES:
            failures.append({"path": relative.as_posix(), "reason": "credential-like file"})

        gpqa_path = "gpqa" in relative.as_posix().lower()
        path_tokens = {
            token
            for part in relative.parts
            for token in re.split(r"[^a-z0-9_]+", part.lower())
            if token
        }
        if gpqa_path and path_tokens & RESTRICTED_GPQA_PATH_TERMS:
            failures.append(
                {"path": relative.as_posix(), "reason": "restricted GPQA raw-record path"}
            )
        if gpqa_path and path.suffix.lower() in {".json", ".jsonl"}:
            gpqa_json_file_count += 1
            keys = restricted_gpqa_keys(path)
            if keys:
                failures.append(
                    {
                        "path": relative.as_posix(),
                        "reason": "restricted GPQA payload keys",
                        "keys": sorted(keys),
                    }
                )

        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text_file_count += 1
        text_bytes_scanned += path.stat().st_size
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, start=1):
                for label, pattern in SECRET_PATTERNS.items():
                    if pattern.search(line):
                        failures.append(
                            {
                                "path": relative.as_posix(),
                                "line": line_number,
                                "reason": label,
                                "matched_value_redacted": True,
                            }
                        )
    return {
        "status": "pass" if not failures else "fail",
        "root": str(root),
        "file_count": len(files),
        "text_file_count": text_file_count,
        "text_bytes_scanned": text_bytes_scanned,
        "gpqa_json_file_count": gpqa_json_file_count,
        "failure_count": len(failures),
        "failures": failures,
        "policy": {
            "secret_patterns": sorted(SECRET_PATTERNS),
            "restricted_gpqa_keys": sorted(RESTRICTED_GPQA_KEYS),
            "restricted_gpqa_path_terms": sorted(RESTRICTED_GPQA_PATH_TERMS),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit_tree(args.root)
    if args.report is not None:
        write_json(args.report, report)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

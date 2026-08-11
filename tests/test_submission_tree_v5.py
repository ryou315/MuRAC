from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_submission_tree_v5 import audit_tree


def test_aggregate_gpqa_rows_are_allowed(tmp_path: Path) -> None:
    path = tmp_path / "analysis/gpqa-diamond/policy_rows.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "item_id": "gpqa-hash-only",
                "correct": True,
                "reasoning_tokens": 128,
                "total_tokens": 129,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = audit_tree(tmp_path)
    assert report["status"] == "pass"
    assert report["gpqa_json_file_count"] == 1


def test_gpqa_question_payload_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "gpqa/records.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"item_id": "hash", "question": "restricted"}) + "\n")
    report = audit_tree(tmp_path)
    assert report["status"] == "fail"
    assert report["failures"][0]["reason"] == "restricted GPQA payload keys"
    assert report["failures"][0]["keys"] == ["question"]


def test_secret_is_reported_without_value(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("token=hf_" + "A" * 30 + "\n", encoding="utf-8")
    report = audit_tree(tmp_path)
    assert report["status"] == "fail"
    assert report["failure_count"] == 1
    failure = report["failures"][0]
    assert failure["reason"] == "Hugging Face access token"
    assert failure["matched_value_redacted"] is True
    assert "hf_" not in json.dumps(failure)


def test_private_key_and_environment_file_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("-----BEGIN " + "PRIVATE KEY-----\n", encoding="utf-8")
    report = audit_tree(tmp_path)
    assert report["status"] == "fail"
    assert {failure["reason"] for failure in report["failures"]} == {
        "credential-like file",
        "private key material",
    }


def test_forbidden_cache_directory_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / ".codex_qa/render.txt"
    path.parent.mkdir(parents=True)
    path.write_text("temporary\n", encoding="utf-8")
    report = audit_tree(tmp_path)
    assert report["status"] == "fail"
    assert report["failures"] == [
        {"path": ".codex_qa/render.txt", "reason": "forbidden directory"}
    ]

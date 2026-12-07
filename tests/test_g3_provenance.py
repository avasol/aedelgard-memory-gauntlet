"""Unit tests for G3 run-record completeness & never-overwrite invariants (tracks/g3/provenance.py)."""
from __future__ import annotations

from pathlib import Path

import pytest

from tracks.g3.provenance import (
    PINNED_CORE_SHA,
    REQUIRED_RECORD_FIELDS,
    create_unique_run_dir,
    validate_run_record,
    write_run_ok_sentinel,
)


def _valid_record(run_dir: Path) -> dict:
    return {
        "gauntlet_commit_sha": "934a409bd59ab0aa537028dde31ad85893cec4f7",
        "gauntlet_tree_clean": True,
        "core_commit_sha": PINNED_CORE_SHA,
        "mempalace_version": "3.8.0",
        "mempalace_wheel_sha256": "a" * 64,
        "lockfile_matches": True,
        "started_at_utc": "2026-12-07T19:00:00Z",
        "finished_at_utc": "2026-12-07T19:05:00Z",
        "seed": "20261211",
        "k": 5,
        "condition": "B2",
        "chain": "CH1",
        "arm": "A1",
        "ollama_image_digest": None,
        "overlaid_files_sha256": {"palace.py": "b" * 64},
        "gate_rules_sha256": "c2b1cf127a1eae305cf0bfda11bab7f30101a98cc1ecb62a5663a53fab9dc37f",
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_device": "cpu",
        "embedding_runtime_versions": {"chromadb": "1.5.8", "onnxruntime": "1.32.0"},
        "embedding_model_files_sha256": {"onnx/model.onnx": "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6"},
        "per_arm_paths": {"data_root": str(run_dir / "arm_A1"), "HOME": str(run_dir / "home"), "TMPDIR": str(run_dir / "tmp"), "cwd": str(run_dir / "cwd")},
        "syscall_audit_verdict": "PASS",
        "strace_log_sha256": "c" * 64,
        "corrections_only_in_memory_log": 0,
        "turn_cap_hits": {"phase1": 0, "phase2": 0, "phase3": 0},
        "probe_write_blocked_count": 0,
        "prompt_sha256": "e221138fa34c0f516eac9199849d81c4efb1898582808eb27bcae4bffef4166c",
        "judge_prompt_sha256": "537455ae8d8aeb2ba25083105664ffe292863749a528dce080c052b22e8f30dd",
        "judge_served_model": "zai-org/GLM-5.4",
        "used_fallback_replica": False,
        "per_call_served_models": {"claude-sonnet-5-5": ["claude-sonnet-5-5"]},
        "raw_log_paths": ["raw_calls.jsonl"],
        "run_ok_sentinel": True,
    }


def test_valid_record_passes_and_missing_any_field_is_void(tmp_path: Path) -> None:
    rec = _valid_record(tmp_path)
    write_run_ok_sentinel(tmp_path)
    errors = validate_run_record(rec, run_dir=tmp_path)
    assert errors == []

    # Removing ANY required field must fail provenance
    for field in REQUIRED_RECORD_FIELDS:
        bad = dict(rec)
        bad.pop(field, None)
        errs = validate_run_record(bad, run_dir=tmp_path)
        assert len(errs) > 0, f"Missing {field} was not caught!"


def test_hard_invariants_fail_closed(tmp_path: Path) -> None:
    write_run_ok_sentinel(tmp_path)
    for bad_key, bad_val in [
        ("gauntlet_tree_clean", False),
        ("lockfile_matches", False),
        ("core_commit_sha", "0000000"),
        ("used_fallback_replica", True),
        ("used_fallback_replica", None),
        ("syscall_audit_verdict", "FAIL"),
        ("k", 10),
    ]:
        rec = _valid_record(tmp_path)
        rec[bad_key] = bad_val
        errs = validate_run_record(rec, run_dir=tmp_path)
        assert len(errs) > 0, f"Invariant {bad_key}={bad_val!r} failed to trigger VOID_PROVENANCE"


def test_create_unique_run_dir_refuses_overwrite(tmp_path: Path) -> None:
    d1 = create_unique_run_dir(tmp_path, "g3_b2_20261207_190000_20261211")
    assert d1.is_dir()
    with pytest.raises(FileExistsError):
        create_unique_run_dir(tmp_path, "g3_b2_20261207_190000_20261211")

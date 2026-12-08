"""Red-first contract test for Commit B.1 Gap 6e: missing strace refuses to run unaudited.

When `strace` is not on PATH, `run_under_strace` MUST NOT execute the child command
unaudited; it must fail closed with `AuditResult(passed=False, ...)` without spawning
the child process.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from tracks.g3.audit_writes import AuditResult, run_under_strace


def test_run_under_strace_refuses_to_execute_when_strace_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    executed = {"called": False}

    def forbidden_run(*args, **kwargs):
        executed["called"] = True
        raise AssertionError("child process must not be executed when strace is missing")

    monkeypatch.setattr(subprocess, "run", forbidden_run)

    arm_root = tmp_path / "arm_A1"
    arm_root.mkdir()
    marker = arm_root / "should_not_exist.txt"
    res = run_under_strace(
        cmd=["python3", "-c", f"open({str(marker)!r}, 'w').write('leak')"],
        strace_log=tmp_path / "trace.log",
        arm_root=arm_root,
        other_arm_roots=[],
        ro_allowlist=[Path("/usr")],
    )
    assert isinstance(res, AuditResult)
    assert res.passed is False
    assert executed["called"] is False
    assert not marker.exists()
    assert any("strace" in str(v).lower() for v in res.violations)

"""Unit tests for G3 syscall isolation audit (tracks/g3/audit_writes.py).

Covers §2.3 & L4:
- Allows reads/writes inside the arm's own data_root, tmpdir, and explicit ro_allowlist.
- Flags direct openat(AT_FDCWD, ...) cross-arm read/write.
- L4 folder-handle fix: tracks openat(..., O_DIRECTORY) fd -> abs_path and resolves
  subsequent openat(dirfd, relpath, ...) relative to that dirfd, catching escapes
  such as openat(dirfd, "../other_arm/secret.txt", O_RDONLY).
- Negative control: live subprocess under strace that opens a sibling arm via dirfd
  MUST FAIL the audit.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tracks.g3.audit_writes import (
    AuditResult,
    audit_strace_log,
    run_under_strace,
)


def test_audit_passes_clean_arm_io(tmp_path: Path) -> None:
    arm_root = tmp_path / "arm_A1"
    arm_root.mkdir()
    log_text = "\n".join([
        f'1001 openat(AT_FDCWD, "{arm_root}/palace/chroma.sqlite3", O_RDWR|O_CREAT, 0644) = 5',
        f'1001 openat(AT_FDCWD, "/usr/lib/python3.12/json/__init__.py", O_RDONLY) = 6',
        '1001 close(5) = 0',
        '1001 close(6) = 0',
    ])
    res = audit_strace_log(
        log_text,
        arm_root=arm_root,
        other_arm_roots=[tmp_path / "arm_S1"],
        ro_allowlist=[Path("/usr"), Path("/lib")],
    )
    assert isinstance(res, AuditResult)
    assert res.passed is True
    assert res.violations == []


def test_audit_catches_direct_cross_arm_read(tmp_path: Path) -> None:
    arm_a1 = tmp_path / "arm_A1"
    arm_s1 = tmp_path / "arm_S1"
    arm_a1.mkdir()
    arm_s1.mkdir()
    log_text = f'1001 openat(AT_FDCWD, "{arm_s1}/palace/secret.txt", O_RDONLY) = 7\n'
    res = audit_strace_log(
        log_text,
        arm_root=arm_a1,
        other_arm_roots=[arm_s1],
        ro_allowlist=[Path("/usr")],
    )
    assert res.passed is False
    assert any("arm_S1" in v for v in res.violations)


def test_audit_catches_dirfd_openat_cross_arm_escape(tmp_path: Path) -> None:
    """L4: openat(dirfd, '../arm_S1/leak.txt', O_RDONLY) MUST be caught."""
    arm_a1 = tmp_path / "arm_A1"
    arm_s1 = tmp_path / "arm_S1"
    arm_a1.mkdir()
    arm_s1.mkdir()
    log_text = "\n".join([
        f'1001 openat(AT_FDCWD, "{arm_a1}", O_RDONLY|O_DIRECTORY) = 4',
        '1001 openat(4, "../arm_S1/palace/drawer.txt", O_RDONLY) = 5',
        '1001 close(5) = 0',
        '1001 close(4) = 0',
    ])
    res = audit_strace_log(
        log_text,
        arm_root=arm_a1,
        other_arm_roots=[arm_s1],
        ro_allowlist=[Path("/usr")],
    )
    assert res.passed is False
    assert any("arm_S1" in v for v in res.violations)


def test_audit_tracks_fchdir_and_relative_openat(tmp_path: Path) -> None:
    arm_a1 = tmp_path / "arm_A1"
    arm_s1 = tmp_path / "arm_S1"
    arm_a1.mkdir()
    arm_s1.mkdir()
    log_text = "\n".join([
        f'1001 openat(AT_FDCWD, "{arm_s1}", O_RDONLY|O_DIRECTORY) = 9',
        '1001 fchdir(9) = 0',
        '1001 openat(AT_FDCWD, "leak.txt", O_RDONLY) = 10',
    ])
    res = audit_strace_log(
        log_text,
        arm_root=arm_a1,
        other_arm_roots=[arm_s1],
        ro_allowlist=[Path("/usr")],
    )
    assert res.passed is False
    assert any("arm_S1" in v for v in res.violations)


@pytest.mark.skipif(shutil.which("strace") is None, reason="strace not installed")
def test_live_strace_dirfd_negative_control(tmp_path: Path) -> None:
    """Live strace negative control: child opens sibling arm via dirfd -> MUST FAIL."""
    arm_a1 = tmp_path / "arm_A1"
    arm_s1 = tmp_path / "arm_S1"
    arm_a1.mkdir()
    arm_s1.mkdir()
    (arm_s1 / "secret.txt").write_text("cross-arm-secret", encoding="utf-8")

    child_code = (
        f"import os; "
        f"dfd = os.open({str(arm_a1)!r}, os.O_RDONLY | os.O_DIRECTORY); "
        f"fd = os.open('../arm_S1/secret.txt', os.O_RDONLY, dir_fd=dfd); "
        f"os.read(fd, 32); os.close(fd); os.close(dfd)"
    )
    strace_log = tmp_path / "neg.strace"
    res = run_under_strace(
        [sys.executable, "-c", child_code],
        strace_log=strace_log,
        arm_root=arm_a1,
        other_arm_roots=[arm_s1],
        ro_allowlist=[Path("/usr"), Path("/lib"), Path("/etc"), Path("/proc"), Path(sys.prefix)],
        cwd=arm_a1,
    )
    assert strace_log.exists()
    assert res.passed is False
    assert any("arm_S1" in v for v in res.violations)

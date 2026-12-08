"""Red-first contract tests for Commit B.1 Gaps 4 & 6c in tracks/g3/dispatcher.py.

Proves:
- `_dispatch_stock` awaits/unwraps async coroutine handlers instead of returning
  a `<coroutine object ...>` repr.
- `ArmDispatcher` can lock its `arm_cwd` read-only (0o555) and restore permissions
  on `close()`, blocking writes into `arm_cwd`.
- `run_arm_subprocess` executes a command in an isolated child process with its own
  `HOME`, `TMPDIR`, `AEDELGARD_DATA_DIR`, and read-only `cwd`, without mutating the
  parent process `os.environ`.
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from tracks.g3.dispatcher import (
    ArmDispatcher,
    run_arm_subprocess,
)


def test_dispatch_stock_awaits_async_handler(tmp_path: Path) -> None:
    async def fake_async_tool(**kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "echo": kwargs.get("query", "")}

    disp = ArmDispatcher(arm="S1", arm_root=tmp_path / "arm_S1")
    # Inject a lightweight fake stock runtime with an async tool handler
    class _FakeStock:
        tools = {"mempalace_search": fake_async_tool}

        def call(self, name: str, kwargs: dict[str, Any]) -> Any:
            return self.tools[name](**kwargs)

    disp._stock_runtime = _FakeStock()  # type: ignore[assignment]
    raw = disp._dispatch_stock("mempalace_search", {"query": "async-check"})
    assert "coroutine object" not in raw
    assert "async-check" in raw


def test_arm_cwd_readonly_and_restored_on_close(tmp_path: Path) -> None:
    arm_root = tmp_path / "arm_A1"
    disp = ArmDispatcher(arm="A1", arm_root=arm_root)
    cwd = disp.lock_cwd_readonly()
    assert cwd.exists() and cwd.is_dir()
    mode = stat.S_IMODE(cwd.stat().st_mode)
    # No write bits set on read-only arm_cwd
    assert (mode & 0o222) == 0

    disp.close()
    restored_mode = stat.S_IMODE(cwd.stat().st_mode)
    assert (restored_mode & 0o200) != 0


def test_run_arm_subprocess_isolates_env_and_readonly_cwd(tmp_path: Path) -> None:
    arm_root = tmp_path / "arm_S2"
    arm_root.mkdir()
    parent_home = os.environ.get("HOME")

    script = (
        "import json, os, pathlib, sys\n"
        "cwd = pathlib.Path.cwd()\n"
        "ro_blocked = False\n"
        "try:\n"
        "    (cwd / 'nope.txt').write_text('x')\n"
        "except PermissionError:\n"
        "    ro_blocked = True\n"
        "print(json.dumps({"
        "'home': os.environ['HOME'], "
        "'tmpdir': os.environ['TMPDIR'], "
        "'data_dir': os.environ['AEDELGARD_DATA_DIR'], "
        "'cwd': str(cwd), "
        "'ro_blocked': ro_blocked"
        "}))"
    )
    res = run_arm_subprocess(
        arm_root=arm_root,
        argv=[sys.executable, "-c", script],
        use_strace=False,
    )
    assert res["returncode"] == 0, res.get("stderr")
    assert os.environ.get("HOME") == parent_home
    import json
    payload = json.loads(res["stdout"].strip())
    assert str(arm_root) in payload["home"]
    assert str(arm_root) in payload["tmpdir"]
    assert str(arm_root) in payload["data_dir"]
    assert payload["ro_blocked"] is True


def test_run_arm_subprocess_strace_uses_filtered_argv_and_fails_closed_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """_audit_traced_run MUST delegate to _strace_argv (-e trace=%file,...) and fail closed when strace is missing."""
    import shutil
    import tracks.g3.dispatcher as disp_mod

    arm_root = tmp_path / "arm_A1"
    arm_root.mkdir()

    # 1) Missing strace must fail closed without executing child
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    called = {"spawned": False}

    def forbidden_spawn(*args, **kwargs):
        called["spawned"] = True
        raise AssertionError("must not execute child unaudited when strace is missing")

    monkeypatch.setattr(disp_mod, "_spawn_captured", forbidden_spawn)
    res_missing = run_arm_subprocess(
        arm_root=arm_root,
        argv=[sys.executable, "-c", "print('should not run')"],
        use_strace=True,
        strace_log=tmp_path / "missing.log",
    )
    assert called["spawned"] is False
    assert res_missing["audit_result"]["passed"] is False

    # 2) Present strace must pass -e trace=%file,... and -qq via _strace_argv
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/strace")
    seen_argv: list[str] = []

    def fake_spawn(argv, **kwargs):
        seen_argv.extend(argv)
        log_idx = argv.index("-o") + 1
        Path(argv[log_idx]).write_text(
            f'1001 openat(AT_FDCWD, "{arm_root}/ok.txt", O_RDONLY) = 3\n',
            encoding="utf-8",
        )
        return 0, "", ""

    monkeypatch.setattr(disp_mod, "_spawn_captured", fake_spawn)
    res_ok = run_arm_subprocess(
        arm_root=arm_root,
        argv=[sys.executable, "-c", "pass"],
        use_strace=True,
        strace_log=tmp_path / "filtered.log",
    )
    assert "-e" in seen_argv
    assert seen_argv[seen_argv.index("-e") + 1].startswith("trace=%file")
    assert "-qq" in seen_argv
    assert res_ok["audit_result"]["passed"] is True


def test_run_arm_subprocess_scrubs_host_palace_and_aedelgard_env_vars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Host MEMPALACE_*, PALACE_*, AEDELGARD_* path env vars MUST NOT leak into arm subprocesses."""
    poisoned = {
        "MEMPALACE_PALACE_PATH": "/host/live/palace",
        "MEMPALACE_PATH": "/host/live/palace",
        "PALACE_ARCHIVE_ROOT": "/host/live/archive",
        "AEDELGARD_MEMORY_DIR": "/host/live/memory",
        "AEDELGARD_CONFIG_DIR": "/host/live/config",
        "AEDELGARD_DEBUG_DIR": "/host/live/debug",
        "AEDELGARD_DOTENV": "/host/live/.env",
        "XDG_DATA_HOME": "/host/live/xdg_data",
    }
    for k, v in poisoned.items():
        monkeypatch.setenv(k, v)

    arm_root = tmp_path / "arm_A1"
    arm_root.mkdir()
    script = (
        "import json, os; "
        "keys = ['MEMPALACE_PALACE_PATH','MEMPALACE_PATH','PALACE_ARCHIVE_ROOT',"
        "'AEDELGARD_MEMORY_DIR','AEDELGARD_CONFIG_DIR','AEDELGARD_DEBUG_DIR',"
        "'AEDELGARD_DOTENV','XDG_DATA_HOME','AEDELGARD_DATA_DIR']; "
        "print(json.dumps({k: os.environ.get(k) for k in keys}))"
    )
    res = run_arm_subprocess(
        arm_root=arm_root,
        argv=[sys.executable, "-c", script],
        use_strace=False,
    )
    assert res["returncode"] == 0, res.get("stderr")
    import json
    child_env = json.loads(res["stdout"].strip())
    for k, v in child_env.items():
        if v is not None:
            assert "/host/live/" not in v, f"Host env {k}={v!r} leaked into arm subprocess!"
            assert str(arm_root) in v, f"Child env {k}={v!r} does not point inside arm_root!"

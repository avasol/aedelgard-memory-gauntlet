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

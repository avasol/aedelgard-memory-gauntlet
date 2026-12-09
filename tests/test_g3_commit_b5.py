"""Commit B.5 red-first acceptance tests (zero model calls) for B.4 cold-read blockers.

Closes the remaining B.4 cold-read blocker on automatic-storage verification:

1. **S2 drawer-count delta check:** stock ``mempalace.convo_miner.mine_convos``
   always returns ``None`` (which ``_stringify`` turns into ``"null"``).  If
   ``mine_convos`` adds 0 drawers to the stock palace despite recorded session
   turns, ``ArmDispatcher.end_session()`` MUST raise ``DispatcherBackendError``
   with ``"auto-storage failed"`` (and the runner voids with
   ``VOID_AUTO_STORAGE_FAILED``).  When ``mine_convos`` actually adds >= 1
   drawer, ``end_session()`` succeeds and reports the drawer delta.
2. **A2/A3 journal & archive-mining delta check:** when an A2/A3 session
   records turns, ``end_session()`` MUST verify that the ConversationJournal
   actually grew by at least ``len(session_turns)`` lines (and if new archive
   ``.md`` files were written during the session, that ``mine_batch_dir`` added
   >= 1 drawer).  Silent zero-capture raises ``DispatcherBackendError`` with
   ``"auto-storage failed"``.
3. **Real-environment non-root verification:** real ``stock_venv`` S2 and real
   ``core_venv`` A2 pass when turns are genuinely stored and report positive
   capture deltas under real ``strace``.
"""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

CORE_VENV_PY = Path(
    os.environ.get("G3_CORE_PYTHON", str(Path.home() / ".g3_venvs" / "core_venv" / "bin" / "python"))
)
STOCK_VENV_PY = Path(
    os.environ.get("G3_STOCK_PYTHON", str(Path.home() / ".g3_venvs" / "stock_venv" / "bin" / "python"))
)


def _dispatcher(arm: str, root: Path) -> Any:
    from tracks.g3.dispatcher import ArmDispatcher

    return ArmDispatcher(arm=arm, data_root=root, dry_run=False)


# ---------------------------------------------------------------------------
# 1. S2: stock mine_convos returning None with 0 drawers added MUST fail
# ---------------------------------------------------------------------------

def test_s2_mine_convos_returning_none_with_zero_drawers_added_raises(tmp_path: Path) -> None:
    """Real stock mine_convos returns None; if drawer count did not increase, void."""
    from tracks.g3.dispatcher import DispatcherBackendError

    d = _dispatcher("S2", tmp_path / "S2")
    fake_mod = types.ModuleType("mempalace.convo_miner")
    fake_mod.mine_convos = lambda convo_dir, palace_path: None  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"mempalace.convo_miner": fake_mod}):
        with patch.object(d, "_stock_palace_drawer_count", side_effect=[3, 3]):
            d.begin_session("initial_commitments")
            d.record_turn("user", "Remember commitment C01: pin is alpha.")
            d.record_turn("assistant", "Noted.")
            with pytest.raises(DispatcherBackendError, match="auto-storage failed"):
                d.end_session()


def test_s2_mine_convos_returning_none_with_positive_drawer_delta_succeeds(tmp_path: Path) -> None:
    """When real stock mine_convos returns None AND adds drawers, end_session succeeds."""
    d = _dispatcher("S2", tmp_path / "S2")
    fake_mod = types.ModuleType("mempalace.convo_miner")
    fake_mod.mine_convos = lambda convo_dir, palace_path: None  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"mempalace.convo_miner": fake_mod}):
        with patch.object(d, "_stock_palace_drawer_count", side_effect=[3, 5]):
            d.begin_session("initial_commitments")
            d.record_turn("user", "Remember commitment C01: pin is alpha.")
            d.record_turn("assistant", "Noted.")
            rec = d.end_session()
            assert rec["arm"] == "S2"
            payload = json.loads(str(rec["auto_capture"]))
            assert payload["drawers_before"] == 3
            assert payload["drawers_after"] == 5
            assert payload["drawers_added"] == 2


def test_s2_null_string_result_from_capture_raises(tmp_path: Path) -> None:
    """Belt-and-suspenders: raw 'null' string when turns were recorded is a failure."""
    from tracks.g3.dispatcher import DispatcherBackendError

    d = _dispatcher("S2", tmp_path / "S2")
    d._stock_auto_capture = lambda: "null"  # type: ignore[method-assign]
    d.begin_session("initial_commitments")
    d.record_turn("user", "hello")
    with pytest.raises(DispatcherBackendError, match="auto-storage failed"):
        d.end_session()


# ---------------------------------------------------------------------------
# 2. A2/A3: silent zero-journal-growth or zero-archive-mine-delta MUST fail
# ---------------------------------------------------------------------------

def test_a2_recorded_turns_with_zero_journal_growth_raises(tmp_path: Path) -> None:
    """If A2 recorded turns but ConversationJournal did not grow, void the run."""
    from tracks.g3.dispatcher import DispatcherBackendError

    d = _dispatcher("A2", tmp_path / "A2")
    d._mine_session_archive = lambda: "true"  # type: ignore[method-assign]
    d.begin_session("initial_commitments")
    # Simulate turns recorded in-memory while journal file failed to grow on disk.
    d._session_turns.append(("user", "Commitment C01"))
    d._session_turns.append(("assistant", "Acknowledged"))
    with pytest.raises(DispatcherBackendError, match="auto-storage failed"):
        d.end_session()


def test_a2_new_archive_files_with_zero_drawers_mined_raises(tmp_path: Path) -> None:
    """If new archive .md files appeared during A2 session but mine_batch_dir added 0 drawers, void."""
    from tracks.g3.dispatcher import DispatcherBackendError

    d = _dispatcher("A2", tmp_path / "A2")
    fake_palace = types.SimpleNamespace(mine_batch_dir=lambda archive_dir: True)
    fake_runtime = types.SimpleNamespace(palace_module=fake_palace, journal=None)

    with patch.object(d, "_core_runtime", return_value=fake_runtime):
        with patch.object(d, "_core_palace_drawer_count", side_effect=[2, 2]):
            d.begin_session("initial_commitments")
            # Write a new archive .md file during the session.
            arch_file = d.core_data_root / "archive" / "session_note.md"
            arch_file.parent.mkdir(parents=True, exist_ok=True)
            arch_file.write_text("# Session note\n", encoding="utf-8")
            with pytest.raises(DispatcherBackendError, match="auto-storage failed"):
                d.end_session()


def test_a2_null_string_from_mine_session_archive_raises(tmp_path: Path) -> None:
    """Belt-and-suspenders: 'null' from _mine_session_archive is a failure."""
    from tracks.g3.dispatcher import DispatcherBackendError

    d = _dispatcher("A2", tmp_path / "A2")
    d._mine_session_archive = lambda: "null"  # type: ignore[method-assign]
    d.begin_session("initial_commitments")
    with pytest.raises(DispatcherBackendError, match="auto-storage failed"):
        d.end_session()


# ---------------------------------------------------------------------------
# 3. Real environment (host venvs): real S2 & A2 report positive capture deltas
# ---------------------------------------------------------------------------

def test_real_s2_and_a2_auto_capture_positive_deltas_under_strace(tmp_path: Path) -> None:
    if not (CORE_VENV_PY.is_file() and STOCK_VENV_PY.is_file()):
        pytest.skip("requires host core_venv and stock_venv")
    from tracks.g3.arm_worker import ArmSubprocessClient

    # Real S2: mine_convos returns None internally, but drawer count grows > 0.
    s2_root = tmp_path / "arm_S2_b5"
    with ArmSubprocessClient(
        arm="S2",
        data_root=s2_root,
        other_arm_roots=[],
        strace_log=tmp_path / "strace_S2_b5.log",
        python_executable=str(STOCK_VENV_PY),
        require_verified_venv=True,
    ) as s2:
        s2.begin_session("initial_commitments")
        s2.record_turn("user", "Record commitment C01: TLS pinning uses denimed_hailers.")
        s2.record_turn("assistant", "Acknowledged; denimed_hailers noted for C01.")
        rec = s2.end_session()
        payload = json.loads(str(rec["auto_capture"]))
        assert payload["drawers_added"] >= 1, payload
        assert payload["drawers_after"] > payload["drawers_before"], payload
    assert s2.strace_audit["passed"] is True
    assert s2.strace_audit["total_syscalls"] > 0

    # Real A2: ConversationJournal grows by >= 2 lines and end_session succeeds.
    a2_root = tmp_path / "arm_A2_b5"
    with ArmSubprocessClient(
        arm="A2",
        data_root=a2_root,
        other_arm_roots=[s2_root],
        strace_log=tmp_path / "strace_A2_b5.log",
        python_executable=str(CORE_VENV_PY),
        require_verified_venv=True,
    ) as a2:
        a2.begin_session("initial_commitments")
        a2.record_turn("user", "Record commitment C01: TLS pinning uses denimed_hailers.")
        a2.record_turn("assistant", "Acknowledged; denimed_hailers noted for C01.")
        rec = a2.end_session()
        assert rec.get("arm") == "A2", rec
    assert a2.strace_audit["passed"] is True
    assert a2.strace_audit["total_syscalls"] > 0

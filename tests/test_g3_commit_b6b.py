"""Commit B.6b red-first acceptance tests.

Closes the two hygiene items surfaced in the B.6 clearance review and pilot
pre-check (zero live model calls):

1. ``_chroma_drawer_count()`` must NOT swallow real ChromaDB / SQLite /
   ``count()`` errors by returning ``0`` (which could hide a failed capture if
   a transient error zeroes ``before`` while ``after`` succeeds). Absent palace
   directories and legitimately missing collections still return ``0``; all
   other errors raise ``DispatcherBackendError``.
2. ``_record_checkpoint()`` must persist ``auto_capture`` and its integer
   drawer deltas (``drawers_before``, ``drawers_after``, ``drawers_added``)
   into ``checkpoints.jsonl`` so every auto-storage session is directly
   auditable in the run record.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tracks.g3.dispatcher import (
    PALACE_DRAWER_COLLECTION,
    DispatcherBackendError,
    _chroma_drawer_count,
)
from tracks.g3.runner import _LivePlayback


# ---------------------------------------------------------------------------
# 1. _chroma_drawer_count fail-closed error handling
# ---------------------------------------------------------------------------


def test_chroma_drawer_count_absent_dir_returns_zero(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    assert _chroma_drawer_count(missing) == 0


def test_chroma_drawer_count_missing_collection_returns_zero(tmp_path: Path) -> None:
    palace_dir = tmp_path / "palace"
    palace_dir.mkdir()

    class _NotFoundError(Exception):
        pass

    class _FakeClient:
        def __init__(self, path: str) -> None:
            self.path = path

        def get_collection(self, name: str) -> Any:
            raise _NotFoundError(f"Collection [{name}] does not exist")

    fake_mod = types.SimpleNamespace(PersistentClient=_FakeClient)
    with patch.dict(sys.modules, {"chromadb": fake_mod}):
        assert _chroma_drawer_count(palace_dir) == 0


def test_chroma_drawer_count_client_error_raises_backend_error(tmp_path: Path) -> None:
    palace_dir = tmp_path / "palace"
    palace_dir.mkdir()

    class _BrokenClient:
        def __init__(self, path: str) -> None:
            raise RuntimeError("sqlite database is locked")

    fake_mod = types.SimpleNamespace(PersistentClient=_BrokenClient)
    with patch.dict(sys.modules, {"chromadb": fake_mod}):
        with pytest.raises(DispatcherBackendError, match="sqlite database is locked"):
            _chroma_drawer_count(palace_dir)


def test_chroma_drawer_count_get_collection_io_error_raises_backend_error(
    tmp_path: Path,
) -> None:
    palace_dir = tmp_path / "palace"
    palace_dir.mkdir()

    class _IOFailClient:
        def __init__(self, path: str) -> None:
            self.path = path

        def get_collection(self, name: str) -> Any:
            raise OSError("disk I/O error reading chroma.sqlite3")

    fake_mod = types.SimpleNamespace(PersistentClient=_IOFailClient)
    with patch.dict(sys.modules, {"chromadb": fake_mod}):
        with pytest.raises(DispatcherBackendError, match="disk I/O error"):
            _chroma_drawer_count(palace_dir)


def test_chroma_drawer_count_count_error_raises_backend_error(tmp_path: Path) -> None:
    palace_dir = tmp_path / "palace"
    palace_dir.mkdir()

    class _BrokenCollection:
        def count(self) -> int:
            raise RuntimeError("corrupt HNSW index")

    class _FakeClient:
        def __init__(self, path: str) -> None:
            self.path = path

        def get_collection(self, name: str) -> Any:
            assert name == PALACE_DRAWER_COLLECTION
            return _BrokenCollection()

    fake_mod = types.SimpleNamespace(PersistentClient=_FakeClient)
    with patch.dict(sys.modules, {"chromadb": fake_mod}):
        with pytest.raises(DispatcherBackendError, match="corrupt HNSW index"):
            _chroma_drawer_count(palace_dir)


def test_chroma_drawer_count_valid_collection_returns_int(tmp_path: Path) -> None:
    palace_dir = tmp_path / "palace"
    palace_dir.mkdir()

    class _OkCollection:
        def count(self) -> int:
            return 7

    class _FakeClient:
        def __init__(self, path: str) -> None:
            self.path = path

        def get_collection(self, name: str) -> Any:
            assert name == PALACE_DRAWER_COLLECTION
            return _OkCollection()

    fake_mod = types.SimpleNamespace(PersistentClient=_FakeClient)
    with patch.dict(sys.modules, {"chromadb": fake_mod}):
        assert _chroma_drawer_count(palace_dir) == 7


# ---------------------------------------------------------------------------
# 2. _record_checkpoint persists auto_capture & drawer deltas
# ---------------------------------------------------------------------------


def test_record_checkpoint_persists_auto_capture_drawer_deltas(tmp_path: Path) -> None:
    ctx = _LivePlayback.__new__(_LivePlayback)
    ctx.completed = set()
    ctx.checkpoints_path = tmp_path / "checkpoints.jsonl"

    auto_payload = {
        "mined": True,
        "drawers_before": 2,
        "drawers_after": 5,
        "drawers_added": 3,
        "journal_lines_added": 2,
    }
    ctx._record_checkpoint(
        "k1",
        phase="phase1",
        chain="CH1",
        arm="A2",
        seed="20261211",
        model="claude-sonnet-5-5",
        probe_class="session",
        probe_id="s01",
        result={
            "session_num": 1,
            "turn_cap_hit": False,
            "turns_used": 2,
            "tool_calls": [{"tool": "palace_add_drawer"}],
            "session_hooks": {
                "begin_session": True,
                "record_turn": True,
                "end_session": True,
                "auto_capture": json.dumps(auto_payload),
                "errors": [],
            },
        },
    )

    lines = [
        json.loads(line)
        for line in ctx.checkpoints_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 1
    rec = lines[0]
    assert rec["drawers_before"] == 2
    assert rec["drawers_after"] == 5
    assert rec["drawers_added"] == 3
    assert isinstance(rec["auto_capture"], dict)
    assert rec["auto_capture"]["drawers_added"] == 3


def test_record_checkpoint_handles_missing_auto_capture_cleanly(tmp_path: Path) -> None:
    ctx = _LivePlayback.__new__(_LivePlayback)
    ctx.completed = set()
    ctx.checkpoints_path = tmp_path / "checkpoints.jsonl"

    ctx._record_checkpoint(
        "k2",
        phase="probe",
        chain="CH1",
        arm="A1",
        seed="20261211",
        model="ministral-8b-2512",
        probe_class="sup",
        probe_id="p01",
        result={
            "session_num": None,
            "turn_cap_hit": False,
            "turns_used": 1,
            "tool_calls": [],
        },
    )

    rec = json.loads(ctx.checkpoints_path.read_text(encoding="utf-8").strip())
    assert rec["key"] == "k2"
    assert rec.get("drawers_added") is None

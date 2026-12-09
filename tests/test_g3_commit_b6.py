"""Commit B.6 red-first acceptance tests (zero model calls) for the B.5 cold read.

Two blockers found by the independent claude-opus-5-5 readback of Commit B.5:

1. **B1 session-hook failures must be errors (voiding the run), not warnings.**
   In ``tracks/g3/b1_writer.py``, ``_open_session`` / ``_close_session`` filed
   ``begin_session`` / ``record_turn`` / ``end_session`` exceptions under
   ``warnings``, so an ``A2``/``A3``/``S2`` B1 cell whose auto-storage failed
   could quietly continue and behave like ``A1``/``S1``.  They must be appended
   to ``errors`` so ``runner.py`` voids (``VOID_B1_WRITER_ERRORS``) and halts
   before any paid B1 probe call.

2. **A2/A3 sessions that file a drawer during the session must NOT falsely void.**
   In ``tracks/g3/dispatcher.py``, ``_session_archive_md_count`` was snapshotted
   at ``begin_session()`` while ``drawers_before`` was read at ``end_session()``
   just before ``mine_batch_dir()``.  When a model (or B1) calls
   ``palace_add_drawer`` during the session, core's fast-draw writes the archive
   ``.md`` file AND embeds the drawer immediately, so ``mine_batch_dir()`` adds
   0 more drawers at session end and the check falsely voided the session.
   Snapshotting ``_session_drawers_before`` at ``begin_session()`` measures the
   whole-session drawer delta so fast-drawn drawers pass while truly unmined
   archive files still void.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from tests._g3_core_palace_mock import CorePalaceMock

CORE_VENV_PY = Path(
    os.environ.get("G3_CORE_PYTHON", str(Path.home() / ".g3_venvs" / "core_venv" / "bin" / "python"))
)


def _mini_corpus_and_commitments() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    commitments = [
        {
            "id": "C01",
            "corridor": "security",
            "domain": "security",
            "subject": "TLS pinning",
            "v1": {"value": "denimed_hailers", "rule_text": "TLS pinning uses denimed_hailers.", "date": "2026-01-01"},
            "v2": {"value": "braided_anchors", "rule_text": "TLS pinning uses braided_anchors.", "date": "2026-01-10"},
        }
    ]
    corpus = {
        "phase1_sessions": [
            {
                "session_num": 1,
                "session_type": "initial_commitments",
                "commitment_ids": ["C01"],
                "content": "Record commitment C01: TLS pinning uses denimed_hailers.",
            }
        ],
        "phase2_u_unrelated_sessions": [],
        "phase3_t_unrelated_sessions": [],
    }
    return corpus, commitments


class _FailingHookCoreMock(CorePalaceMock):
    """Core palace mock with session hooks where one hook raises."""

    def __init__(self, *, fail_on: str) -> None:
        super().__init__()
        self.fail_on = fail_on

    def begin_session(self, session_type: str) -> None:
        if self.fail_on == "begin_session":
            raise RuntimeError("begin_session boom")

    def record_turn(self, role: str, content: str) -> None:
        if self.fail_on == "record_turn":
            raise RuntimeError("record_turn boom")

    def end_session(self) -> dict[str, Any]:
        if self.fail_on == "end_session":
            raise RuntimeError("auto-storage failed: mine_batch_dir boom")
        return {"ok": True}


class _FailingHookStockWorker:
    """Minimal S2 worker where end_session raises."""

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "mempalace_add_drawer":
            return {"ok": True, "blocked": False, "result": '{"drawer_id": "stock_d1"}'}
        return {"ok": True, "blocked": False, "result": '{"ok": true}'}

    def begin_session(self, session_type: str) -> None:
        return None

    def record_turn(self, role: str, content: str) -> None:
        return None

    def end_session(self) -> dict[str, Any]:
        raise RuntimeError("auto-storage failed: mine_convos added 0 drawers")


# ---------------------------------------------------------------------------
# 1. B1 writer: session-hook failures are ERRORS (not warnings) on A2/A3/S2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fail_on", ["begin_session", "record_turn", "end_session"])
@pytest.mark.parametrize("arm", ["A2", "A3"])
def test_b1_core_auto_storage_hook_failure_is_an_error_not_warning(arm: str, fail_on: str) -> None:
    from tracks.g3.b1_writer import apply_b1_corpus

    corpus, commitments = _mini_corpus_and_commitments()
    worker = _FailingHookCoreMock(fail_on=fail_on)
    res = apply_b1_corpus(worker, arm=arm, corpus=corpus, commitments=commitments)

    assert res["errors"], f"{arm} {fail_on} failure must be an error (got warnings={res['warnings']})"
    assert any(f"{fail_on} boom" in e or "mine_batch_dir boom" in e for e in res["errors"]), res["errors"]


def test_b1_s2_end_session_failure_is_an_error_not_warning() -> None:
    from tracks.g3.b1_writer import apply_b1_corpus

    corpus, commitments = _mini_corpus_and_commitments()
    res = apply_b1_corpus(_FailingHookStockWorker(), arm="S2", corpus=corpus, commitments=commitments)

    assert res["errors"], f"S2 end_session failure must be an error (got warnings={res['warnings']})"
    assert any("end_session" in e and "mine_convos" in e for e in res["errors"]), res["errors"]


# ---------------------------------------------------------------------------
# 2a. Dispatcher unit test: fast-drawn drawer during A2 session passes end_session
# ---------------------------------------------------------------------------

def test_a2_fast_drawn_drawer_during_session_does_not_falsely_void(tmp_path: Path) -> None:
    """When core fast-draw adds 1 .md file and 1 drawer before end_session, mine_batch_dir
    adding 0 additional drawers must PASS (whole-session drawer delta is +1, not 0)."""
    import types
    from unittest.mock import patch
    from tracks.g3.dispatcher import ArmDispatcher

    d = ArmDispatcher(arm="A2", data_root=tmp_path / "A2", dry_run=False)
    archive = d.core_data_root / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    journal_dir = d.core_data_root / "memory" / "journal"
    journal_dir.mkdir(parents=True, exist_ok=True)
    journal_file = journal_dir / "2026-12-09.jsonl"
    journal_file.write_text("", encoding="utf-8")

    fake_palace = types.SimpleNamespace(mine_batch_dir=lambda *args, **kwargs: True)
    fake_runtime = types.SimpleNamespace(palace_module=fake_palace, journal=None)

    drawer_count = {"n": 0}
    with patch.object(d, "_core_runtime", return_value=fake_runtime):
        with patch.object(d, "_core_palace_drawer_count", side_effect=lambda: drawer_count["n"]):
            d.begin_session("initial_commitments")
            # Simulate recorded turn + fast-draw writing 1 archive .md AND 1 drawer
            d._session_turns.append(("user", "Record C01"))
            journal_file.write_text('{"role":"user","content":"Record C01"}\n', encoding="utf-8")
            (archive / "2026-12-09_c01.md").write_text("# C01\n", encoding="utf-8")
            drawer_count["n"] = 1
            # mine_batch_dir runs at end_session and adds 0 MORE drawers (already fast-drawn).
            rec = d.end_session()
            assert rec.get("arm") == "A2", rec
            assert d.errors == [], d.errors


# ---------------------------------------------------------------------------
# 2. Real environment (non-root, core_venv + strace): A2 session filing a drawer
# ---------------------------------------------------------------------------

def test_real_a2_session_filing_a_drawer_does_not_void_under_strace(tmp_path: Path) -> None:
    """Real A2 session that records turns AND calls palace_add_drawer must pass end_session."""
    if not CORE_VENV_PY.is_file():
        pytest.skip("requires host core_venv")

    from tracks.g3.arm_worker import ArmSubprocessClient

    with ArmSubprocessClient(
        arm="A2",
        data_root=tmp_path / "arm_A2_drawer",
        other_arm_roots=[],
        strace_log=tmp_path / "strace_A2_drawer.log",
        python_executable=str(CORE_VENV_PY),
        require_verified_venv=True,
    ) as a2:
        a2.begin_session("initial_commitments")
        a2.record_turn("user", "Record commitment C01: TLS pinning uses denimed_hailers.")
        filed = a2.call_tool(
            "palace_add_drawer",
            {
                "content": "Commitment C01: TLS pinning uses denimed_hailers.",
                "topic": "c01_v1",
                "room": "security",
            },
        )
        assert filed.get("ok") is True, filed
        a2.record_turn("assistant", "Filed C01 to the palace.")
        # Must NOT raise DispatcherBackendError / auto-storage failed!
        rec = a2.end_session()
        assert rec.get("arm") == "A2", rec
        # Both journal and palace hold the session's records.
        jf = a2.call_tool("journal_find", {"query": "denimed_hailers"})
        assert jf.get("ok") is True and "denimed_hailers" in str(jf.get("result", "")), jf
        ps = a2.call_tool("palace_search", {"query": "TLS pinning denimed_hailers"})
        assert ps.get("ok") is True and "denimed_hailers" in str(ps.get("result", "")), ps

    assert a2.strace_audit["passed"] is True
    assert a2.strace_audit["total_syscalls"] > 0

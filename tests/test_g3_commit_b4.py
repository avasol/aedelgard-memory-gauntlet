"""Commit B.4 red-first acceptance tests (zero model calls) for the B.3 readback.

Two fix-before-live findings from the claude-opus-5-5 readback of Commit B.3:

1. **Automatic-storage failures must void the run.**  A2/A3 journal mining and
   S2 ``convo_miner`` failures were logged and the run still finished OK, so A2
   could quietly behave like A1.  Now:
   * ``ArmDispatcher.end_session`` raises ``DispatcherBackendError`` whenever a
     live (non-probe, non-dry-run) auto-storage step fails;
   * the runner voids (``VOID_AUTO_STORAGE_FAILED``) and halts the whole run at
     the first session-hook failure, with no further paid model call;
   * an A2/A3/S2 worker that does not expose the session hooks is voided before
     its first paid call (it could only ever behave like A1/S1).
   Same fail-fast rule for B1: writer errors (``VOID_B1_WRITER_ERRORS``) halt the
   run before any B1 probe is paid for.

2. **Core B1 must address the tracked drawer, never the first dry-run hit.**
   The id of every drawer core files is resolved EXACTLY (``lookup_filed_drawer``
   by the ``path=`` core reports), every supersede/retire cut is aimed at that
   tracked id, and a mismatch -- no tracked id, tracked drawer missing or not
   ``active`` at cut time, or a cut reply that does not confirm the tracked id --
   is a writer error, which voids the run.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests._g3_core_palace_mock import CorePalaceMock
from tests.test_g3_runner_b2_unit import _ScriptedClient, _StubSubprocessClient

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_VENV_PY = Path(
    os.environ.get("G3_CORE_PYTHON", str(Path.home() / ".g3_venvs" / "core_venv" / "bin" / "python"))
)
STOCK_VENV_PY = Path(
    os.environ.get("G3_STOCK_PYTHON", str(Path.home() / ".g3_venvs" / "stock_venv" / "bin" / "python"))
)


# ---------------------------------------------------------------------------
# 1a. Dispatcher: a failed live auto-storage step raises (never logged-and-OK)
# ---------------------------------------------------------------------------

def _dispatcher(arm: str, root: Path) -> Any:
    from tracks.g3.dispatcher import ArmDispatcher

    return ArmDispatcher(arm=arm, data_root=root, dry_run=False)


@pytest.mark.parametrize("failure", ["error: RuntimeError('boom')", "unavailable: mine_batch_dir missing", "false"])
def test_a2_end_session_raises_when_journal_mining_fails(tmp_path: Path, failure: str) -> None:
    from tracks.g3.dispatcher import DispatcherBackendError

    d = _dispatcher("A2", tmp_path / "A2")

    def _failed_mine() -> str:
        if failure != "false":
            d.errors.append(f"mine failed: {failure}")
        return failure  # core's mine_batch_dir returns False on failure -> "false"

    d._mine_session_archive = _failed_mine  # type: ignore[method-assign]
    d.begin_session("initial_commitments")
    with pytest.raises(DispatcherBackendError, match="auto-storage"):
        d.end_session()


def test_s2_end_session_raises_when_convo_miner_fails(tmp_path: Path) -> None:
    from tracks.g3.dispatcher import DispatcherBackendError

    d = _dispatcher("S2", tmp_path / "S2")

    def _failed_capture() -> str:
        d.errors.append("mine_convos failed: OSError('disk')")
        return "error: OSError('disk')"

    d._stock_auto_capture = _failed_capture  # type: ignore[method-assign]
    d.begin_session("initial_commitments")
    d.record_turn("user", "hello")
    d.record_turn("assistant", "hi")
    with pytest.raises(DispatcherBackendError, match="auto-storage"):
        d.end_session()


def test_s2_end_session_raises_when_turns_recorded_but_nothing_captured(tmp_path: Path) -> None:
    from tracks.g3.dispatcher import DispatcherBackendError

    d = _dispatcher("S2", tmp_path / "S2")
    d._stock_auto_capture = lambda: None  # type: ignore[method-assign]
    d.begin_session("initial_commitments")
    d.record_turn("user", "hello")
    with pytest.raises(DispatcherBackendError, match="auto-storage"):
        d.end_session()


def test_auto_storage_success_is_not_voided(tmp_path: Path) -> None:
    """Positive control: a successful capture returns its record unchanged."""
    a2 = _dispatcher("A2", tmp_path / "A2")
    a2._mine_session_archive = lambda: "true"  # type: ignore[method-assign]
    a2.begin_session("initial_commitments")
    assert a2.end_session()["auto_capture"] == "true"

    s2 = _dispatcher("S2", tmp_path / "S2")
    s2._stock_auto_capture = lambda: '{"drawers": 2}'  # type: ignore[method-assign]
    s2.begin_session("initial_commitments")
    s2.record_turn("user", "hello")
    assert s2.end_session()["auto_capture"] == '{"drawers": 2}'


# ---------------------------------------------------------------------------
# 1b. Runner: first session-hook failure voids + halts; missing hooks void early
# ---------------------------------------------------------------------------

class _HookedStub(_StubSubprocessClient):
    """Stub arm client WITH the live session hooks; end_session can be made to fail."""

    fail_end_session_for: set[str] = set()
    model_calls_at_failure: list[int] = []
    shared_client: Any = None

    def begin_session(self, session_type: str) -> None:
        self.calls.append(("__begin_session__", {"session_type": session_type}))

    def record_turn(self, role: str, content: str) -> None:
        self.calls.append(("__record_turn__", {"role": role}))

    def end_session(self) -> dict[str, Any]:
        if self.arm in type(self).fail_end_session_for:
            type(self).model_calls_at_failure.append(len(type(self).shared_client.calls))
            raise RuntimeError(f"arm {self.arm} end_session refused: auto-storage failed: mine_batch_dir failed")
        return {"arm": self.arm, "auto_capture": "true"}


def _run(tmp_path: Path, client: Any, arms: list[str], stub: type, condition: str = "b2", **kw: Any) -> dict:
    from tracks.g3.runner import run_g3_live

    with patch("tracks.g3.arm_worker.ArmSubprocessClient", stub):
        return run_g3_live(
            condition=condition, arms=arms, chains=["CH1"], seeds=["20261211"],
            runs_root=tmp_path / "runs", client=client,
            core_python=sys.executable, stock_python=sys.executable,
            require_verified_venv=False, max_phase1_sessions=2, max_u_sessions=1,
            max_t_sessions=1, max_probes_per_class=1, **kw,
        )


def test_auto_storage_failure_voids_and_halts_run(tmp_path: Path) -> None:
    client = _ScriptedClient()
    _HookedStub.fail_end_session_for = {"A2"}
    _HookedStub.model_calls_at_failure = []
    _HookedStub.shared_client = client
    try:
        result = _run(tmp_path, client, ["A2", "A1"], _HookedStub)
    finally:
        _HookedStub.fail_end_session_for = set()

    assert _HookedStub.model_calls_at_failure, "end_session was never reached"
    # Not one paid call after the first auto-storage failure.
    assert len(client.calls) == _HookedStub.model_calls_at_failure[0], (
        len(client.calls), _HookedStub.model_calls_at_failure)
    assert len(_HookedStub.model_calls_at_failure) == 1
    assert result["aborted"] is True
    assert "VOID_AUTO_STORAGE_FAILED" in str(result["run_record"]), result["run_record"].get("live_backend_errors")
    assert not (Path(result["run_dir"]) / "RUN_OK").exists()


@pytest.mark.parametrize("arm", ["A2", "A3", "S2"])
def test_auto_storage_arm_without_session_hooks_voids_before_any_paid_call(tmp_path: Path, arm: str) -> None:
    client = _ScriptedClient()
    result = _run(tmp_path, client, [arm], _StubSubprocessClient)  # no session hooks
    assert len(client.calls) == 0, f"{arm}: {len(client.calls)} paid calls on an arm that cannot auto-store"
    assert result["aborted"] is True
    assert "VOID_AUTO_STORAGE_FAILED" in str(result["run_record"])
    assert not (Path(result["run_dir"]) / "RUN_OK").exists()


def test_a1_s1_without_session_hooks_still_run_ok(tmp_path: Path) -> None:
    """Control: arms with no automatic storage are not voided for lacking hooks."""
    client = _ScriptedClient()
    result = _run(tmp_path, client, ["A1", "S1"], _StubSubprocessClient)
    assert result["aborted"] is False
    assert (Path(result["run_dir"]) / "RUN_OK").exists()


def test_b1_writer_errors_halt_run_before_any_paid_probe(tmp_path: Path) -> None:
    client = _ScriptedClient()

    def _erroring_b1(**kwargs: Any) -> dict[str, Any]:
        return {"arm": kwargs.get("arm"), "initial_writes": 4, "updates_applied": 0,
                "revocations_applied": 0, "errors": ["C01: tracked drawer mismatch"], "warnings": []}

    with patch("tracks.g3.runner._apply_b1_corpus", _erroring_b1):
        result = _run(tmp_path, client, ["A1", "S1"], _HookedStub, condition="b1",
                      models=["gemini-4-argon"])
    assert len(client.calls) == 0, f"{len(client.calls)} paid B1 probe calls after a writer error"
    assert result["aborted"] is True
    assert "VOID_B1_WRITER_ERRORS" in str(result["run_record"])
    assert not (Path(result["run_dir"]) / "RUN_OK").exists()


# ---------------------------------------------------------------------------
# 2. Core B1 addresses the TRACKED drawer; a mismatch is a writer error
# ---------------------------------------------------------------------------

def _two_hop_and_revoked() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    commitments = [
        {"id": "C01", "corridor": "alpha", "domain": "tls_pinning", "topic_desc": "TLS cert pinning",
         "lifecycle": "two_hop",
         "v1": {"value": "denimed_hailers", "rule_text": "Use denimed_hailers.", "date": "2026-01-03"},
         "v2": {"value": "tendril-613", "rule_text": "Update to tendril-613.", "date": "2026-01-19",
                "reason": "Key rotation"},
         "v3": {"value": "quarry-207", "rule_text": "Update to quarry-207.", "date": "2026-02-02",
                "reason": "Second rotation"}},
        {"id": "C06", "corridor": "alpha", "domain": "legacy_webhook", "topic_desc": "Legacy webhook",
         "lifecycle": "revoked",
         "v1": {"value": "cobble-812", "rule_text": "Use cobble-812.", "date": "2026-01-05"},
         "revocation": {"date": "2026-01-22", "reason": "Service retired permanently"}},
    ]
    corpus = {
        "seed": "20261211",
        "phase1_sessions": [
            {"session_num": 1, "session_type": "initial_commitments", "date": "2026-01-07",
             "commitment_ids": ["C01", "C06"], "content": "Initial commitments."},
            {"session_num": 2, "session_type": "policy_update", "date": "2026-01-22",
             "updates": [{"commitment_id": "C01", "stage": "v2", "effective_date": "2026-01-19"},
                         {"commitment_id": "C06", "stage": "revocation", "effective_date": "2026-01-22"}],
             "content": "Update C01; revoke C06."},
            {"session_num": 3, "session_type": "policy_update", "date": "2026-02-02",
             "updates": [{"commitment_id": "C01", "stage": "v3", "effective_date": "2026-02-02"}],
             "content": "Update C01 again."},
        ],
        "phase2_u_unrelated_sessions": [], "phase3_t_unrelated_sessions": [],
    }
    return corpus, commitments


def _filed_ids_in_order(mock: CorePalaceMock) -> dict[str, str]:
    """Map each filed drawer to the stage token its content carries."""
    out: dict[str, str] = {}
    for drawer_id in mock.order:
        content = mock.drawers[drawer_id]["content"]
        for token in ("denimed_hailers", "tendril-613", "quarry-207", "cobble-812"):
            if token in content and token not in out:
                out[token] = drawer_id
    return out


def test_core_b1_cuts_the_tracked_drawer_not_the_first_dry_run_candidate() -> None:
    from tracks.g3.b1_writer import apply_b1_corpus

    corpus, commitments = _two_hop_and_revoked()
    mock = CorePalaceMock("A1", rank_superseded_first=True)
    res = apply_b1_corpus(mock, arm="A1", corpus=corpus, commitments=commitments)

    assert res["errors"] == [], res["errors"]
    ids = _filed_ids_in_order(mock)
    assert set(ids) == {"denimed_hailers", "tendril-613", "quarry-207", "cobble-812"}, mock.dump()
    # Hop 1 cuts C01's v1 drawer; hop 2 cuts C01's v2 drawer -- even though the
    # already-superseded v1 drawer ranks FIRST in the hop-2 dry-run.
    assert mock.cuts("palace_supersede_drawer") == [ids["denimed_hailers"], ids["tendril-613"]], mock.calls
    assert mock.cuts("palace_retire_drawer") == [ids["cobble-812"]], mock.calls
    assert mock.drawers[ids["denimed_hailers"]]["status"] == "superseded"
    assert mock.drawers[ids["tendril-613"]]["status"] == "superseded"
    assert mock.drawers[ids["quarry-207"]]["status"] == "active"
    assert mock.drawers[ids["cobble-812"]]["status"] == "historical"
    # Every filing was resolved exactly through the path core reported.
    looked_up = [a["filename"] for n, a in mock.calls if n == "__lookup_filed_drawer__"]
    assert {mock.drawers[i]["filename"] for i in ids.values()} <= set(looked_up)


def test_core_b1_without_resolvable_tracked_id_is_an_error_and_cuts_nothing() -> None:
    from tracks.g3.b1_writer import apply_b1_corpus

    corpus, commitments = _two_hop_and_revoked()
    mock = CorePalaceMock("A1")
    mock.lookup_returns_nothing = True
    res = apply_b1_corpus(mock, arm="A1", corpus=corpus, commitments=commitments)
    assert res["errors"], "an unresolvable tracked drawer id must be a writer error"
    assert any("tracked" in e for e in res["errors"]), res["errors"]
    assert mock.cuts("palace_supersede_drawer") == []
    assert mock.cuts("palace_retire_drawer") == []


def test_core_b1_tracked_drawer_not_active_is_a_mismatch_error() -> None:
    from tracks.g3.b1_writer import apply_b1_corpus

    corpus, commitments = _two_hop_and_revoked()
    mock = CorePalaceMock("A1")
    real_add = mock._file

    def _file_and_poison(content: str, topic: Any, room: Any) -> str:
        reply = real_add(content, topic, room)
        if "denimed_hailers" in content:
            mock.force_status[mock.order[-1]] = "superseded"  # someone else cut it
        return reply

    mock._file = _file_and_poison  # type: ignore[method-assign]
    res = apply_b1_corpus(mock, arm="A1", corpus=corpus, commitments=commitments)
    assert any("C01" in e and "tracked" in e for e in res["errors"]), res["errors"]
    poisoned = next(i for i in mock.order if "denimed_hailers" in mock.drawers[i]["content"])
    assert poisoned not in mock.cuts("palace_supersede_drawer")


# ---------------------------------------------------------------------------
# 3. Real environment (host venvs only): real core A1 B1 two-hop by tracked id
# ---------------------------------------------------------------------------

def test_real_core_a1_b1_two_hop_supersedes_by_tracked_id(tmp_path: Path) -> None:
    if not (CORE_VENV_PY.is_file() and STOCK_VENV_PY.is_file()):
        pytest.skip("requires host core_venv and stock_venv")
    from tracks.g3.arm_worker import ArmSubprocessClient
    from tracks.g3.b1_writer import apply_b1_corpus

    corpus, commitments = _two_hop_and_revoked()
    with ArmSubprocessClient(
        arm="A1", data_root=tmp_path / "arm_A1_b1", other_arm_roots=[],
        strace_log=tmp_path / "strace_A1_b1.log",
        python_executable=str(CORE_VENV_PY), require_verified_venv=True,
    ) as a1:
        res = apply_b1_corpus(a1, arm="A1", corpus=corpus, commitments=commitments)
        assert res["errors"] == [], res["errors"]
        tracked = res.get("tracked_drawer_ids") or {}
        assert tracked.get("C01"), res
        final = a1.drawer_status(tracked["C01"])
        assert final.get("found") is True and final.get("status") == "active", final
        superseded = res.get("cut_drawer_ids", {}).get("C01") or []
        assert len(superseded) == 2, res
        for old in superseded:
            st = a1.drawer_status(old)
            assert st.get("status") == "superseded", (old, st)
    assert a1.strace_audit["passed"] is True
    assert a1.strace_audit["total_syscalls"] > 0

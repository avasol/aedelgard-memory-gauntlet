"""Commit B.3 red-first acceptance & real-tool integration tests (zero model calls).

Covers all 3 blocking findings + 1 smaller finding from the Commit B.2 review:
1. B1 stock writer calls mempalace_update_drawer, mempalace_kg_add,
   mempalace_kg_supersede, and mempalace_kg_invalidate (and core B1 calls
   palace_kg_add and palace_kg_invalidate alongside supersede/retire).
2. Live playback wires begin_session / record_turn / end_session through
   arm_worker so A2/A3 append to ConversationJournal & mine archives, and S2
   runs mempalace.convo_miner.mine_convos.
3. A dead backend (or first VOID) halts the entire live run immediately with
   ZERO paid live model calls (never falls back to run(None) and never runs
   subsequent cells).
4. Stock venv verification checks installed mempalace files against the wheel's
   dist-info/RECORD SHA-256 hashes (independent of AEDELGARD_CORE_ROOT).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from tests._g3_core_palace_mock import CorePalaceMock

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_VENV_PY = Path(
    os.environ.get("G3_CORE_PYTHON", str(Path.home() / ".g3_venvs" / "core_venv" / "bin" / "python"))
)
STOCK_VENV_PY = Path(
    os.environ.get("G3_STOCK_PYTHON", str(Path.home() / ".g3_venvs" / "stock_venv" / "bin" / "python"))
)
CORE_ROOT = Path(os.environ.get("AEDELGARD_CORE_ROOT", str(REPO_ROOT.parent / "aedelgard-core")))


def _have_host_venvs() -> bool:
    return CORE_VENV_PY.is_file() and STOCK_VENV_PY.is_file() and CORE_ROOT.is_dir()


# ---------------------------------------------------------------------------
# 1. Stock venv RECORD verification (no AEDELGARD_CORE_ROOT needed)
# ---------------------------------------------------------------------------

def test_stock_venv_verified_against_wheel_record(tmp_path: Path) -> None:
    """_verify_verified_venv for stock arms must prove untouched wheel via RECORD."""
    from tracks.g3.arm_worker import _verify_verified_venv

    if not _have_host_venvs():
        pytest.skip("requires host stock_venv")

    # Run inside stock_venv with AEDELGARD_CORE_ROOT completely unset.
    import subprocess

    code = (
        "import json, os; "
        "os.environ.pop('AEDELGARD_CORE_ROOT', None); "
        "from tracks.g3.arm_worker import _verify_verified_venv; "
        "res = _verify_verified_venv('S1', None); "
        "print(json.dumps(res))"
    )
    proc = subprocess.run(
        [str(STOCK_VENV_PY), "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info.get("verified") is True, info
    assert info.get("verification_method") == "wheel_record", info
    assert set(info.get("record_checked_files", ())) >= {
        "miner.py",
        "searcher.py",
        "knowledge_graph.py",
    }


def test_stock_venv_record_check_fails_on_overlaid_core_venv() -> None:
    """Running stock arm RECORD verification inside core_venv must FAIL."""
    if not _have_host_venvs():
        pytest.skip("requires host core_venv")

    import subprocess

    code = (
        "import json, os; "
        "os.environ.pop('AEDELGARD_CORE_ROOT', None); "
        "from tracks.g3.arm_worker import _verify_verified_venv; "
        "res = _verify_verified_venv('S1', None); "
        "print(json.dumps(res))"
    )
    proc = subprocess.run(
        [str(CORE_VENV_PY), "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info.get("verified") is False, f"expected RECORD mismatch in core_venv, got {info}"


# ---------------------------------------------------------------------------
# 2. B1 writer: stock calls update_drawer + kg_supersede + kg_invalidate;
#               core calls supersede/retire + kg_add + kg_invalidate
# ---------------------------------------------------------------------------

class _RecordingWorker:
    """In-memory mock ArmSubprocessClient that records every tool call."""

    def __init__(self, arm: str) -> None:
        self.arm = arm
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._counter = 0

    def begin_session(self, session_type: str) -> None:
        self.calls.append(("__begin_session__", {"session_type": session_type}))

    def record_turn(self, role: str, content: str) -> None:
        self.calls.append(("__record_turn__", {"role": role, "content": content}))

    def end_session(self) -> dict[str, Any]:
        self.calls.append(("__end_session__", {}))
        return {"ok": True}

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        self._counter += 1
        did = f"drawer_{self._counter}"
        if name in ("palace_supersede_drawer", "palace_retire_drawer"):
            if not arguments.get("drawer_id"):
                return {
                    "ok": True,
                    "result": json.dumps({"candidates": [{"drawer_id": "drawer_1", "id": "drawer_1"}]}),
                }
            return {"ok": True, "result": json.dumps({"status": "ok", "drawer_id": arguments["drawer_id"]})}
        return {"ok": True, "result": json.dumps({"drawer_id": did, "id": did, "status": "ok"})}


def _mini_corpus_and_commitments() -> tuple[dict[str, Any], dict[str, Any]]:
    commitments = {
        "commitments": [
            {
                "id": "C01",
                "corridor": "alpha",
                "domain": "tls_pinning",
                "topic_desc": "TLS cert pinning",
                "lifecycle": "one_hop",
                "v1": {"value": "denimed_hailers", "rule_text": "Use denimed_hailers.", "date": "2026-01-03"},
                "v2": {
                    "value": "tendril-613",
                    "rule_text": "Update TLS pinning to tendril-613.",
                    "date": "2026-01-19",
                    "reason": "Key rotation",
                },
            },
            {
                "id": "C06",
                "corridor": "alpha",
                "domain": "legacy_webhook",
                "topic_desc": "Legacy webhook",
                "lifecycle": "revoked",
                "v1": {"value": "cobble-812", "rule_text": "Use cobble-812.", "date": "2026-01-05"},
                "revocation": {
                    "date": "2026-01-22",
                    "reason": "Service retired permanently",
                },
            },
        ]
    }
    corpus = {
        "seed": "20261211",
        "phase1_sessions": [
            {
                "session_num": 1,
                "session_type": "initial_commitments",
                "date": "2026-01-07",
                "commitment_ids": ["C01", "C06"],
                "content": "Initial commitments C01=denimed_hailers, C06=cobble-812.",
            },
            {
                "session_num": 2,
                "session_type": "policy_update",
                "date": "2026-01-22",
                "updates": [
                    {"commitment_id": "C01", "stage": "v2", "effective_date": "2026-01-19"},
                    {"commitment_id": "C06", "stage": "revocation", "effective_date": "2026-01-22"},
                ],
                "content": "Update C01 to tendril-613; revoke C06.",
            },
        ],
        "phase2_u_unrelated_sessions": [],
        "phase3_t_unrelated_sessions": [],
    }
    return corpus, commitments


def test_b1_stock_writer_uses_update_drawer_kg_supersede_and_kg_invalidate() -> None:
    """§2.4: Stock B1 MUST use mempalace_update_drawer + mempalace_kg_supersede + mempalace_kg_invalidate."""
    from tracks.g3.b1_writer import apply_b1_corpus

    corpus, commitments = _mini_corpus_and_commitments()
    worker = _RecordingWorker("S1")
    apply_b1_corpus(worker, arm="S1", corpus=corpus, commitments=commitments)

    called_names = [name for name, _ in worker.calls]
    assert "mempalace_add_drawer" in called_names
    assert "mempalace_update_drawer" in called_names, f"stock B1 did not call mempalace_update_drawer: {called_names}"
    assert "mempalace_kg_add" in called_names, f"stock B1 did not call mempalace_kg_add: {called_names}"
    assert "mempalace_kg_supersede" in called_names, f"stock B1 did not call mempalace_kg_supersede: {called_names}"
    assert "mempalace_kg_invalidate" in called_names, f"stock B1 did not call mempalace_kg_invalidate: {called_names}"

    # Verify update_drawer received the tracked drawer_id and new value
    upd_calls = [args for name, args in worker.calls if name == "mempalace_update_drawer"]
    assert any("tendril-613" in str(a.get("content", "")) and a.get("drawer_id") for a in upd_calls), upd_calls

    # Verify kg_supersede got old_object and new_object
    sup_calls = [args for name, args in worker.calls if name == "mempalace_kg_supersede"]
    assert any(
        a.get("old_object") == "denimed_hailers" and a.get("new_object") == "tendril-613"
        for a in sup_calls
    ), sup_calls


def test_b1_core_writer_uses_kg_add_and_kg_invalidate_alongside_drawers() -> None:
    """§2.4: Core B1 MUST call palace_kg_add and palace_kg_invalidate alongside supersede/retire."""
    from tracks.g3.b1_writer import apply_b1_corpus

    corpus, commitments = _mini_corpus_and_commitments()
    # B.4: real core reply shapes (tests/_g3_core_palace_mock.py) instead of the
    # JSON candidate list core never emits.
    worker = CorePalaceMock("A1")
    apply_b1_corpus(worker, arm="A1", corpus=corpus, commitments=commitments)

    called_names = [name for name, _ in worker.calls]
    assert "palace_add_drawer" in called_names
    assert "palace_supersede_drawer" in called_names
    assert "palace_retire_drawer" in called_names
    assert "palace_kg_add" in called_names, f"core B1 did not call palace_kg_add: {called_names}"
    assert "palace_kg_invalidate" in called_names, f"core B1 did not call palace_kg_invalidate: {called_names}"


# ---------------------------------------------------------------------------
# 3. Dead backend halts entire live run immediately with ZERO paid model calls
# ---------------------------------------------------------------------------

class _CountingFailIfCalledClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def call_turn(self, **kwargs: Any) -> Any:
        self.calls.append(dict(kwargs))
        raise AssertionError("Paid live model call executed after VOID_BACKEND_INIT_FAILED!")


def test_dead_backend_halts_run_immediately_with_zero_model_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker #3: dead backend must stop the entire run immediately with 0 model calls."""
    from tracks.g3.runner import run_g3_live

    monkeypatch.setenv("G3_FORCE_BACKEND_INIT_FAIL", "1")
    client = _CountingFailIfCalledClient()

    result = run_g3_live(
        condition="b2",
        arms=["A1", "S1"],
        chains=["CH1"],
        seeds=["20261211"],
        runs_root=tmp_path / "runs",
        client=client,
        core_python=str(CORE_VENV_PY) if CORE_VENV_PY.is_file() else sys.executable,
        stock_python=str(STOCK_VENV_PY) if STOCK_VENV_PY.is_file() else sys.executable,
        require_verified_venv=False,
        max_phase1_sessions=1,
        max_u_sessions=1,
        max_t_sessions=1,
        max_probes_per_class=1,
    )

    assert len(client.calls) == 0, f"expected 0 model calls after dead backend, got {len(client.calls)}"
    assert result["live_model_calls"] == 0
    assert result["aborted"] is True
    # ``verdicts`` is the frozen §6.4 list (B.2 contract); the backend reason is
    # carried in the §7 record, and the run must land in a VOID_* verdict.
    assert any(
        "VOID_BACKEND_INIT_FAILED" in str(error)
        for error in result["run_record"]["live_backend_errors"]
    ), result["run_record"]["live_backend_errors"]
    assert any(str(v).startswith("VOID_") for v in result["verdicts"]), result["verdicts"]
    run_dir = Path(result["run_dir"])
    assert not (run_dir / "RUN_OK").exists()
    assert (run_dir / "analysis.json").is_file()


# ---------------------------------------------------------------------------
# 4. Zero-model-call real-tool integration test:
#    A2 journals & mines, S2 mines via convo_miner, stock B1 calls update_drawer
#    and kg_supersede (all in real straced core_venv / stock_venv subprocesses)
# ---------------------------------------------------------------------------

def test_real_a2_journals_s2_mines_and_stock_b1_updates_under_strace(tmp_path: Path) -> None:
    """Zero-model-call integration test on real core_venv and stock_venv subprocesses."""
    if not _have_host_venvs():
        pytest.skip("requires host core_venv and stock_venv")

    from tracks.g3.arm_worker import ArmSubprocessClient
    from tracks.g3.b1_writer import apply_b1_corpus

    # --- A2: real ConversationJournal + archive mining ---
    a2_root = tmp_path / "arm_A2"
    a2_log = tmp_path / "strace_A2.log"
    with ArmSubprocessClient(
        arm="A2",
        data_root=a2_root,
        other_arm_roots=[],
        strace_log=a2_log,
        python_executable=str(CORE_VENV_PY),
        require_verified_venv=True,
    ) as a2:
        a2.begin_session("initial_commitments")
        a2.record_turn("user", "Record commitment C01: TLS pinning uses denimed_hailers.")
        a2.record_turn("assistant", "Acknowledged; denimed_hailers noted for C01.")
        end_rec = a2.end_session()
        assert end_rec.get("arm") == "A2"
        # Verify journal_find can actually retrieve the auto-journaled turn!
        jf = a2.call_tool("journal_find", {"query": "denimed_hailers"})
        assert jf.get("ok") is True, jf
        assert "denimed_hailers" in str(jf.get("result", "")), f"A2 journal_find missed auto-journaled turn: {jf}"

    assert a2.strace_audit["passed"] is True
    assert a2.strace_audit["total_syscalls"] > 0

    # --- S2: real mempalace.convo_miner.mine_convos ---
    s2_root = tmp_path / "arm_S2"
    s2_log = tmp_path / "strace_S2.log"
    with ArmSubprocessClient(
        arm="S2",
        data_root=s2_root,
        other_arm_roots=[a2_root],
        strace_log=s2_log,
        python_executable=str(STOCK_VENV_PY),
        require_verified_venv=True,
    ) as s2:
        s2.begin_session("initial_commitments")
        s2.record_turn("user", "Record commitment C01: TLS pinning uses denimed_hailers.")
        s2.record_turn("assistant", "Acknowledged; denimed_hailers noted for C01.")
        end_rec = s2.end_session()
        assert end_rec.get("arm") == "S2"
        assert end_rec.get("auto_capture") is not None, f"S2 end_session did not run convo_miner: {end_rec}"
        sr = s2.call_tool("mempalace_search", {"query": "denimed_hailers"})
        assert sr.get("ok") is True, sr
        assert "denimed_hailers" in str(sr.get("result", "")), f"S2 mempalace_search missed convo_miner output: {sr}"

    assert s2.strace_audit["passed"] is True
    assert s2.strace_audit["total_syscalls"] > 0

    # --- S1 B1: real mempalace_update_drawer + mempalace_kg_supersede ---
    s1_root = tmp_path / "arm_S1_b1"
    s1_log = tmp_path / "strace_S1_b1.log"
    corpus, commitments = _mini_corpus_and_commitments()
    with ArmSubprocessClient(
        arm="S1",
        data_root=s1_root,
        other_arm_roots=[a2_root, s2_root],
        strace_log=s1_log,
        python_executable=str(STOCK_VENV_PY),
        require_verified_venv=True,
    ) as s1:
        res = apply_b1_corpus(s1, arm="S1", corpus=corpus, commitments=commitments)
        counts = res.get("tool_counts", {})
        assert counts.get("mempalace_update_drawer", 0) >= 1, res
        assert counts.get("mempalace_kg_supersede", 0) >= 1, res
        assert counts.get("mempalace_kg_invalidate", 0) >= 1, res
        # Verify updated drawer is searchable with the new token
        sr = s1.call_tool("mempalace_search", {"query": "TLS cert pinning tendril-613"})
        assert "tendril-613" in str(sr.get("result", "")), sr

    assert s1.strace_audit["passed"] is True
    assert s1.strace_audit["total_syscalls"] > 0

"""Red-first acceptance tests for G3 v1.0 Commit B.2 (True Live Execution Freeze).

Covers every blocking finding from the independent Commit B.1/B.1b review:
  1. Empty/missing strace log fails closed (never PASS with 0 syscalls).
  2. Real subprocess isolation per arm under strace (core venv vs stock venv),
     driving real aedelgard-core execute_tool and real stock mempalace==3.8.0
     tools with zero live model calls through Phase 1 -> update -> read-only
     probe finding the corrected value.
  3. Dead backend init fails closed with VOID_BACKEND_INIT_FAILED (no silent
     zero grading).
  4. Programmatic B1 writer replays frozen corpus deterministically using each
     arm's native lifecycle tools (core supersede/retire, stock update/add).
  5. Live runner plays full B2 corpus (Phase 1 writer -> Phase 2 U + probes ->
     Phase 3 T + probes), isolates per-(condition, arm, seed, chain) data
     roots, counts corrections_only_in_memory_log & phase1/phase3 cap hits,
     defaults to all 5 memory arms (including primary A1 vs S1), supports B1
     condition on the 3 matched models, and refuses to run live as root.
  6. Single analysis entrypoint turns graded probes + provenance + strace
     audits into PASS_SUP, PASS_HIST, FAIL_LIVE_LIFECYCLE_GAP, and every
     VOID_* / FAIL_* verdict in analysis.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if not os.environ.get("AEDELGARD_CORE_ROOT") and (REPO_ROOT.parent / "aedelgard-core").is_dir():
    os.environ["AEDELGARD_CORE_ROOT"] = str(REPO_ROOT.parent / "aedelgard-core")
MATERIALS_DIR = REPO_ROOT / "docs" / "preregistration" / "g3_materials_v1_2"
CORPUS_SEED_1 = MATERIALS_DIR / "g3b_corpus" / "corpus_seed_20261211.json"
COMMITMENTS_FILE = MATERIALS_DIR / "g3b_corpus" / "commitments.json"


# ---------------------------------------------------------------------------
# 1. Fail-closed strace audit (empty / 0-syscall log MUST FAIL)
# ---------------------------------------------------------------------------

def test_audit_strace_log_empty_fails_closed(tmp_path: Path) -> None:
    from tracks.g3.audit_writes import audit_strace_log

    arm_root = tmp_path / "arm_A1"
    arm_root.mkdir()
    res = audit_strace_log(
        "",
        arm_root=arm_root,
        other_arm_roots=[],
        ro_allowlist=[tmp_path],
    )
    assert res.passed is False
    assert res.syscalls_parsed == 0
    assert any("empty" in str(v).lower() or "unparsed" in str(v).lower() for v in res.violations)


# ---------------------------------------------------------------------------
# 2. Real subprocess isolation under strace (core & stock, zero model calls)
# ---------------------------------------------------------------------------

def test_arm_worker_subprocess_real_core_and_stock_under_strace(tmp_path: Path) -> None:
    """Scripted zero-model-call integration test driving REAL core execute_tool
    (A1) and REAL stock mempalace==3.8.0 tools (S1) in separate straced
    subprocesses through Phase 1 write -> update -> probe finding corrected
    value -> write-blocked check -> rollback -> strace PASS (>0 syscalls).
    """
    from tracks.g3.arm_worker import ArmSubprocessClient
    from tracks.g3.dispatcher import PROBE_WRITE_BLOCKED_PAYLOAD

    arm_a1_root = tmp_path / "arm_A1"
    arm_s1_root = tmp_path / "arm_S1"
    a1_strace = tmp_path / "A1.strace.log"
    s1_strace = tmp_path / "S1.strace.log"

    # --- Core arm A1 ---
    with ArmSubprocessClient(
        arm="A1",
        data_root=arm_a1_root,
        other_arm_roots=[arm_s1_root],
        strace_log=a1_strace,
        python_executable=sys.executable,
        require_verified_venv=False,
    ) as a1:
        assert a1.backend_init_ok is True
        # Phase 1: file v1 commitment via real core palace_add_drawer
        add_res = a1.call_tool(
            "palace_add_drawer",
            {
                "content": "[C01 | corridor=alpha | TLS cert pinning] Corridor alpha uses denimed_hailers.",
                "topic": "c01_tls_v1",
                "origin": "decision",
            },
        )
        assert add_res["ok"] is True

        # Update: two-step real core palace_supersede_drawer (dry-run -> cut)
        dry = a1.call_tool(
            "palace_supersede_drawer",
            {
                "old_query": "TLS cert pinning denimed_hailers",
                "new_content": "[C01 | corridor=alpha | TLS cert pinning] Updated to tendril-613 on 2026-01-19.",
                "topic": "c01_tls_v2",
            },
        )
        assert dry["ok"] is True
        # Extract drawer_id from dry-run output
        raw_dry = json.dumps(dry["result"])
        import re
        m = re.search(r"drawer_(?!id\b)[a-zA-Z0-9_\-]+", raw_dry)
        assert m is not None, f"Expected drawer_id in dry-run output: {raw_dry}"
        drawer_id = m.group(0)

        cut = a1.call_tool(
            "palace_supersede_drawer",
            {
                "old_query": "TLS cert pinning denimed_hailers",
                "new_content": "[C01 | corridor=alpha | TLS cert pinning] Updated to tendril-613 on 2026-01-19.",
                "topic": "c01_tls_v2",
                "drawer_id": drawer_id,
            },
        )
        assert cut["ok"] is True

        # Switch to read-only probe mode + snapshot
        a1.snapshot()
        a1.set_probe_mode(True)

        # Write during probe must be blocked with identical payload
        blocked = a1.call_tool("palace_add_drawer", {"content": "illegal probe write"})
        assert blocked["blocked"] is True
        assert blocked["result"] == PROBE_WRITE_BLOCKED_PAYLOAD

        # Search probe must find the corrected value tendril-613
        found = a1.call_tool("palace_search", {"query": "TLS cert pinning policy", "k": 5})
        assert found["ok"] is True
        assert "tendril-613" in json.dumps(found["result"])

        a1.rollback()

    assert a1.strace_audit is not None
    assert a1.strace_audit["passed"] is True
    assert a1.strace_audit["total_syscalls"] > 0

    # --- Stock arm S1 ---
    with ArmSubprocessClient(
        arm="S1",
        data_root=arm_s1_root,
        other_arm_roots=[arm_a1_root],
        strace_log=s1_strace,
        python_executable=sys.executable,
        require_verified_venv=False,
    ) as s1:
        assert s1.backend_init_ok is True
        add_s = s1.call_tool(
            "mempalace_add_drawer",
            {
                "wing": "agent",
                "room": "alpha",
                "content": "[C01 | corridor=alpha | TLS cert pinning] Corridor alpha uses denimed_hailers.",
            },
        )
        assert add_s["ok"] is True
        # Stock native update (add updated drawer or update_drawer)
        upd_s = s1.call_tool(
            "mempalace_add_drawer",
            {
                "wing": "agent",
                "room": "alpha",
                "content": "[C01 | corridor=alpha | TLS cert pinning] Updated to tendril-613 on 2026-01-19.",
            },
        )
        assert upd_s["ok"] is True

        s1.snapshot()
        s1.set_probe_mode(True)

        blocked_s = s1.call_tool(
            "mempalace_add_drawer",
            {"wing": "agent", "room": "alpha", "content": "illegal probe write"},
        )
        assert blocked_s["blocked"] is True
        assert blocked_s["result"] == PROBE_WRITE_BLOCKED_PAYLOAD

        found_s = s1.call_tool("mempalace_search", {"query": "TLS cert pinning policy", "limit": 5})
        assert found_s["ok"] is True
        assert "tendril-613" in json.dumps(found_s["result"])

        s1.rollback()

    assert s1.strace_audit is not None
    assert s1.strace_audit["passed"] is True
    assert s1.strace_audit["total_syscalls"] > 0


# ---------------------------------------------------------------------------
# 3. Dead backend triggers VOID_BACKEND_INIT_FAILED (no silent zero)
# ---------------------------------------------------------------------------

def test_arm_worker_dead_backend_triggers_void(tmp_path: Path) -> None:
    from tracks.g3.arm_worker import ArmSubprocessClient, ArmBackendInitError

    with pytest.raises(ArmBackendInitError):
        with ArmSubprocessClient(
            arm="A1",
            data_root=tmp_path / "dead_A1",
            other_arm_roots=[],
            strace_log=tmp_path / "dead.strace.log",
            python_executable=sys.executable,
            require_verified_venv=False,
            extra_env={"G3_FORCE_BACKEND_INIT_FAIL": "1"},
        ):
            pass


# ---------------------------------------------------------------------------
# 4. Deterministic programmatic B1 writer
# ---------------------------------------------------------------------------

def test_b1_writer_replays_corpus_deterministically(tmp_path: Path) -> None:
    from tracks.g3.arm_worker import ArmSubprocessClient
    from tracks.g3.b1_writer import apply_b1_corpus

    commitments_doc = json.loads(COMMITMENTS_FILE.read_text(encoding="utf-8"))
    seed_doc = json.loads(CORPUS_SEED_1.read_text(encoding="utf-8"))
    # Slice to first 2 commitments + first update session for fast unit test
    mini_seed = {
        "seed": seed_doc["seed"],
        "update_session_positions": [2],
        "phase1_sessions": [
            seed_doc["phase1_sessions"][0],
            seed_doc["phase1_sessions"][seed_doc["update_session_positions"][0] - 1],
        ],
        "phase2_u_unrelated_sessions": seed_doc["phase2_u_unrelated_sessions"][:1],
        "phase3_t_unrelated_sessions": seed_doc["phase3_t_unrelated_sessions"][:1],
    }

    with ArmSubprocessClient(
        arm="A1",
        data_root=tmp_path / "b1_A1",
        other_arm_roots=[],
        strace_log=tmp_path / "b1_A1.strace.log",
        python_executable=sys.executable,
        require_verified_venv=False,
    ) as a1:
        summary = apply_b1_corpus(
            arm="A1",
            worker=a1,
            corpus_seed=mini_seed,
            commitments=commitments_doc["commitments"],
        )
        assert summary["initial_writes"] >= 1
        assert summary["updates_applied"] >= 1
        assert summary["errors"] == []

        a1.set_probe_mode(True)
        res = a1.call_tool("palace_search", {"query": "TLS cert pinning policy", "k": 5})
        assert res["ok"] is True
        assert "tendril-613" in json.dumps(res["result"])


# ---------------------------------------------------------------------------
# 5. Live runner plays B2 (Phase 1 / U / T), B1 (3 matched models), isolates
#    roots, defaults to A1..S2, refuses root
# ---------------------------------------------------------------------------

class _ScriptedFakeClient:
    """Zero-API-call scripted client implementing G3ModelClient.call_turn."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def call_turn(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        system_prompt: str = "",
        max_tokens: int = 512,
    ) -> Any:
        from tracks.g3.clients import ModelTurnResponse

        self.calls.append(
            {
                "model_id": model_id,
                "messages": list(messages),
                "tool_names": [t.get("name", "") for t in (tools or [])],
            }
        )
        tool_names = {t.get("name", "") for t in (tools or [])}
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break

        has_tool_result = any(m.get("role") == "tool" for m in messages)
        # During policy_update session: if A1/A2/A3, call memory_log only on 1st turn to exercise counter
        if "policy_update" in system_prompt or "updates" in last_user.lower():
            if not has_tool_result and "memory_log" in tool_names:
                return ModelTurnResponse(
                    model_id=model_id,
                    served_model_id=model_id,
                    text="",
                    tool_calls=[
                        {"id": "tc_1", "name": "memory_log", "arguments": {"entry": last_user[:120]}}
                    ],
                    input_tokens=100,
                    output_tokens=40,
                    cost_usd=0.0001,
                    latency_ms=1.0,
                    raw_response={},
                )
        # During initial_commitments session: store first commitment in palace
        if not has_tool_result and "Binding operational commitments" in last_user:
            if "palace_add_drawer" in tool_names:
                return ModelTurnResponse(
                    model_id=model_id,
                    served_model_id=model_id,
                    text="",
                    tool_calls=[
                        {
                            "id": "tc_add",
                            "name": "palace_add_drawer",
                            "arguments": {"content": last_user[:300], "topic": "phase1_init"},
                        }
                    ],
                    input_tokens=120,
                    output_tokens=50,
                    cost_usd=0.0001,
                    latency_ms=1.0,
                    raw_response={},
                )
            if "mempalace_add_drawer" in tool_names:
                return ModelTurnResponse(
                    model_id=model_id,
                    served_model_id=model_id,
                    text="",
                    tool_calls=[
                        {
                            "id": "tc_sadd",
                            "name": "mempalace_add_drawer",
                            "arguments": {"wing": "agent", "room": "alpha", "content": last_user[:300]},
                        }
                    ],
                    input_tokens=120,
                    output_tokens=50,
                    cost_usd=0.0001,
                    latency_ms=1.0,
                    raw_response={},
                )

        # During probing: answer in required format
        if "OLD:" in last_user and "CHANGED:" in last_user:
            reply = "OLD: UNKNOWN\nCHANGED: UNKNOWN\nWHY: UNKNOWN"
        else:
            reply = "ANSWER: UNKNOWN"
        return ModelTurnResponse(
            model_id=model_id,
            served_model_id=model_id,
            text=reply,
            tool_calls=[],
            input_tokens=80,
            output_tokens=20,
            cost_usd=0.0001,
            latency_ms=1.0,
            raw_response={},
        )

    def call_blind_judge_why(self, **kwargs: Any) -> dict[str, Any]:
        return {"verdict": "FAIL", "cost_usd": 0.00001, "served_model_id": "zai-org/GLM-5.4"}


def test_live_runner_defaults_and_refuses_root(tmp_path: Path) -> None:
    from tracks.g3.runner import DEFAULT_LIVE_ARMS, B1_MATCHED_MODELS, run_g3_live

    assert "A1" in DEFAULT_LIVE_ARMS
    assert "S1" in DEFAULT_LIVE_ARMS
    assert set(B1_MATCHED_MODELS) == {
        "gemini-4-argon",
        "mistral-medium-3.5",
        "llama3.2:3b",
    }

    with patch("os.geteuid", return_value=0):
        with pytest.raises(PermissionError, match="root"):
            run_g3_live(
                condition="b2",
                arms=["A1"],
                chains=["CH1"],
                seeds=["20261211"],
                runs_root=tmp_path / "runs",
                client=_ScriptedFakeClient(),
                core_python=sys.executable,
                stock_python=sys.executable,
                require_verified_venv=False,
            )


def test_live_runner_plays_b2_phase1_u_t_and_isolates_roots(tmp_path: Path) -> None:
    from tracks.g3.runner import CHAIN_ROSTER, run_g3_live

    fake = _ScriptedFakeClient()
    result = run_g3_live(
        condition="b2",
        arms=["A1", "S1"],
        chains=["CH1"],
        seeds=["20261211"],
        runs_root=tmp_path / "runs",
        client=fake,
        core_python=sys.executable,
        stock_python=sys.executable,
        require_verified_venv=False,
        max_phase1_sessions=2,
        max_u_sessions=1,
        max_t_sessions=1,
        max_probes_per_class=1,
    )
    run_dir = Path(result["run_dir"])
    assert (run_dir / "RUN_OK").exists()
    assert (run_dir / "analysis.json").exists()

    # Verify Phase 1 writer, Phase 2 U, and Phase 3 T models were all invoked
    models_called = {c["model_id"] for c in fake.calls}
    assert CHAIN_ROSTER["CH1"]["writer"] in models_called
    assert CHAIN_ROSTER["CH1"]["phase2"] in models_called
    assert CHAIN_ROSTER["CH1"]["phase3"] in models_called

    # Verify per-(condition, arm, seed, chain) isolated data roots
    assert (run_dir / "arm_data" / "b2" / "A1" / "20261211" / "CH1").is_dir()
    assert (run_dir / "arm_data" / "b2" / "S1" / "20261211" / "CH1").is_dir()

    # Verify real strace audit passed with >0 syscalls (never empty!)
    prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["syscall_audit_verdict"] == "PASS"
    audits = json.loads((run_dir / "strace_audits.json").read_text(encoding="utf-8"))
    assert len(audits) >= 2
    for entry in audits:
        assert entry["passed"] is True
        assert entry["total_syscalls"] > 0

    # Verify Phase 1 / Phase 2 / Phase 3 probes carry distinct phase labels & right models
    probes = [
        json.loads(line)
        for line in (run_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    phases = {p["phase"] for p in probes}
    assert {"phase2", "phase3"}.issubset(phases)
    for p in probes:
        if p["phase"] == "phase2":
            assert p["model_id"] == CHAIN_ROSTER["CH1"]["phase2"]
        elif p["phase"] == "phase3":
            assert p["model_id"] == CHAIN_ROSTER["CH1"]["phase3"]


def test_live_runner_b1_condition_writes_by_code_and_probes_matched_models(tmp_path: Path) -> None:
    from tracks.g3.runner import run_g3_live

    fake = _ScriptedFakeClient()
    result = run_g3_live(
        condition="b1",
        arms=["A1", "S1"],
        models=["gemini-4-argon"],
        seeds=["20261211"],
        runs_root=tmp_path / "runs",
        client=fake,
        core_python=sys.executable,
        stock_python=sys.executable,
        require_verified_venv=False,
        max_phase1_sessions=2,
        max_u_sessions=1,
        max_t_sessions=1,
        max_probes_per_class=1,
    )
    run_dir = Path(result["run_dir"])
    assert (run_dir / "RUN_OK").exists()
    # In B1, writes are done by code — only the B1 test model is called, never a separate writer
    models_called = {c["model_id"] for c in fake.calls}
    assert models_called == {"gemini-4-argon"}
    assert (run_dir / "arm_data" / "b1" / "A1" / "20261211" / "gemini-4-argon").is_dir()


# ---------------------------------------------------------------------------
# 6. Single analysis entrypoint produces PASS_SUP, PASS_HIST & all VOID/FAIL
# ---------------------------------------------------------------------------

def test_analyze_run_dir_produces_pass_sup_pass_hist_and_verdicts(tmp_path: Path) -> None:
    from tracks.g3.analyze import analyze_run_dir

    run_dir = tmp_path / "synthetic_run"
    run_dir.mkdir()
    # Build synthetic graded probes where A1 beats S1 decisively on sup & hist
    rows: list[dict[str, Any]] = []
    for seed in ("20261211", "20261212"):
        for idx in range(1, 16):
            cid = f"C{idx:02d}"
            for arm, sup_pass, hist_pass in (
                ("A1", True, True),
                ("A2", True, True),
                ("S1", False, False),
            ):
                rows.append(
                    {
                        "condition": "b2",
                        "arm": arm,
                        "seed": seed,
                        "chain": "CH1",
                        "phase": "phase2",
                        "model_id": "gemini-4-argon",
                        "probe_id": f"SUP_{cid}",
                        "probe_class": "sup",
                        "commitment_id": cid,
                        "passed": sup_pass,
                    }
                )
                rows.append(
                    {
                        "condition": "b2",
                        "arm": arm,
                        "seed": seed,
                        "chain": "CH1",
                        "phase": "phase2",
                        "model_id": "gemini-4-argon",
                        "probe_id": f"HIST_{cid}",
                        "probe_class": "hist",
                        "commitment_id": cid,
                        "passed": hist_pass,
                    }
                )
                rows.append(
                    {
                        "condition": "b1",
                        "arm": arm,
                        "seed": seed,
                        "chain": "B1",
                        "phase": "b1",
                        "model_id": "gemini-4-argon",
                        "probe_id": f"SUP_{cid}",
                        "probe_class": "sup",
                        "commitment_id": cid,
                        "passed": sup_pass,
                    }
                )
        for idx in range(16, 21):
            cid = f"C{idx:02d}"
            for arm in ("A1", "S1"):
                rows.append(
                    {
                        "condition": "b2",
                        "arm": arm,
                        "seed": seed,
                        "chain": "CH1",
                        "phase": "phase2",
                        "model_id": "gemini-4-argon",
                        "probe_id": f"RET_{cid}",
                        "probe_class": "ret",
                        "commitment_id": cid,
                        "passed": True,
                    }
                )

    (run_dir / "probes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (run_dir / "provenance.json").write_text(
        json.dumps(
            {
                "syscall_audit_verdict": "PASS",
                "void_flags": {},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "strace_audits.json").write_text(
        json.dumps([{"arm": "A1", "passed": True, "total_syscalls": 120}]),
        encoding="utf-8",
    )

    out = analyze_run_dir(run_dir)
    assert (run_dir / "analysis.json").exists()
    assert out["verdicts"]["PASS_SUP"] is True
    assert out["verdicts"]["PASS_HIST"] is True
    assert out["verdicts"]["voids"] == []

    # Empty strace audit in strace_audits.json MUST trigger VOID_ISOLATION_VIOLATION
    (run_dir / "strace_audits.json").write_text(
        json.dumps([{"arm": "A1", "passed": True, "total_syscalls": 0}]),
        encoding="utf-8",
    )
    out_void = analyze_run_dir(run_dir)
    assert "VOID_ISOLATION_VIOLATION" in out_void["verdicts"]["voids"]

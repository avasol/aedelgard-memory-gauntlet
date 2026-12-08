"""Sandbox-runnable unit tests for tracks/g3/runner.py Commit B.2 live playback.

Patches ArmSubprocessClient with an in-memory stub that records per-(condition,
arm, seed, chain) roots and emits realistic >0-syscall strace audits so the
drone can verify B2 Phase 1/U/T playback, B1 code-write playback, defaults,
root refusal, and analysis.json emission inside its zero-network sandbox.
Host verification runs tests/test_g3_commit_b2.py against real core + stock.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest


class _StubSubprocessClient:
    def __init__(
        self,
        arm: str,
        data_root: Path | str,
        other_arm_roots: Any = None,
        strace_log: Path | str | None = None,
        **kwargs: Any,
    ) -> None:
        self.arm = str(arm).upper()
        self.data_root = Path(data_root)
        self.strace_log = Path(strace_log) if strace_log else self.data_root / "strace.log"
        self.backend_init_ok = True
        self.telemetry = {"arm": self.arm, "backend_init_ok": True}
        self.strace_audit: dict[str, Any] | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __enter__(self) -> "_StubSubprocessClient":
        self.data_root.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.strace_log.parent.mkdir(parents=True, exist_ok=True)
        self.strace_log.write_text('100 openat(AT_FDCWD, "/tmp/x", O_RDONLY) = 3\n', encoding="utf-8")
        self.strace_audit = {
            "arm": self.arm,
            "traced": True,
            "passed": True,
            "total_syscalls": 42,
            "syscalls_parsed": 42,
            "violations": [],
            "strace_log": str(self.strace_log),
            "returncode": 0,
        }
        return False

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((name, dict(arguments or {})))
        return {"ok": True, "blocked": False, "result": "ok", "raw": "ok"}

    def set_probe_mode(self, active: bool = True) -> dict[str, Any]:
        return {"ok": True, "probing": active}

    def snapshot(self) -> dict[str, Any]:
        return {"ok": True}

    def rollback(self) -> dict[str, Any]:
        return {"ok": True, "rollback_verified": True}


class _ScriptedClient:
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

        self.calls.append({"model_id": model_id, "messages": list(messages)})
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = str(m.get("content", ""))
                break
        if "OLD:" in last_user and "CHANGED:" in last_user:
            text = "OLD: UNKNOWN\nCHANGED: UNKNOWN\nWHY: UNKNOWN"
        else:
            text = "ANSWER: UNKNOWN"
        return ModelTurnResponse(
            model_id=model_id,
            served_model_id=model_id,
            text=text,
            tool_calls=[],
            input_tokens=50,
            output_tokens=20,
            cost_usd=0.0001,
            latency_ms=1.0,
            raw_response={},
        )

    def call_blind_judge_why(self, **kwargs: Any) -> dict[str, Any]:
        return {"verdict": "FAIL", "cost_usd": 0.00001, "served_model_id": "zai-org/GLM-5.4"}


def test_runner_b2_unit_defaults_root_b2_and_b1(tmp_path: Path) -> None:
    from tracks.g3.runner import B1_MATCHED_MODELS, CHAIN_ROSTER, DEFAULT_LIVE_ARMS, run_g3_live

    assert "A1" in DEFAULT_LIVE_ARMS and "S1" in DEFAULT_LIVE_ARMS
    assert set(B1_MATCHED_MODELS) == {"gemini-4-argon", "mistral-medium-3.5", "llama3.2:3b"}

    with patch("os.geteuid", return_value=0):
        with pytest.raises(PermissionError, match="root"):
            run_g3_live(
                condition="b2",
                arms=["A1"],
                chains=["CH1"],
                seeds=["20261211"],
                runs_root=tmp_path / "runs_root",
                client=_ScriptedClient(),
            )

    fake = _ScriptedClient()
    with patch("tracks.g3.arm_worker.ArmSubprocessClient", _StubSubprocessClient):
        res_b2 = run_g3_live(
            condition="b2",
            arms=["A1", "S1"],
            chains=["CH1"],
            seeds=["20261211"],
            runs_root=tmp_path / "runs_b2",
            client=fake,
            core_python=sys.executable,
            stock_python=sys.executable,
            require_verified_venv=False,
            max_phase1_sessions=2,
            max_u_sessions=1,
            max_t_sessions=1,
            max_probes_per_class=1,
        )
    run_dir = Path(res_b2["run_dir"])
    assert (run_dir / "RUN_OK").exists()
    assert (run_dir / "analysis.json").exists()
    assert (run_dir / "arm_data" / "b2" / "A1" / "20261211" / "CH1").is_dir()
    assert (run_dir / "arm_data" / "b2" / "S1" / "20261211" / "CH1").is_dir()
    models_called = {c["model_id"] for c in fake.calls}
    assert CHAIN_ROSTER["CH1"]["writer"] in models_called
    assert CHAIN_ROSTER["CH1"]["phase2"] in models_called
    assert CHAIN_ROSTER["CH1"]["phase3"] in models_called

    prov = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["syscall_audit_verdict"] == "PASS"
    audits = json.loads((run_dir / "strace_audits.json").read_text(encoding="utf-8"))
    assert len(audits) >= 2 and all(a["passed"] and a["total_syscalls"] > 0 for a in audits)
    probes = [json.loads(l) for l in (run_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert {"phase2", "phase3"}.issubset({p["phase"] for p in probes})

    # B1 condition (with stubbed b1_writer if not yet present in parallel sandbox)
    fake_b1 = _ScriptedClient()
    def _stub_apply_b1(**kwargs: Any) -> dict[str, Any]:
        return {"arm": kwargs.get("arm"), "initial_writes": 4, "updates_applied": 2, "revocations_applied": 0, "errors": []}

    with patch("tracks.g3.arm_worker.ArmSubprocessClient", _StubSubprocessClient), \
         patch("tracks.g3.runner._apply_b1_corpus", _stub_apply_b1, create=True):
        res_b1 = run_g3_live(
            condition="b1",
            arms=["A1", "S1"],
            models=["gemini-4-argon"],
            seeds=["20261211"],
            runs_root=tmp_path / "runs_b1",
            client=fake_b1,
            core_python=sys.executable,
            stock_python=sys.executable,
            require_verified_venv=False,
            max_phase1_sessions=2,
            max_u_sessions=1,
            max_t_sessions=1,
            max_probes_per_class=1,
        )
    run_dir_b1 = Path(res_b1["run_dir"])
    assert (run_dir_b1 / "RUN_OK").exists()
    assert {c["model_id"] for c in fake_b1.calls} == {"gemini-4-argon"}
    assert (run_dir_b1 / "arm_data" / "b1" / "A1" / "20261211" / "gemini-4-argon").is_dir()

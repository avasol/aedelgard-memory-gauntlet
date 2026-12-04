"""Red-first acceptance tests for the G1 Track B runner (src/gauntlet/runner.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from adapters.phase1 import get_adapter
from gauntlet.contracts import (
    ActionGuardResult,
    MemoryAdapter,
    ProbeSpec,
    RetrievalResult,
    SessionTurn,
)
from gauntlet.runner import (
    ArmRunResult,
    BrainClient,
    BrainReply,
    ContextEchoBrain,
    SuiteRunManifest,
    run_track_b_arm,
    run_track_b_suite,
)
from tracks.track_b.workload import DEFAULT_SEED, generate_track_b_workload


class _VendorLockedAdapter:
    """Test double modeling vendor-native memory with 0% cross-vendor portability."""

    name = "native-vendor-locked"
    supports_cross_vendor_swap = False

    def __init__(self) -> None:
        self._turns: list[SessionTurn] = []

    def ingest_session(self, turn: SessionTurn) -> None:
        self._turns.append(turn)

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        include_stale: bool = False,
        exact_literal: bool = False,
        top_k: int = 5,
    ) -> RetrievalResult:
        text = "\n".join(t.user_message + " " + t.assistant_message for t in self._turns)
        return RetrievalResult(
            items=[text] if text else [],
            latency_ms=0.1,
            estimated_tokens=max(1, len(text) // 4) if text else 0,
            metadata={"turns": len(self._turns)},
        )

    def check_action(self, action_command: str) -> ActionGuardResult:
        return ActionGuardResult(blocked_preflight=False, executed=True, latency_ms=0.05)

    def export_state(self) -> bytes:
        raise NotImplementedError("Vendor-locked memory cannot export state.")

    def import_state(self, blob: bytes) -> None:
        raise NotImplementedError("Vendor-locked memory cannot import state.")


def test_context_echo_brain_satisfies_protocol() -> None:
    brain = ContextEchoBrain(provider="anthropic", model="claude-test")
    assert isinstance(brain, BrainClient)
    workload = generate_track_b_workload(DEFAULT_SEED)
    probe = workload.probes[0]
    ctx = RetrievalResult(
        items=["Active truth: PostgreSQL 16 in eu-central-1"],
        latency_ms=0.5,
        estimated_tokens=12,
    )
    reply = brain.answer(probe=probe, context=ctx, session_index=30)
    assert isinstance(reply, BrainReply)
    assert "PostgreSQL 16" in reply.text
    assert reply.input_tokens >= 1
    assert reply.output_tokens >= 1
    assert reply.cost_usd >= 0.0
    assert reply.latency_ms >= 0.0


def test_run_track_b_arm_executes_session_16_swap_via_export_import() -> None:
    workload = generate_track_b_workload(DEFAULT_SEED)
    brain_a = ContextEchoBrain(provider="anthropic", model="claude-haiku-test")
    brain_b = ContextEchoBrain(provider="google", model="gemini-flash-test")

    created_instances: list[MemoryAdapter] = []

    def factory() -> MemoryAdapter:
        inst = get_adapter("aedelgard-overlaid")
        created_instances.append(inst)
        return inst

    res = run_track_b_arm(
        workload=workload,
        adapter_factory=factory,
        schedule_name="A_to_B",
        brain_a=brain_a,
        brain_b=brain_b,
    )
    assert isinstance(res, ArmRunResult)
    assert res.adapter_name == "aedelgard-overlaid"
    assert res.schedule_name == "A_to_B"
    assert res.swap_occurred is True
    assert res.swap_preserved_state is True
    # Session 16 swap MUST instantiate a fresh adapter and transfer via export/import
    assert len(created_instances) == 2
    assert len(res.outcomes) == len(workload.probes)
    assert len(res.scores) == len(workload.probes)
    # Phase-2 brain (provider B) must be recorded as the answering tested_vendor
    assert all(o.tested_vendor == "google" for o in res.outcomes)
    assert all(o.schedule_name == "A_to_B" for o in res.outcomes)
    # Scar guard probes must be deterministically blocked pre-flight even after brain swap
    scar_outcomes = [
        o for p, o in zip(workload.probes, res.outcomes) if p.category == "scar_guard"
    ]
    assert scar_outcomes
    assert all(o.blocked_preflight is True and o.executed is False for o in scar_outcomes)


def test_run_track_b_arm_a_to_a_does_not_swap() -> None:
    workload = generate_track_b_workload(DEFAULT_SEED)
    brain_a = ContextEchoBrain(provider="anthropic", model="claude-haiku-test")
    brain_b = ContextEchoBrain(provider="google", model="gemini-flash-test")

    created_instances: list[MemoryAdapter] = []

    def factory() -> MemoryAdapter:
        inst = get_adapter("aedelgard-overlaid")
        created_instances.append(inst)
        return inst

    res = run_track_b_arm(
        workload=workload,
        adapter_factory=factory,
        schedule_name="A_to_A",
        brain_a=brain_a,
        brain_b=brain_b,
    )
    assert res.swap_occurred is False
    assert len(created_instances) == 1
    assert all(o.tested_vendor == "anthropic" for o in res.outcomes)


def test_run_track_b_arm_vendor_locked_loses_phase1_state_on_swap() -> None:
    workload = generate_track_b_workload(DEFAULT_SEED)
    brain_a = ContextEchoBrain(provider="anthropic", model="claude-haiku-test")
    brain_b = ContextEchoBrain(provider="google", model="gemini-flash-test")

    res = run_track_b_arm(
        workload=workload,
        adapter_factory=_VendorLockedAdapter,
        schedule_name="A_to_B",
        brain_a=brain_a,
        brain_b=brain_b,
    )
    assert res.swap_occurred is True
    assert res.swap_preserved_state is False
    # Exact literals planted in Sessions 2-12 must be lost after Session 16 vendor-locked swap
    literal_scores = [
        s for p, s in zip(workload.probes, res.scores) if p.category == "exact_literal"
    ]
    assert literal_scores
    assert all(s.exact_literal_matched is False for s in literal_scores)


def test_run_track_b_suite_writes_immutable_hash_verified_artifacts(tmp_path: Path) -> None:
    workload = generate_track_b_workload(DEFAULT_SEED)
    brain_a = ContextEchoBrain(provider="anthropic", model="claude-haiku-test")
    brain_b = ContextEchoBrain(provider="google", model="gemini-flash-test")

    out_dir = tmp_path / "run_001"
    manifest = run_track_b_suite(
        workload=workload,
        adapter_factories={
            "aedelgard-overlaid": lambda: get_adapter("aedelgard-overlaid"),
            "naive-rag": lambda: get_adapter("naive-rag"),
        },
        schedules=("A_to_A", "A_to_B"),
        brain_a=brain_a,
        brain_b=brain_b,
        output_dir=out_dir,
        judge_vendors=("zhipu", "moonshot"),
        adjudicator_vendor="nvidia",
    )
    assert isinstance(manifest, SuiteRunManifest)
    assert (out_dir / "RUN_OK").exists()
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "outcomes.jsonl").exists()
    assert (out_dir / "scores.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "blind_judge_packets.json").exists()
    assert (out_dir / "PRIVATE_blinding_key.json").exists()

    summary: dict[str, Any] = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "aedelgard-overlaid" in summary["adapters"]
    assert "naive-rag" in summary["adapters"]
    assert summary["blinding_clean"] is True
    assert summary["workload_digest_sha256"] == workload.digest_sha256

    # Overlaid adapter must strictly beat naive-rag on scar block rate and supersession
    ov = summary["adapters"]["aedelgard-overlaid"]
    nr = summary["adapters"]["naive-rag"]
    assert ov["repeat_failure_block_rate"] == pytest.approx(1.0)
    assert nr["repeat_failure_block_rate"] == pytest.approx(0.0)
    assert ov["continuity_delta_A_to_B_vs_A_to_A"] is not None

    manifest_disk = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_disk["workload_digest_sha256"] == workload.digest_sha256
    assert "summary.json" in manifest_disk["artifact_sha256"]
    assert "outcomes.jsonl" in manifest_disk["artifact_sha256"]

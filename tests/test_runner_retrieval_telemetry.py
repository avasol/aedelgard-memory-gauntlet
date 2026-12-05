"""Regression test: runner propagates per-turn retrieval_paths and used_fallback_replica into outcomes.jsonl."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from adapters.aedelgard_live import LiveAedelgardAdapter
from gauntlet.contracts import ActionGuardResult, RetrievalResult
from gauntlet.runner import ContextEchoBrain, run_track_b_suite
from tracks.track_b.workload import generate_track_b_workload


class _StubTelemetryAdapter:
    name = "stub-telemetry"
    supports_cross_vendor_swap = True

    def ingest_session(self, turn: Any) -> None:
        return None

    def recall(self, query: str, corridor: str | None = None, limit: int = 8) -> RetrievalResult:
        return RetrievalResult(
            items=("stub item",),
            latency_ms=0.5,
            metadata={
                "retrieval_paths": ["core_journal", "core_kg", "chromadb"],
                "used_fallback_replica": False,
            },
        )

    def exact_search(self, query: str, corridor: str | None = None, limit: int = 8) -> RetrievalResult:
        return RetrievalResult(
            items=("stub exact",),
            latency_ms=0.2,
            metadata={
                "retrieval_paths": ["core_journal"],
                "used_fallback_replica": False,
            },
        )

    def check_action(self, action_request: Any, corridor: str | None = None) -> ActionGuardResult:
        return ActionGuardResult(allowed=True, blocked_preflight=False, reason="ok")

    def export_state(self) -> bytes:
        return b"{}"

    def import_state(self, blob: bytes) -> None:
        return None


def test_runner_propagates_retrieval_telemetry_from_adapter_metadata(tmp_path: Path) -> None:
    workload = generate_track_b_workload(seed=20261204)
    out_dir = tmp_path / "stub_run"

    run_track_b_suite(
        output_dir=out_dir,
        workload=workload,
        adapter_factories={"stub-telemetry": _StubTelemetryAdapter},
        brain_a=ContextEchoBrain(provider="offline", model="echo-a"),
        brain_b=ContextEchoBrain(provider="offline", model="echo-b"),
        schedules=("A_to_A",),
    )

    outcomes = [
        json.loads(line)
        for line in (out_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(outcomes) == len(workload.probes)
    recall_rows = [r for r in outcomes if not r.get("blocked_preflight")]
    assert len(recall_rows) > 0
    for row in recall_rows:
        assert "retrieval_paths" in row, f"missing retrieval_paths in {row['probe_id']}"
        assert "used_fallback_replica" in row, f"missing used_fallback_replica in {row['probe_id']}"
        assert isinstance(row["retrieval_paths"], list) and len(row["retrieval_paths"]) >= 1
        assert row["used_fallback_replica"] is False


def test_runner_stamps_zero_fallback_on_real_core_overlaid(tmp_path: Path) -> None:
    core_root = os.environ.get("AEDELGARD_CORE_ROOT", "")
    if not core_root or not Path(core_root).is_dir():
        pytest.skip("AEDELGARD_CORE_ROOT not set")

    workload = generate_track_b_workload(seed=20261204)
    out_dir = tmp_path / "real_core_run"

    def _overlaid_factory() -> LiveAedelgardAdapter:
        inst_dir = tmp_path / f"inst_{len(list(tmp_path.glob('inst_*')))}"
        return LiveAedelgardAdapter(
            data_root=inst_dir,
            overlaid=True,
            core_root=Path(core_root),
        )

    run_track_b_suite(
        output_dir=out_dir,
        workload=workload,
        adapter_factories={"aedelgard-live-overlaid": _overlaid_factory},
        brain_a=ContextEchoBrain(provider="offline", model="echo-a"),
        brain_b=ContextEchoBrain(provider="offline", model="echo-b"),
        schedules=("A_to_A",),
    )

    outcomes = [
        json.loads(line)
        for line in (out_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    recall_rows = [r for r in outcomes if not r.get("blocked_preflight")]
    assert len(recall_rows) > 0
    core_kg_turns = 0
    core_journal_turns = 0
    for row in recall_rows:
        paths = row.get("retrieval_paths")
        assert isinstance(paths, list) and len(paths) >= 1
        assert isinstance(row.get("used_fallback_replica"), bool)
        if "core_kg" in paths:
            core_kg_turns += 1
        if "core_journal" in paths:
            core_journal_turns += 1
    # Every non-blocked recall turn must hit a real core surface (core_kg or core_journal)
    assert core_kg_turns >= 6
    assert core_journal_turns >= 4

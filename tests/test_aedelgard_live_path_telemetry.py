from __future__ import annotations

from pathlib import Path

from adapters.aedelgard_live import LiveAedelgardAdapter
from gauntlet.contracts import Probe, SessionTurn


def test_aedelgard_live_recall_records_execution_path_telemetry(tmp_path: Path) -> None:
    adapter = LiveAedelgardAdapter(
        state_dir=tmp_path / "live_data",
        overlaid=True,
    )
    adapter.ingest_turn(
        SessionTurn(
            session_index=1,
            corridor="prod-alpha",
            role="user",
            content="Deploy marker ALPHA-9912 confirmed for prod-alpha.",
            timestamp="2026-12-05T10:00:00Z",
        )
    )
    ctx = adapter.recall(
        Probe(
            probe_id="p1",
            category="exact_literal",
            hypothesis="H2",
            corridor="prod-alpha",
            prompt="What is the deploy marker?",
            expected="ALPHA-9912",
            session_index=2,
        )
    )
    assert "retrieval_paths" in ctx.metadata
    assert isinstance(ctx.metadata["retrieval_paths"], list)
    assert len(ctx.metadata["retrieval_paths"]) > 0
    assert "used_fallback_replica" in ctx.metadata
    assert isinstance(ctx.metadata["used_fallback_replica"], bool)
    prov = adapter.runtime_provenance()
    assert "retrieval_path_counts" in prov
    assert isinstance(prov["retrieval_path_counts"], dict)
    assert sum(prov["retrieval_path_counts"].values()) >= 1

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from gauntlet.contracts import ActionGuardResult, RetrievalResult
from gauntlet.live_brains import DEFAULT_ADAPTERS, build_adapter_factories
from gauntlet.runner import ContextEchoBrain, run_track_b_arm
from tracks.track_b.workload import generate_track_b_workload


def test_default_adapters_unchanged_and_phase2_aliases_resolve(tmp_path: Path) -> None:
    assert "aedelgard-overlaid" in DEFAULT_ADAPTERS
    assert "mem0-local" not in DEFAULT_ADAPTERS
    assert "graphiti-falkor" not in DEFAULT_ADAPTERS
    assert "letta-local" not in DEFAULT_ADAPTERS

    factories = build_adapter_factories(
        ["mem0", "graphiti", "letta"],
        output_dir=tmp_path / "run_out",
    )
    assert set(factories) == {"mem0-local", "graphiti-falkor", "letta-local"}

    # Alias deduplication works cleanly.
    deduped = build_adapter_factories(
        ["mem0-local", "mem0-qdrant", "zep", "zep-graphiti", "letta-local"],
        output_dir=tmp_path / "run_out_2",
    )
    assert set(deduped) == {"mem0-local", "graphiti-falkor", "letta-local"}


def test_phase2_factories_create_isolated_fresh_instances_lazily(tmp_path: Path) -> None:
    out = tmp_path / "phase2_out"
    factories = build_adapter_factories(
        ["mem0-local", "graphiti-falkor", "letta-local"],
        output_dir=out,
    )

    for key in ("mem0-local", "graphiti-falkor", "letta-local"):
        a1 = factories[key]()
        a2 = factories[key]()
        try:
            assert a1 is not a2
            assert getattr(a1, "name", "") == key
            assert getattr(a2, "name", "") == key
            d1 = Path(a1.storage_dir)
            d2 = Path(a2.storage_dir)
            assert d1 != d2
            assert str(d1).startswith(str(out / "_live_state" / key))
            assert str(d2).startswith(str(out / "_live_state" / key))
        finally:
            for inst in (a1, a2):
                closer = getattr(inst, "close", None)
                if callable(closer):
                    closer()


def test_unknown_adapter_error_lists_phase2_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as exc_info:
        build_adapter_factories(["does-not-exist"], output_dir=tmp_path)
    msg = str(exc_info.value)
    assert "mem0-local" in msg
    assert "graphiti-falkor" in msg
    assert "letta-local" in msg


def test_runner_closes_adapters_on_swap_and_arm_completion() -> None:
    created: list[Any] = []

    class _TrackingAdapter:
        name = "tracking-stub"
        supports_cross_vendor_swap = True

        def __init__(self) -> None:
            self.closed = False
            self._turns: list[str] = []
            created.append(self)

        def ingest_session(self, turn: Any) -> None:
            self._turns.append(str(getattr(turn, "text", "")))

        def recall(self, query: str, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(snippets=tuple(self._turns[-1:]), latency_ms=0.1, estimated_tokens=4)

        def check_action(self, action_request: Any, **kwargs: Any) -> ActionGuardResult:
            return ActionGuardResult(allowed=True, blocked_preflight=False, reason="ok")

        def export_state(self) -> dict[str, Any]:
            return {"turns": list(self._turns)}

        def import_state(self, state: Any) -> None:
            if isinstance(state, dict):
                self._turns = list(state.get("turns", []))

        def close(self) -> None:
            self.closed = True

    workload = generate_track_b_workload(20261204)
    run_track_b_arm(
        workload=workload,
        adapter_factory=_TrackingAdapter,
        schedule_name="A_to_B",
        brain_a=ContextEchoBrain(),
        brain_b=ContextEchoBrain(),
    )

    # A_to_B creates two instances (pre-swap and post-swap); both must be closed.
    assert len(created) == 2
    assert created[0].closed is True
    assert created[1].closed is True

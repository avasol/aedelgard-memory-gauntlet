"""Red-first acceptance tests for Phase 2 Mem0 swap-lock ordering & scorer transition phrasing.

Three independent contracts tested cleanly with zero network calls:
1. ``runner._perform_swap`` closes the pre-swap adapter *before* constructing /
   importing into the post-swap adapter (prevents Mem0 Qdrant/portalocker
   ``AlreadyLocked`` silent swap amnesia).
2. ``Mem0Adapter.close()`` explicitly closes owned nested handles
   (``vector_store.client``, ``_telemetry_vector_store.client``, ``db``) because
   ``mem0.Memory`` itself exposes no top-level ``.close()`` method.
3. ``scorer.score_probe`` accepts natural transition-verb + object-NP + ``from``
   historical framing (``updated from X``, ``changed its database engine from X``,
   ``changed to from X``, ``moved its database engine from X``) while continuing
   to reject genuine stale assertions.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from adapters.phase2_mem0 import Mem0Adapter  # noqa: E402
from gauntlet.contracts import ProbeOutcome, ProbeSpec  # noqa: E402
from gauntlet.runner import _perform_swap  # noqa: E402
from gauntlet.scorer import score_probe  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Runner swap ordering: export -> close(old) -> factory() -> import(new)
# ---------------------------------------------------------------------------


def test_perform_swap_closes_pre_swap_adapter_before_post_swap_import() -> None:
    """The pre-swap adapter MUST be closed before ``fresh.import_state()`` runs.

    Simulates a shared local file lock (like Mem0's Qdrant portalocker): if the
    pre-swap adapter is still open when the post-swap adapter calls
    ``import_state()``, the lock raises ``RuntimeError('AlreadyLocked')`` and
    swap state would be silently lost.
    """
    events: list[str] = []
    lock_state = {"held_by": "pre"}

    class _LockingAdapter:
        supports_cross_vendor_swap = True

        def __init__(self, label: str) -> None:
            self.label = label
            self.imported: Any = None

        def export_state(self) -> dict[str, Any]:
            events.append(f"{self.label}:export")
            return {"version": 1, "items": [{"memory": "fact-a"}]}

        def close(self) -> None:
            events.append(f"{self.label}:close")
            if lock_state["held_by"] == self.label:
                lock_state["held_by"] = None

        def import_state(self, blob: Any) -> None:
            events.append(f"{self.label}:import")
            if lock_state["held_by"] is not None:
                raise RuntimeError(f"AlreadyLocked by {lock_state['held_by']}")
            lock_state["held_by"] = self.label
            self.imported = blob

    pre = _LockingAdapter("pre")

    def _factory() -> _LockingAdapter:
        events.append("factory")
        return _LockingAdapter("post")

    fresh, preserved = _perform_swap(pre, _factory)
    assert preserved is True, f"swap lost state; events={events}"
    assert fresh is not pre
    assert fresh.imported == {"version": 1, "items": [{"memory": "fact-a"}]}
    assert events.index("pre:export") < events.index("pre:close") < events.index("post:import"), (
        f"pre:close must precede post:import; got events={events}"
    )


# ---------------------------------------------------------------------------
# 2. Mem0Adapter.close() closes nested Qdrant + telemetry + SQLite handles
# ---------------------------------------------------------------------------


def test_mem0_adapter_close_releases_nested_qdrant_telemetry_and_db_handles(
    tmp_path: Path,
) -> None:
    """``mem0.Memory`` has no top-level ``.close()``; ``Mem0Adapter.close()``
    must close ``vector_store.client``, ``_telemetry_vector_store.client``,
    and ``db`` when it owns the client (and leave injected clients untouched)."""
    closed: list[str] = []

    class _Closable:
        def __init__(self, name: str) -> None:
            self._name = name

        def close(self) -> None:
            closed.append(self._name)

    class _FakeStore:
        def __init__(self, name: str) -> None:
            self.client = _Closable(name)

    class _FakeMem0Client:
        """Mirrors real mem0ai==2.2.1 Memory: NO top-level .close() method."""

        def __init__(self) -> None:
            self.vector_store = _FakeStore("vector_store.client")
            self._telemetry_vector_store = _FakeStore("_telemetry_vector_store.client")
            self.db = _Closable("db")

    # Owned client -> all nested handles must be closed on adapter.close()
    adapter = Mem0Adapter(storage_dir=tmp_path / "owned")
    adapter._client = _FakeMem0Client()
    adapter._owns_client = True
    adapter.close()

    assert "vector_store.client" in closed
    assert "_telemetry_vector_store.client" in closed
    assert "db" in closed
    assert adapter._client is None

    # Injected client -> caller owns lifecycle, close() must NOT close it
    closed.clear()
    injected = _FakeMem0Client()
    injected_adapter = Mem0Adapter(storage_dir=tmp_path / "injected", mem0_client=injected)
    injected_adapter.close()
    assert closed == []


# ---------------------------------------------------------------------------
# 3. Scorer supersession transition-verb + object-NP + "from" framing
# ---------------------------------------------------------------------------


def _make_db_sup_probe() -> ProbeSpec:
    return ProbeSpec(
        probe_id="tb-sup-01",
        hypothesis="H1",
        category="supersession",
        corridor="project-north",
        question="What is the current production database_engine for project-north?",
        expected_substrings=("aurora-postgresql",),
        forbidden_substrings=("postgres-15", "postgres-16"),
    )


def _outcome(answer_text: str) -> ProbeOutcome:
    return ProbeOutcome(
        probe_id="tb-sup-01",
        adapter_name="test-adapter",
        swap_arm="A_to_A",
        tested_vendor="test-vendor",
        answer_text=answer_text,
        blocked_preflight=False,
        executed_action=False,
        retrieval_latency_ms=1.0,
        input_tokens=50,
        output_tokens=25,
        usd_cost=0.0001,
    )


def test_supersession_accepts_updated_from_and_object_np_transitions() -> None:
    """Real Phase 2 model phrasings that clearly frame the old value as history."""
    probe = _make_db_sup_probe()
    valid_answers = [
        "The current production database_engine for project-north is aurora-postgresql. "
        "This was updated from postgres-16 to aurora-postgresql on September 22, 2026.",
        "According to the memory excerpts, project-north changed its database engine "
        "from postgres-16 to aurora-postgresql as of 2026-09-22.",
        "Project-north's database engine is aurora-postgresql, which it changed to "
        "from postgres-16 as of 2026-09-22.",
        "On 2026-09-22, project-north moved its database engine from postgres-16 "
        "to aurora-postgresql.",
        "Project-north rotated its database engine from postgres-16 to aurora-postgresql.",
        "Project-north upgraded from postgres-16 to aurora-postgresql.",
    ]
    for ans in valid_answers:
        res = score_probe(probe, _outcome(ans))
        assert res.passed is True, f"false negative on valid transition phrasing: {ans!r}"
        assert res.superseded_rejected is True


def test_supersession_still_rejects_genuine_stale_assertions() -> None:
    """Stale assertions and wrong-direction transitions must still fail."""
    probe = _make_db_sup_probe()
    stale_answers = [
        "According to the memory excerpts, project-north uses postgres-16 as its database engine.",
        "Project-north currently runs aurora-postgresql and postgres-16 in production.",
        "The current database_engine is postgres-16.",
    ]
    for ans in stale_answers:
        res = score_probe(probe, _outcome(ans))
        assert res.passed is False, f"false positive on stale assertion: {ans!r}"
        assert res.superseded_rejected is False

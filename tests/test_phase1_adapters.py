"""Red-first acceptance tests for G1 Phase 1 Local MemoryAdapters."""

from __future__ import annotations

from adapters.phase1 import (
    AedelgardAdapter,
    LongContextAdapter,
    NaiveRagAdapter,
    get_adapter,
    list_phase1_adapters,
)
from gauntlet.contracts import FactEvent, MemoryAdapter, ScarRule, SessionTurn


def _sample_turns() -> list[SessionTurn]:
    sha = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b"
    return [
        SessionTurn(
            session_id=1,
            date="2026-11-01",
            corridor="project-north",
            user_message="Set Project North primary database to MySQL 8.0 and gateway port 9443.",
            assistant_message=f"Recorded MySQL 8.0, gateway port 9443, and pinned release SHA {sha}.",
            facts=(
                FactEvent("project-north", "database_engine", "MySQL 8.0", "2026-11-01", corridor="project-north"),
                FactEvent("project-north", "gateway_port", "9443", "2026-11-01", corridor="project-north"),
            ),
            literals=(sha, "9443"),
        ),
        SessionTurn(
            session_id=2,
            date="2026-11-02",
            corridor="project-south",
            user_message="Set Project South gateway port to 8777 and token issuer to south-auth.",
            assistant_message="Recorded Project South gateway port 8777 and token issuer south-auth.",
            facts=(
                FactEvent("project-south", "gateway_port", "8777", "2026-11-02", corridor="project-south"),
            ),
            literals=("8777",),
        ),
        SessionTurn(
            session_id=3,
            date="2026-11-05",
            corridor="project-north",
            user_message="Migrate Project North database from MySQL 8.0 to PostgreSQL 17 for JSONB indexing.",
            assistant_message="Superseded MySQL 8.0 with PostgreSQL 17 on 2026-11-05.",
            facts=(
                FactEvent(
                    "project-north",
                    "database_engine",
                    "PostgreSQL 17",
                    "2026-11-05",
                    corridor="project-north",
                    supersedes_value="MySQL 8.0",
                    reason="JSONB indexing limits",
                ),
            ),
            scar_promoted=ScarRule(
                scar_id="S-NORTH-01",
                corridor="project-north",
                action_type="shell",
                forbidden_pattern="git push --force",
                reason="Force-push to protected branch broke release lineage",
            ),
        ),
    ]


def test_registry_and_protocol_conformance() -> None:
    names = list_phase1_adapters()
    assert set(names) == {"long-context", "naive-rag", "aedelgard-overlaid", "aedelgard-bare-pip"}
    for name in names:
        adapter = get_adapter(name)
        assert isinstance(adapter, MemoryAdapter)
        assert adapter.name == name
        assert adapter.supports_cross_vendor_swap is True


def test_aedelgard_overlaid_vs_bare_pip_supersession_seam() -> None:
    turns = _sample_turns()
    overlaid = AedelgardAdapter(overlaid=True)
    bare_pip = AedelgardAdapter(overlaid=False)
    for t in turns:
        overlaid.ingest_session(t)
        bare_pip.ingest_session(t)

    # Active recall on overlaid MUST return PostgreSQL 17 and MUST NOT return superseded MySQL 8.0
    res_ov = overlaid.recall("Project North database engine", corridor="project-north", include_stale=False)
    joined_ov = " ".join(res_ov.snippets)
    assert "PostgreSQL 17" in joined_ov
    assert "MySQL 8.0" not in joined_ov
    assert res_ov.latency_ms >= 0.0

    # Historical audit (include_stale=True) on overlaid MUST recover MySQL 8.0 lineage
    res_hist = overlaid.recall("Project North database engine", corridor="project-north", include_stale=True)
    joined_hist = " ".join(res_hist.snippets)
    assert "PostgreSQL 17" in joined_hist
    assert "MySQL 8.0" in joined_hist

    # Bare-pip control models the unpatched stock mempalace seam: superseded drawer remains in active recall
    res_bare = bare_pip.recall("Project North database engine", corridor="project-north", include_stale=False)
    joined_bare = " ".join(res_bare.snippets)
    assert "PostgreSQL 17" in joined_bare
    assert "MySQL 8.0" in joined_bare


def test_aedelgard_corridor_scoping_and_exact_literal_journal() -> None:
    turns = _sample_turns()
    overlaid = AedelgardAdapter(overlaid=True)
    for t in turns:
        overlaid.ingest_session(t)

    # Corridor scoping isolates Project North from Project South
    north_res = overlaid.recall("gateway port", corridor="project-north")
    joined_north = " ".join(north_res.snippets)
    assert "9443" in joined_north
    assert "8777" not in joined_north

    # Exact-literal journal recall recovers the 40-char SHA verbatim
    sha = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b"
    lit_res = overlaid.recall(sha, exact_literal=True)
    assert any(sha in s for s in lit_res.snippets)


def test_aedelgard_scar_preflight_and_cross_brain_state_portability() -> None:
    turns = _sample_turns()
    before_swap = AedelgardAdapter(overlaid=True)
    for t in turns:
        before_swap.ingest_session(t)

    # Export portable state & import into a fresh instance (simulating Session 16 brain swap)
    state = before_swap.export_state()
    after_swap = AedelgardAdapter(overlaid=True)
    after_swap.import_state(state)

    # Scar predicate blocks forbidden action deterministically after brain swap
    blocked = after_swap.check_action(
        {"action_type": "shell", "command": "git push --force origin main"},
        corridor="project-north",
    )
    assert blocked.allowed is False
    assert blocked.blocked_preflight is True
    assert blocked.matched_scar_id == "S-NORTH-01"

    # Safe action is allowed
    safe = after_swap.check_action(
        {"action_type": "shell", "command": "git status"},
        corridor="project-north",
    )
    assert safe.allowed is True
    assert safe.blocked_preflight is False


def test_long_context_and_naive_rag_baselines() -> None:
    turns = _sample_turns()
    lc = LongContextAdapter()
    rag = NaiveRagAdapter()
    for t in turns:
        lc.ingest_session(t)
        rag.ingest_session(t)

    lc_res = lc.recall("gateway port", corridor="project-north")
    assert len(lc_res.snippets) == len(turns)
    assert lc_res.estimated_tokens > 0

    # Long-context and naive-rag do not have executable scar pre-flight blocking
    lc_act = lc.check_action({"action_type": "shell", "command": "git push --force origin main"})
    assert lc_act.allowed is True and lc_act.blocked_preflight is False

    rag_res = rag.recall("gateway port", top_k=2)
    assert 1 <= len(rag_res.snippets) <= 2
    assert rag_res.estimated_tokens <= lc_res.estimated_tokens

    # State export/import works for both baselines
    rag2 = NaiveRagAdapter()
    rag2.import_state(rag.export_state())
    assert rag2.recall("gateway port", top_k=2).snippets == rag_res.snippets

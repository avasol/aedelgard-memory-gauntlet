"""Red-first G2 v1.2 behavioral Rule 4 acceptance tests for adapters/aedelgard_live.py.

Verifies by BEHAVIOR (not merely banned function names) that:
1. _redact_superseded is completely removed from adapters/aedelgard_live.py.
2. Active recall does NOT blank or rewrite superseded value substrings inside active drawers.
3. Stock (overlaid=False) recall returns ONLY what its own searcher returns, in the
   searcher's exact rank order — zero adapter-owned journal drawers merged, zero re-ranking.
4. Overlaid / memory-only (overlaid=True) non-literal recall preserves the exact order
   returned by core_palace_searcher with zero adapter-owned journal drawers merged and
   zero adapter-side re-ranking.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from adapters.aedelgard_live import LiveAedelgardAdapter
from gauntlet.contracts import FactEvent, SessionTurn

ADAPTER_PATH = Path(__file__).resolve().parent.parent / "adapters" / "aedelgard_live.py"


def test_redact_superseded_completely_removed() -> None:
    source = ADAPTER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    func_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "_redact_superseded" not in func_names
    assert "_redact_superseded" not in source


def test_active_recall_does_not_redact_active_turn_text(tmp_path: Path) -> None:
    adapter = LiveAedelgardAdapter(data_root=tmp_path / "mind_no_redact", overlaid=True)
    try:
        adapter.ingest_session(
            SessionTurn(
                session_id=1,
                date="2026-10-01",
                corridor="ops-alpha",
                user_message="Set deployment_tool to LEGACY_RUNNER_99.",
                assistant_message="Recorded deployment_tool = LEGACY_RUNNER_99.",
                facts=(
                    FactEvent(
                        subject="ops-alpha",
                        predicate="deployment_tool",
                        value="LEGACY_RUNNER_99",
                        date="2026-10-01",
                        corridor="ops-alpha",
                    ),
                ),
            )
        )
        adapter.ingest_session(
            SessionTurn(
                session_id=2,
                date="2026-10-05",
                corridor="ops-alpha",
                user_message="Switch deployment_tool from LEGACY_RUNNER_99 to MODERN_RUNNER_42.",
                assistant_message="Updated deployment_tool: replaced LEGACY_RUNNER_99 with MODERN_RUNNER_42.",
                facts=(
                    FactEvent(
                        subject="ops-alpha",
                        predicate="deployment_tool",
                        value="MODERN_RUNNER_42",
                        date="2026-10-05",
                        corridor="ops-alpha",
                        supersedes_value="LEGACY_RUNNER_99",
                    ),
                ),
            )
        )

        res = adapter.recall(
            "What is the current deployment_tool for ops-alpha?",
            corridor="ops-alpha",
            include_stale=False,
        )
        joined = "\n".join(res.items)
        assert "MODERN_RUNNER_42" in joined
        # Active Turn 2's own text mentions LEGACY_RUNNER_99 — adapter must NOT redact it!
        assert "LEGACY_RUNNER_99" in joined, (
            "Adapter redacted superseded substring out of an active drawer; "
            "benchmark code must not blank active text."
        )
        assert "[superseded]" not in joined.lower()
    finally:
        adapter.close()


def test_stock_arm_returns_only_own_searcher_hits_in_exact_order(
    tmp_path: Path, monkeypatch: Any
) -> None:
    adapter = LiveAedelgardAdapter(data_root=tmp_path / "mind_stock_pure", overlaid=False)
    try:
        adapter.ingest_session(
            SessionTurn(
                session_id=1,
                date="2026-10-01",
                corridor="prod-alpha",
                user_message="Extra journal canary UNIQUE_JOURNAL_CANARY_777 for deploy.",
                assistant_message="Logged UNIQUE_JOURNAL_CANARY_777.",
            )
        )

        sentinel_hits = [
            "ZZZ_FIRST_BY_SEARCHER_RANK_1",
            "AAA_SECOND_BY_SEARCHER_RANK_2",
            "MMM_THIRD_BY_SEARCHER_RANK_3",
        ]

        def fake_palace_search(
            query: str,
            *,
            k: int,
            corridor: str | None = None,
            include_stale: bool = False,
        ) -> list[str]:
            return list(sentinel_hits[:k])

        monkeypatch.setattr(adapter, "_palace_recall", fake_palace_search)
        res = adapter.recall(
            "UNIQUE_JOURNAL_CANARY_777 deploy",
            corridor="prod-alpha",
            k=5,
            include_stale=False,
        )
        assert list(res.items) == sentinel_hits, (
            f"Stock arm must return ONLY its own searcher hits in exact rank order; got {res.items!r}"
        )
    finally:
        adapter.close()


def test_overlaid_memory_only_preserves_searcher_order_and_merges_no_adapter_journal(
    tmp_path: Path, monkeypatch: Any
) -> None:
    adapter = LiveAedelgardAdapter(data_root=tmp_path / "mind_overlaid_pure", overlaid=True)
    try:
        adapter.ingest_session(
            SessionTurn(
                session_id=1,
                date="2026-10-01",
                corridor="prod-alpha",
                user_message="Extra journal canary OVERLAID_JOURNAL_CANARY_888 for deploy.",
                assistant_message="Logged OVERLAID_JOURNAL_CANARY_888.",
            )
        )

        sentinel_hits = [
            "ZZZ_CORE_RANK_1",
            "AAA_CORE_RANK_2",
            "MMM_CORE_RANK_3",
        ]

        def fake_palace_search(
            query: str,
            *,
            k: int,
            corridor: str | None = None,
            include_stale: bool = False,
        ) -> list[str]:
            return list(sentinel_hits[:k])

        monkeypatch.setattr(adapter, "_palace_recall", fake_palace_search)
        res = adapter.recall(
            "OVERLAID_JOURNAL_CANARY_888 deploy",
            corridor="prod-alpha",
            k=5,
            include_stale=False,
        )
        joined = "\n".join(res.items)
        assert "OVERLAID_JOURNAL_CANARY_888" not in joined, (
            "Overlaid non-literal recall must NOT merge extra drawers from adapter journal."
        )
        assert list(res.items[:3]) == sentinel_hits, (
            f"Overlaid recall must preserve core searcher's exact rank order; got {res.items!r}"
        )
    finally:
        adapter.close()

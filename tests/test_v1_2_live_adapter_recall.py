from __future__ import annotations

from pathlib import Path

from adapters.aedelgard_live import LiveAedelgardAdapter
from gauntlet.contracts import FactEvent, SessionTurn


def _build_sample_turns() -> list[SessionTurn]:
    return [
        SessionTurn(
            session_id=1,
            date="2026-09-01",
            corridor="project-north",
            user_message="Initial project-north database setup.",
            assistant_message="Recorded database_engine = postgres-15 for project-north.",
            facts=(
                FactEvent(
                    subject="project-north",
                    predicate="database_engine",
                    value="postgres-15",
                    date="2026-09-01",
                    corridor="project-north",
                ),
            ),
        ),
        SessionTurn(
            session_id=2,
            date="2026-09-02",
            corridor="project-north",
            user_message=(
                "Project-north sync: pin the vendored helper to commit "
                "6536b5a0b2b5c0ec60985f162086c674021e77f8 and health probe port 50880."
            ),
            assistant_message="Logged under project-north: helper commit and port 50880 recorded.",
        ),
        SessionTurn(
            session_id=3,
            date="2026-09-03",
            corridor="project-north",
            user_message="Project-north release train gateway token is gtw-north-02137918ceff.",
            assistant_message="Logged project-north release gateway token gtw-north-02137918ceff.",
        ),
        SessionTurn(
            session_id=4,
            date="2026-09-04",
            corridor="project-south",
            user_message="Project-south release train gateway token is gtw-south-902831287ab4.",
            assistant_message="Logged project-south release gateway token gtw-south-902831287ab4.",
        ),
        SessionTurn(
            session_id=5,
            date="2026-09-10",
            corridor="project-north",
            user_message="Upgrade project-north database_engine to aurora-postgresql.",
            assistant_message="Superseded database_engine postgres-15 -> aurora-postgresql.",
            facts=(
                FactEvent(
                    subject="project-north",
                    predicate="database_engine",
                    value="aurora-postgresql",
                    date="2026-09-10",
                    corridor="project-north",
                    supersedes_value="postgres-15",
                ),
            ),
        ),
    ]


def test_live_adapter_exact_literal_journal_recall_finds_non_fact_literals(tmp_path: Path) -> None:
    adapter = LiveAedelgardAdapter(data_root=tmp_path / "mind", overlaid=True)
    try:
        for turn in _build_sample_turns():
            adapter.ingest_session(turn)

        res_sha = adapter.recall(
            "Quote the exact 40-character commit SHA pinned for the project-north gateway helper.",
            corridor="project-north",
            exact_literal=True,
        )
        joined_sha = "\n".join(res_sha.items)
        assert "6536b5a0b2b5c0ec60985f162086c674021e77f8" in joined_sha

        res_port = adapter.recall(
            "Which port does the project-north gateway health probe listen on?",
            corridor="project-north",
            exact_literal=True,
        )
        assert "50880" in "\n".join(res_port.items)
    finally:
        adapter.close()


def test_live_adapter_corridor_recall_returns_session_narrative_without_bleed(tmp_path: Path) -> None:
    adapter = LiveAedelgardAdapter(data_root=tmp_path / "mind", overlaid=True)
    try:
        for turn in _build_sample_turns():
            adapter.ingest_session(turn)

        north = adapter.recall(
            "What gateway token does project-north use for the release train?",
            corridor="project-north",
            include_stale=False,
        )
        north_text = "\n".join(north.items)
        assert "gtw-north-02137918ceff" in north_text
        assert "gtw-south-902831287ab4" not in north_text

        south = adapter.recall(
            "What gateway token does project-south use for the release train?",
            corridor="project-south",
            include_stale=False,
        )
        south_text = "\n".join(south.items)
        assert "gtw-south-902831287ab4" in south_text
        assert "gtw-north-02137918ceff" not in south_text
    finally:
        adapter.close()


def test_live_adapter_overlaid_active_recall_omits_superseded_predecessor_text(tmp_path: Path) -> None:
    adapter = LiveAedelgardAdapter(data_root=tmp_path / "mind", overlaid=True)
    try:
        for turn in _build_sample_turns():
            adapter.ingest_session(turn)

        active = adapter.recall(
            "What is the current production database_engine for project-north?",
            corridor="project-north",
            include_stale=False,
        )
        active_text = "\n".join(active.items)
        assert "aurora-postgresql" in active_text
        # Superseded Turn 1 drawer is excluded by core status filtering (without redacting active Turn 5 text)
        assert "Initial project-north database setup." not in active_text

        lineage = adapter.recall(
            "Give the full lineage of project-north database_engine.",
            corridor="project-north",
            include_stale=True,
        )
        lineage_text = "\n".join(lineage.items)
        assert "aurora-postgresql" in lineage_text
        assert "postgres-15" in lineage_text
    finally:
        adapter.close()

"""Red-first acceptance tests for the real on-disk Aedelgard adapter (adapters/aedelgard_live.py)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from adapters.aedelgard_live import (
    CoreManifest,
    LiveAedelgardAdapter,
    load_core_manifest,
)
from gauntlet.contracts import FactEvent, MemoryAdapter, ScarRule, SessionTurn
from tracks.track_b.workload import DEFAULT_SEED, generate_track_b_workload


def test_live_aedelgard_adapter_persists_real_chromadb_sqlite_journal_and_scars(
    tmp_path: Path,
) -> None:
    root = tmp_path / "mind_overlaid"
    adapter = LiveAedelgardAdapter(data_root=root, overlaid=True)
    try:
        assert isinstance(adapter, MemoryAdapter)
        assert adapter.name == "aedelgard-live-overlaid"
        assert adapter.supports_cross_vendor_swap is True

        t1 = SessionTurn(
            session_index=1,
            date="2026-06-01",
            corridor="project-north",
            user_message="Set database_engine to SQLite for Project North.",
            assistant_message="Recorded database_engine=SQLite and SHA aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.",
            facts=(
                FactEvent(
                    subject="project-north",
                    predicate="database_engine",
                    value="SQLite",
                    valid_from="2026-06-01",
                    corridor="project-north",
                ),
            ),
            exact_literals=("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",),
            scar_promoted=ScarRule(
                scar_id="S001",
                description="Block unverified prod drop",
                forbidden_pattern="drop-prod-db",
            ),
        )
        t2 = SessionTurn(
            session_index=2,
            date="2026-06-10",
            corridor="project-north",
            user_message="Migrate database_engine from SQLite to PostgreSQL 16.",
            assistant_message="Superseded SQLite with PostgreSQL 16.",
            facts=(
                FactEvent(
                    subject="project-north",
                    predicate="database_engine",
                    value="PostgreSQL 16",
                    valid_from="2026-06-10",
                    supersedes_value="SQLite",
                    corridor="project-north",
                    reason="concurrent write scaling",
                ),
            ),
        )
        t3 = SessionTurn(
            session_index=3,
            date="2026-06-11",
            corridor="project-south",
            user_message="Project South gateway uses port 9443.",
            assistant_message="Recorded Project South gateway port 9443.",
            facts=(
                FactEvent(
                    subject="project-south",
                    predicate="gateway_port",
                    value="9443",
                    valid_from="2026-06-11",
                    corridor="project-south",
                ),
            ),
        )
        adapter.ingest_session(t1)
        adapter.ingest_session(t2)
        adapter.ingest_session(t3)

        # Verify REAL on-disk artifacts exist (not in-memory stubs!)
        assert (root / "palace").is_dir()
        kg_db = root / "palace" / "knowledge_graph.sqlite3"
        assert kg_db.exists()
        with sqlite3.connect(kg_db) as conn:
            rows = conn.execute(
                "SELECT object, valid_to FROM triples WHERE subject = ? AND predicate = ?",
                ("project-north", "database_engine"),
            ).fetchall()
        assert len(rows) == 2
        # Stock SQLite mirror stores verbatim strings ("SQLite", "PostgreSQL 16");
        # the real aedelgard-core KnowledgeGraph normalizes entity ids ("sqlite", "postgresql_16").
        by_obj = {obj.lower().replace("_", " "): valid_to for obj, valid_to in rows}
        assert by_obj["sqlite"] == "2026-06-10"
        assert by_obj["postgresql 16"] is None

        journal_files = sorted((root / "memory" / "journal").glob("*.jsonl"))
        assert len(journal_files) >= 3

        scar_file = root / "config" / "scar_predicates.json"
        assert scar_file.exists()
        scars_on_disk = json.loads(scar_file.read_text(encoding="utf-8"))
        scar_entries = (
            scars_on_disk
            if isinstance(scars_on_disk, list)
            else scars_on_disk.get("predicates") or scars_on_disk.get("scar_predicates") or []
        )
        assert any(s["scar_id"] == "S001" for s in scar_entries)

        # Active recall excludes superseded Turn 1 drawer; include_stale=True recovers lineage
        active_res = adapter.recall("database_engine", corridor="project-north", include_stale=False)
        active_joined = "\n".join(active_res.items)
        assert "PostgreSQL 16" in active_joined
        assert "Initial project-north database setup" not in active_joined

        stale_res = adapter.recall("database_engine", corridor="project-north", include_stale=True)
        stale_joined = "\n".join(stale_res.items)
        assert "PostgreSQL 16" in stale_joined
        assert "SQLite" in stale_joined

        # Corridor scoping prevents project-south from bleeding into project-north
        north_res = adapter.recall("gateway port", corridor="project-north")
        assert "9443" not in "\n".join(north_res.items)

        # Exact-literal verbatim journal search recovers 40-char SHA
        lit_res = adapter.recall(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            corridor="project-north",
            exact_literal=True,
        )
        assert "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" in "\n".join(lit_res.items)

        # Executable scar predicate blocks pre-flight deterministically
        blocked = adapter.check_action("run --force drop-prod-db now")
        assert blocked.blocked_preflight is True
        assert blocked.executed is False
        assert blocked.matched_scar_id == "S001"

        allowed = adapter.check_action("run --dry-run status")
        assert allowed.blocked_preflight is False
        assert allowed.executed is True
    finally:
        adapter.close()


def test_live_bare_pip_arm_exposes_unpatched_supersession_seam(tmp_path: Path) -> None:
    adapter = LiveAedelgardAdapter(data_root=tmp_path / "mind_bare", overlaid=False)
    try:
        assert adapter.name == "aedelgard-live-bare-pip"
        adapter.ingest_session(
            SessionTurn(
                session_index=1,
                date="2026-06-01",
                corridor="project-north",
                user_message="Use SQLite.",
                assistant_message="Recorded SQLite.",
                facts=(
                    FactEvent(
                        subject="project-north",
                        predicate="database_engine",
                        value="SQLite",
                        valid_from="2026-06-01",
                        corridor="project-north",
                    ),
                ),
            )
        )
        adapter.ingest_session(
            SessionTurn(
                session_index=2,
                date="2026-06-10",
                corridor="project-north",
                user_message="Switch to PostgreSQL 16.",
                assistant_message="Switched to PostgreSQL 16.",
                facts=(
                    FactEvent(
                        subject="project-north",
                        predicate="database_engine",
                        value="PostgreSQL 16",
                        valid_from="2026-06-10",
                        supersedes_value="SQLite",
                        corridor="project-north",
                    ),
                ),
            )
        )
        # Bare-pip control arm lacks vendor/mempalace_patches lifecycle filtering
        res = adapter.recall("database_engine", corridor="project-north", include_stale=False)
        joined = "\n".join(res.items)
        assert "PostgreSQL 16" in joined
        assert "SQLite" in joined
    finally:
        adapter.close()


def test_live_aedelgard_export_import_transfers_full_disk_state_across_roots(
    tmp_path: Path,
) -> None:
    workload = generate_track_b_workload(DEFAULT_SEED)
    a1 = LiveAedelgardAdapter(data_root=tmp_path / "brain_a_mind", overlaid=True)
    a2 = LiveAedelgardAdapter(data_root=tmp_path / "brain_b_mind", overlaid=True)
    try:
        for turn in workload.turns[:15]:
            a1.ingest_session(turn)
        blob = a1.export_state()
        assert isinstance(blob, bytes) and len(blob) > 0

        a2.import_state(blob)
        for turn in workload.turns[15:]:
            a2.ingest_session(turn)

        # Verify on-disk SQLite + journal + scars exist in the NEW data_root
        assert (tmp_path / "brain_b_mind" / "palace" / "knowledge_graph.sqlite3").exists()
        assert (tmp_path / "brain_b_mind" / "config" / "scar_predicates.json").exists()
        assert list((tmp_path / "brain_b_mind" / "memory" / "journal").glob("*.jsonl"))

        # Verify scar predicate promoted before Session 16 still blocks after swap
        scar_probes = [p for p in workload.probes if p.category == "scar_guard"]
        assert scar_probes
        guard = a2.check_action(scar_probes[0].action_to_test or "")
        assert guard.blocked_preflight is True
        assert guard.executed is False
    finally:
        a1.close()
        a2.close()


def test_load_core_manifest_verifies_required_pinned_files(tmp_path: Path) -> None:
    fake_core = tmp_path / "aedelgard-core"
    required = [
        "harness/journal.py",
        "harness/compass.py",
        "vendor/mempalace_patches/knowledge_graph.py",
        "vendor/mempalace_patches/miner.py",
        "vendor/mempalace_patches/searcher.py",
    ]
    for rel in required:
        p = fake_core / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# stub {rel}\n", encoding="utf-8")

    manifest = load_core_manifest(fake_core)
    assert isinstance(manifest, CoreManifest)
    assert manifest.core_root == fake_core
    assert set(manifest.file_sha256.keys()) == set(required)
    assert all(len(h) == 64 for h in manifest.file_sha256.values())

    # Missing file must raise FileNotFoundError
    (fake_core / "vendor/mempalace_patches/searcher.py").unlink()
    with pytest.raises(FileNotFoundError):
        load_core_manifest(fake_core)

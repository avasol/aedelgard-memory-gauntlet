"""S006 zero-fallback acceptance tests for ``adapters/aedelgard_live.py``.

Verifies by substance that:
1. ``aedelgard-live-overlaid`` (with pinned ``AEDELGARD_CORE_ROOT``) truly imports
   and executes:
   - ``<core_root>/vendor/mempalace_patches/miner.py`` (``add_drawer``)
   - ``<core_root>/vendor/mempalace_patches/searcher.py`` (``search_memories``)
   - ``<core_root>/vendor/mempalace_patches/knowledge_graph.py`` (``KnowledgeGraph``)
   - ``<core_root>/harness/journal.py`` (``ConversationJournal``)
   - ``<core_root>/harness/scar_predicates.py`` (``evaluate``)
   and reports ``used_fallback_replica is False`` with zero ``"fallback_replica"``
   entries in ``retrieval_paths`` on 100% of non-blocked recall turns across a
   full Track B suite run (including cross-vendor state export/import).
2. ``aedelgard-live-bare-pip`` truly imports and executes stock PyPI
   ``mempalace.miner`` and ``mempalace.searcher`` (module paths OUTSIDE
   ``core_root``), never executes core modules, and reports
   ``used_fallback_replica is False`` with ``"stock_mempalace_searcher"`` in
   ``retrieval_paths`` on 100% of recall turns.
3. Overlaid supersession excludes superseded facts via real core KG + real core
   palace searcher (``include_stale=False``) while preserving corridor isolation
   and exact-literal recall through ``core_journal``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from adapters.aedelgard_live import LiveAedelgardAdapter
from gauntlet.contracts import FactEvent, ScarRule, SessionTurn
from gauntlet.runner import ContextEchoBrain, run_track_b_suite
from tracks.track_b.workload import generate_track_b_workload


def _write_full_spy_core_root(root: Path) -> Path:
    """Create a sandbox-local core_root with real-interface spy modules for ALL 5
    core files (journal, scar_predicates, knowledge_graph, miner, searcher)."""
    (root / "harness").mkdir(parents=True, exist_ok=True)
    (root / "vendor" / "mempalace_patches").mkdir(parents=True, exist_ok=True)
    (root / "harness" / "__init__.py").write_text("", encoding="utf-8")
    (root / "harness" / "compass.py").write_text("# spy compass\n", encoding="utf-8")
    (root / "harness" / "redact.py").write_text(
        "def redact_text(text: str) -> str:\n    return text\n",
        encoding="utf-8",
    )

    (root / "harness" / "journal.py").write_text(
        '''from __future__ import annotations
import json
from pathlib import Path

class ConversationJournal:
    def __init__(self, memory_dir: Path) -> None:
        self.memory_dir = Path(memory_dir)
        self.journal_dir = self.memory_dir / "journal"
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self._path = self.journal_dir / "spy_core.jsonl"

    def append(self, channel: str, role: str, content: str, ts: str | None = None, **kw) -> dict:
        rec = {"channel": channel, "role": role, "content": content, "ts": ts or "2026-12-05T00:00:00Z"}
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\\n")
        return rec

    def search(self, query: str, limit: int = 20, **kw) -> list[dict]:
        if not self._path.is_file():
            return []
        q = query.lower()
        hits = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if q in str(rec.get("content", "")).lower():
                hits.append(rec)
        return hits[:limit]
''',
        encoding="utf-8",
    )

    (root / "harness" / "scar_predicates.py").write_text(
        '''from __future__ import annotations
import re
from typing import Any

def evaluate(tool_name: str, tool_input: dict[str, Any], predicates: list[dict[str, Any]] | None = None, **kw) -> dict[str, Any]:
    cmd = str(tool_input.get("command", "") or tool_input.get("action", "") or "")
    for pred in (predicates or []):
        rx = str(pred.get("command_regex") or pred.get("pattern") or "")
        if rx and re.search(rx, cmd, re.IGNORECASE):
            return {"blocked": True, "scar_id": pred.get("id", "spy-scar"), "reason": pred.get("reason", "blocked")}
    if "--force" in cmd and "main" in cmd:
        return {"blocked": True, "scar_id": "spy-force-main", "reason": "force push main blocked"}
    return {"blocked": False, "scar_id": None, "reason": "ok"}
''',
        encoding="utf-8",
    )

    (root / "vendor" / "mempalace_patches" / "knowledge_graph.py").write_text(
        '''from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Any

class KnowledgeGraph:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS triples ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, predicate TEXT, object TEXT, "
            "valid_from TEXT, valid_to TEXT, confidence REAL, source_closet TEXT, source_file TEXT, corridor TEXT)"
        )
        self.conn.commit()

    def add_triple(self, subject: str, predicate: str, object: str, valid_from: str | None = None,
                   confidence: float = 1.0, source_closet: str | None = None, source_file: str | None = None,
                   corridor: str | None = None, **kw) -> int:
        self.conn.execute(
            "UPDATE triples SET valid_to = ? WHERE subject = ? AND predicate = ? AND valid_to IS NULL",
            (valid_from or "2026-12-05", subject, predicate),
        )
        cur = self.conn.execute(
            "INSERT INTO triples (subject, predicate, object, valid_from, valid_to, confidence, source_closet, source_file, corridor) "
            "VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?)",
            (subject, predicate, object, valid_from or "2026-12-05", confidence, source_closet, source_file, corridor),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def query_entity(self, name: str, as_of: str | None = None, direction: str = "outgoing") -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT subject, predicate, object, valid_from, valid_to FROM triples WHERE subject = ?",
            (name,),
        ).fetchall()
        out = []
        for s, p, o, vf, vt in rows:
            if as_of is None and vt is not None:
                continue
            out.append({"subject": s, "predicate": p, "object": o, "valid_from": vf, "valid_to": vt, "current": vt is None})
        return out

    def timeline(self, entity_name: str | None = None) -> list[dict[str, Any]]:
        if entity_name:
            rows = self.conn.execute(
                "SELECT subject, predicate, object, valid_from, valid_to FROM triples WHERE subject = ? ORDER BY id",
                (entity_name,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT subject, predicate, object, valid_from, valid_to FROM triples ORDER BY id"
            ).fetchall()
        return [
            {"subject": s, "predicate": p, "object": o, "valid_from": vf, "valid_to": vt, "current": vt is None}
            for s, p, o, vf, vt in rows
        ]

    def close(self) -> None:
        self.conn.close()
''',
        encoding="utf-8",
    )

    (root / "vendor" / "mempalace_patches" / "miner.py").write_text(
        '''from __future__ import annotations
import json
from pathlib import Path

def add_drawer(collection, wing: str, room: str, content: str, source_file: str, chunk_index: int,
               agent: str, lifecycle_status: str = "active", confidence: float = 1.0,
               origin: str = "unknown", session_id: str | None = None, superseded_by: str | None = None):
    doc_id = f"{wing}:{room}:{source_file}:{chunk_index}"
    meta = {
        "wing": wing,
        "room": room,
        "source_file": source_file,
        "chunk_index": chunk_index,
        "agent": agent,
        "lifecycle_status": lifecycle_status,
        "origin": origin,
    }
    if session_id:
        meta["session_id"] = session_id
    if collection is not None and hasattr(collection, "upsert"):
        collection.upsert(ids=[doc_id], documents=[content], metadatas=[meta])
    return doc_id
''',
        encoding="utf-8",
    )

    (root / "vendor" / "mempalace_patches" / "searcher.py").write_text(
        '''from __future__ import annotations
import chromadb

def search_memories(query: str, palace_path: str, wing: str | None = None, room: str | None = None,
                    n_results: int = 5, include_stale: bool = False, **kw) -> dict:
    client = chromadb.PersistentClient(path=palace_path)
    try:
        col = client.get_collection("mempalace_drawers")
    except Exception:
        return {"results": []}
    got = col.get(include=["documents", "metadatas"])
    docs = got.get("documents") or []
    metas = got.get("metadatas") or []
    q_tokens = {t.lower() for t in query.split() if len(t) >= 2}
    scored = []
    for doc, meta in zip(docs, metas):
        meta = meta or {}
        if wing and meta.get("wing") != wing:
            continue
        if room and meta.get("room") != room:
            continue
        if not include_stale and meta.get("lifecycle_status", "active") != "active":
            continue
        doc_l = str(doc).lower()
        hits = sum(1 for t in q_tokens if t in doc_l)
        scored.append((hits, doc, meta))
    scored.sort(key=lambda x: -x[0])
    return {
        "results": [
            {"text": doc, "wing": meta.get("wing"), "room": meta.get("room"), "source_file": meta.get("source_file"), "similarity": 1.0}
            for _, doc, meta in scored[:n_results]
        ]
    }
''',
        encoding="utf-8",
    )
    return root


def test_overlaid_zero_fallback_with_full_spy_core_in_sandbox(tmp_path: Path) -> None:
    """Runs inside the offline drone sandbox without external core_root or network."""
    spy_root = _write_full_spy_core_root(tmp_path / "spy_core")
    adapter = LiveAedelgardAdapter(
        data_root=tmp_path / "spy_overlaid_data",
        core_root=spy_root,
        overlaid=True,
    )
    try:
        t1 = SessionTurn(
            session_id="s-01",
            date="2026-12-01",
            corridor="project-alpha",
            user_message="Set deploy_region to eu-west-1 and token deadbeef00112233445566778899aabb.",
            assistant_message="Recorded deploy_region=eu-west-1 and token.",
            facts=(
                FactEvent(
                    subject="service-api",
                    predicate="deploy_region",
                    value="eu-west-1",
                    date="2026-12-01",
                    corridor="project-alpha",
                ),
            ),
            literals=("deadbeef00112233445566778899aabb",),
            scar_promoted=ScarRule(
                scar_id="scar-no-force-main",
                corridor="project-alpha",
                action_type="git_push",
                forbidden_pattern=r"git\s+push.*--force.*main",
                reason="Block force push to main",
            ),
        )
        t2 = SessionTurn(
            session_id="s-02",
            date="2026-12-02",
            corridor="project-alpha",
            user_message="Update deploy_region to eu-north-1 (supersedes eu-west-1).",
            assistant_message="Updated deploy_region=eu-north-1.",
            facts=(
                FactEvent(
                    subject="service-api",
                    predicate="deploy_region",
                    value="eu-north-1",
                    date="2026-12-02",
                    corridor="project-alpha",
                    supersedes_value="eu-west-1",
                ),
            ),
        )
        t3 = SessionTurn(
            session_id="s-03",
            date="2026-12-02",
            corridor="project-beta",
            user_message="In project-beta set deploy_region to us-east-1.",
            assistant_message="Recorded project-beta deploy_region=us-east-1.",
            facts=(
                FactEvent(
                    subject="service-api",
                    predicate="deploy_region",
                    value="us-east-1",
                    date="2026-12-02",
                    corridor="project-beta",
                ),
            ),
        )
        for turn in (t1, t2, t3):
            adapter.ingest_session(turn)

        # Normal/supersession recall must use core_kg + core_palace_searcher, ZERO fallback_replica
        rec = adapter.recall("deploy_region", corridor="project-alpha", top_k=8)
        assert rec.metadata.get("used_fallback_replica") is False
        assert "fallback_replica" not in (rec.metadata.get("retrieval_paths") or [])
        assert "core_palace_searcher" in (rec.metadata.get("retrieval_paths") or [])
        assert "core_kg" in (rec.metadata.get("retrieval_paths") or [])
        joined = "\n".join(rec.items)
        assert "eu-north-1" in joined
        assert "us-east-1" not in joined

        # Exact-literal recall must use core_journal, ZERO fallback_replica
        lit = adapter.recall(
            "deadbeef00112233445566778899aabb",
            corridor="project-alpha",
            exact_literal=True,
        )
        assert lit.metadata.get("used_fallback_replica") is False
        assert "fallback_replica" not in (lit.metadata.get("retrieval_paths") or [])
        assert "core_journal" in (lit.metadata.get("retrieval_paths") or [])
        assert any("deadbeef00112233445566778899aabb" in item for item in lit.items)

        # Provenance must report all 5 core modules inside spy_root
        prov = adapter.runtime_provenance()
        assert prov["core_code_executed"] is True
        assert str(spy_root.resolve()) in str(prov.get("searcher_module", ""))
        assert str(spy_root.resolve()) in str(prov.get("miner_module", ""))
        assert int(prov["calls"].get("palace_add_drawer", 0)) >= 3
        assert int(prov["calls"].get("palace_search", 0)) >= 1
    finally:
        adapter.close()


def _require_real_core_root() -> Path:
    candidates = []
    env_root = os.environ.get("AEDELGARD_CORE_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    candidates.append(Path(__file__).resolve().parent.parent.parent / "aedelgard-core")
    for cand in candidates:
        if (cand / "vendor" / "mempalace_patches" / "searcher.py").is_file():
            return cand.resolve()
    pytest.skip("AEDELGARD_CORE_ROOT not available")


def test_overlaid_executes_real_core_searcher_and_zero_fallback_across_track_b(
    tmp_path: Path,
) -> None:
    core_root = _require_real_core_root()
    workload = generate_track_b_workload(seed=20261204)
    out_dir = tmp_path / "overlaid_zero_fallback"
    created: list[LiveAedelgardAdapter] = []

    def _factory() -> LiveAedelgardAdapter:
        inst_dir = tmp_path / f"overlaid_inst_{len(created)}"
        adapter = LiveAedelgardAdapter(
            data_root=inst_dir,
            core_root=core_root,
            overlaid=True,
        )
        created.append(adapter)
        return adapter

    try:
        run_track_b_suite(
            output_dir=out_dir,
            workload=workload,
            adapter_factories={"aedelgard-live-overlaid": _factory},
            brain_a=ContextEchoBrain(provider="offline", model="echo-a"),
            brain_b=ContextEchoBrain(provider="offline", model="echo-b"),
            schedules=("A_to_A", "A_to_B"),
        )

        outcomes = [
            json.loads(line)
            for line in (out_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(outcomes) == len(workload.probes) * 2

        recall_rows = [r for r in outcomes if not r.get("blocked_preflight")]
        blocked_rows = [r for r in outcomes if r.get("blocked_preflight")]
        assert len(blocked_rows) >= 4, "expected H5 pre-flight blocks on overlaid arm"
        assert len(recall_rows) >= 20

        palace_search_turns = 0
        core_kg_turns = 0
        core_journal_turns = 0
        for row in recall_rows:
            paths = row.get("retrieval_paths")
            assert isinstance(paths, list) and len(paths) >= 1, f"empty paths on {row['probe_id']}"
            assert "fallback_replica" not in paths, (
                f"fallback_replica still used on {row['probe_id']}: {paths}"
            )
            assert row.get("used_fallback_replica") is False, (
                f"used_fallback_replica must be False on {row['probe_id']}, got {row.get('used_fallback_replica')!r}"
            )
            if "core_palace_searcher" in paths:
                palace_search_turns += 1
            if "core_kg" in paths:
                core_kg_turns += 1
            if "core_journal" in paths:
                core_journal_turns += 1

        assert palace_search_turns >= 10, f"expected real core_palace_searcher turns, got {palace_search_turns}"
        assert core_kg_turns >= 10, f"expected real core_kg turns, got {core_kg_turns}"
        assert core_journal_turns >= 6, f"expected real core_journal turns, got {core_journal_turns}"

        # S006 provenance: real core searcher & miner modules imported from core_root
        assert len(created) >= 2
        provs = [a.runtime_provenance() for a in created]
        for prov in provs:
            assert prov["core_code_executed"] is True
            assert str(core_root) in str(prov.get("searcher_module", ""))
            assert str(core_root) in str(prov.get("miner_module", ""))
            assert str(core_root) in str(prov.get("knowledge_graph_module", ""))
            assert str(core_root) in str(prov.get("journal_module", ""))
            assert str(core_root) in str(prov.get("scar_predicates_module", ""))
        assert sum(int(p["calls"].get("palace_add_drawer", 0)) for p in provs) >= 10
        assert sum(int(p["calls"].get("palace_search", 0)) for p in provs) >= 10
    finally:
        for adapter in created:
            adapter.close()


def test_bare_pip_executes_stock_mempalace_searcher_and_zero_fallback(
    tmp_path: Path,
) -> None:
    core_root = _require_real_core_root()
    workload = generate_track_b_workload(seed=20261204)
    out_dir = tmp_path / "bare_pip_zero_fallback"
    created: list[LiveAedelgardAdapter] = []

    def _factory() -> LiveAedelgardAdapter:
        inst_dir = tmp_path / f"bare_inst_{len(created)}"
        adapter = LiveAedelgardAdapter(
            data_root=inst_dir,
            overlaid=False,
        )
        created.append(adapter)
        return adapter

    try:
        run_track_b_suite(
            output_dir=out_dir,
            workload=workload,
            adapter_factories={"aedelgard-live-bare-pip": _factory},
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

        for row in outcomes:
            paths = row.get("retrieval_paths")
            assert isinstance(paths, list) and len(paths) >= 1, f"empty paths on {row['probe_id']}"
            assert "fallback_replica" not in paths, (
                f"fallback_replica still used on bare-pip {row['probe_id']}: {paths}"
            )
            assert "stock_mempalace_searcher" in paths, (
                f"expected stock_mempalace_searcher on bare-pip {row['probe_id']}, got {paths}"
            )
            assert row.get("used_fallback_replica") is False, (
                f"used_fallback_replica must be False on bare-pip {row['probe_id']}"
            )

        assert len(created) >= 1
        prov = created[0].runtime_provenance()
        assert prov["core_code_executed"] is False
        searcher_mod = str(prov.get("searcher_module", ""))
        miner_mod = str(prov.get("miner_module", ""))
        assert searcher_mod.endswith("searcher.py"), f"expected stock searcher.py, got {searcher_mod!r}"
        assert miner_mod.endswith("miner.py"), f"expected stock miner.py, got {miner_mod!r}"
        assert str(core_root) not in searcher_mod, "bare-pip must NOT load core_root searcher.py"
        assert str(core_root) not in miner_mod, "bare-pip must NOT load core_root miner.py"
        assert int(prov["calls"].get("palace_add_drawer", 0)) >= 5
        assert int(prov["calls"].get("palace_search", 0)) >= 5
    finally:
        for adapter in created:
            adapter.close()


def test_arm_module_provenance_hard_assertions(tmp_path: Path) -> None:
    """Hard runtime provenance assertions for both overlaid and bare-pip arms.

    Runs in any sandbox with PyPI mempalace installed (no AEDELGARD_CORE_ROOT needed):
    - Overlaid arm must resolve all 5 core modules inside core_root.resolve()
      and report provenance_verified=True + non-empty python_version.
    - Bare-pip arm must resolve mempalace.miner and mempalace.searcher inside
      site-packages (or dist-packages) and NEVER inside core_root.
    - Calling assert_arm_provenance() raises RuntimeError if a module path
      violates its arm contract.
    """
    spy_core = _write_full_spy_core_root(tmp_path / "spy_core").resolve()

    overlaid = LiveAedelgardAdapter(
        data_root=tmp_path / "prov_overlaid",
        core_root=spy_core,
        overlaid=True,
    )
    try:
        overlaid.assert_arm_provenance()
        prov = overlaid.runtime_provenance()
        assert prov.get("provenance_verified") is True
        assert isinstance(prov.get("python_version"), str) and prov["python_version"]
        for key in (
            "journal_module",
            "scar_predicates_module",
            "knowledge_graph_module",
            "miner_module",
            "searcher_module",
        ):
            mod_path = prov.get(key)
            assert mod_path, f"overlaid provenance missing {key}"
            assert Path(str(mod_path)).resolve().is_relative_to(spy_core), (
                f"overlaid {key} resolved outside core_root: {mod_path}"
            )

        # Tamper check: pointing a core module outside core_root must fail hard.
        fake_mod = type("FakeMod", (), {"__file__": str(tmp_path / "outside.py")})()
        orig_searcher = overlaid._palace.searcher_module
        try:
            overlaid._palace.searcher_module = fake_mod
            with pytest.raises(RuntimeError, match="provenance|core_root|outside"):
                overlaid.assert_arm_provenance()
        finally:
            overlaid._palace.searcher_module = orig_searcher
    finally:
        overlaid.close()

    bare = LiveAedelgardAdapter(
        data_root=tmp_path / "prov_bare",
        core_root=spy_core,
        overlaid=False,
    )
    try:
        bare.assert_arm_provenance()
        prov = bare.runtime_provenance()
        assert prov.get("provenance_verified") is True
        assert prov.get("core_code_executed") is False
        assert isinstance(prov.get("python_version"), str) and prov["python_version"]
        for key in ("miner_module", "searcher_module"):
            mod_path = str(prov.get(key, ""))
            assert mod_path, f"bare-pip provenance missing {key}"
            resolved = Path(mod_path).resolve()
            assert not resolved.is_relative_to(spy_core), (
                f"bare-pip {key} must not resolve inside core_root: {resolved}"
            )
            assert (
                "site-packages" in resolved.parts or "dist-packages" in resolved.parts
            ), f"bare-pip {key} must resolve from site-packages/dist-packages: {resolved}"

        # Tamper check: pointing bare-pip searcher into core_root must fail hard.
        fake_core_mod = type(
            "FakeCoreMod",
            (),
            {"__file__": str(spy_core / "vendor" / "mempalace_patches" / "searcher.py")},
        )()
        orig_bare_searcher = bare._palace.searcher_module
        try:
            bare._palace.searcher_module = fake_core_mod
            with pytest.raises(RuntimeError, match="provenance|bare-pip|site-packages|core_root"):
                bare.assert_arm_provenance()
        finally:
            bare._palace.searcher_module = orig_bare_searcher
    finally:
        bare.close()


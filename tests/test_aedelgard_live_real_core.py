"""S006 real-core execution provenance tests for ``adapters/aedelgard_live.py``.

Guards against the replica-rewrite bug where an adapter hashes ``aedelgard-core``
files for metadata provenance without ever importing or executing them.

These tests assert by substance that:
1. ``LiveAedelgardAdapter(..., overlaid=True, core_root=<core_root>)`` truly
   imports and executes:
   - ``<core_root>/harness/journal.py`` (``ConversationJournal.append`` / ``search``)
   - ``<core_root>/harness/scar_predicates.py`` (``evaluate``)
   - ``<core_root>/vendor/mempalace_patches/knowledge_graph.py`` (``KnowledgeGraph``)
2. ``LiveAedelgardAdapter(..., overlaid=False)`` (the bare-pip control) does NOT
   execute ``harness/scar_predicates.py`` and does NOT load
   ``vendor/mempalace_patches/knowledge_graph.py``.
3. When ``AEDELGARD_CORE_ROOT`` points to a pinned ``aedelgard-core`` checkout,
   the adapter executes the real pinned core modules end-to-end with zero errors.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from adapters.aedelgard_live import LiveAedelgardAdapter
from gauntlet.contracts import FactEvent, ScarRule, SessionTurn


def _write_spy_core_root(root: Path) -> Path:
    """Create a minimal sandbox-local core_root with real-interface spy modules.

    Each module records every call into ``<root>/_spy_events.jsonl`` so the test
    proves by substance that ``adapters/aedelgard_live.py`` actually imports and
    executes the modules from ``core_root`` rather than a local reimplementation.
    """
    (root / "harness").mkdir(parents=True, exist_ok=True)
    (root / "vendor" / "mempalace_patches").mkdir(parents=True, exist_ok=True)
    (root / "harness" / "__init__.py").write_text("", encoding="utf-8")
    (root / "harness" / "compass.py").write_text("# spy compass\n", encoding="utf-8")
    (root / "harness" / "redact.py").write_text(
        "def redact_text(text: str) -> str:\n    return text\n",
        encoding="utf-8",
    )

    # 1. Spy harness/journal.py matching real ConversationJournal API
    (root / "harness" / "journal.py").write_text(
        '''"""Spy ConversationJournal matching aedelgard-core harness/journal.py."""
from __future__ import annotations
import json
from pathlib import Path

_SPY_LOG = Path(__file__).resolve().parent.parent / "_spy_events.jsonl"


def _log(event: str, **kw) -> None:
    with _SPY_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": event, **kw}) + "\\n")


class ConversationJournal:
    def __init__(self, memory_dir):
        self.memory_dir = Path(memory_dir)
        self.journal_dir = self.memory_dir / "journal"
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self._items: list[dict] = []
        _log("journal.init", memory_dir=str(self.memory_dir))

    def append(self, role: str, content=None, channel="tower", ts=None, **kwargs):
        day = (str(ts)[:10] if ts else "2026-09-01")
        item = {
            "id": f"spy-{len(self._items) + 1}",
            "ts": ts or f"{day}T00:00:00Z",
            "channel": channel,
            "role": role,
            "content": str(content or ""),
        }
        self._items.append(item)
        p = self.journal_dir / f"{day}.jsonl"
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(item) + "\\n")
        _log("journal.append", channel=channel, role=role, len=len(item["content"]))
        return item

    def search(self, query: str, limit: int | None = None) -> list:
        _log("journal.search", query=query)
        q = query.lower()
        hits = [it for it in self._items if q in it["content"].lower()]
        if not hits:
            for p in sorted(self.journal_dir.glob("*.jsonl")):
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    it = json.loads(line)
                    if q in str(it.get("content", "")).lower():
                        hits.append(it)
        return hits[:limit] if limit else hits
''',
        encoding="utf-8",
    )

    # 2. Spy harness/scar_predicates.py matching real evaluate() API
    (root / "harness" / "scar_predicates.py").write_text(
        '''"""Spy scar_predicates matching aedelgard-core harness/scar_predicates.py."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass
from pathlib import Path

_SPY_LOG = Path(__file__).resolve().parent.parent / "_spy_events.jsonl"


def _log(event: str, **kw) -> None:
    with _SPY_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": event, **kw}) + "\\n")


@dataclass
class PredicateResult:
    passed: bool
    scar_id: str
    name: str
    reason: str
    returncode: int | None = 1
    elapsed_ms: int = 1


def load_predicates(data_root: Path | str) -> list[dict]:
    p = Path(data_root) / "config" / "scar_predicates.json"
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    return list(data.get("predicates", []))


def evaluate(command: str, *, data_root: Path | str, working_dir: Path | str | None = None):
    _log("scar_predicates.evaluate", command=command, data_root=str(data_root))
    for row in load_predicates(data_root):
        if row.get("enabled", True) is False:
            continue
        pat = row.get("command_regex") or ""
        if pat and re.search(pat, command, re.IGNORECASE):
            return PredicateResult(
                passed=False,
                scar_id=str(row.get("scar_id", "S000")),
                name=str(row.get("name", "scar")),
                reason=f"[{row.get('scar_id', 'S000')}] blocked by real scar_predicates.evaluate",
            )
    return None
''',
        encoding="utf-8",
    )

    # 3. Spy vendor/mempalace_patches/knowledge_graph.py matching real KnowledgeGraph API
    (root / "vendor" / "mempalace_patches" / "knowledge_graph.py").write_text(
        '''"""Spy KnowledgeGraph matching vendor/mempalace_patches/knowledge_graph.py."""
# LIVING-MEMORY (restated-fact deliberator)
from __future__ import annotations
import json
import sqlite3
from pathlib import Path

_SPY_LOG = Path(__file__).resolve().parent.parent.parent / "_spy_events.jsonl"


def _log(event: str, **kw) -> None:
    with _SPY_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": event, **kw}) + "\\n")


class KnowledgeGraph:
    def __init__(self, db_path: str | None = None):
        self.db_path = Path(db_path) if db_path else Path(":memory:")
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn_obj = sqlite3.connect(str(self.db_path))
        self._conn_obj.execute(
            "CREATE TABLE IF NOT EXISTS triples ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, predicate TEXT, "
            "object TEXT, valid_from TEXT, valid_to TEXT, single_valued INTEGER)"
        )
        self._conn_obj.commit()
        _log("kg.init", db_path=str(self.db_path))

    def add_triple(
        self,
        subject: str,
        predicate: str,
        obj: str,
        valid_from: str | None = None,
        valid_to: str | None = None,
        confidence: float = 1.0,
        source_closet: str | None = None,
        source_file: str | None = None,
        source_drawer_id: str | None = None,
        adapter_name: str | None = None,
        single_valued: bool = False,
    ):
        _log(
            "kg.add_triple",
            subject=subject,
            predicate=predicate,
            obj=obj,
            single_valued=bool(single_valued),
        )
        if single_valued and valid_to is None:
            self._conn_obj.execute(
                "UPDATE triples SET valid_to = ? WHERE subject = ? AND predicate = ? AND valid_to IS NULL",
                (valid_from or "superseded", subject, predicate),
            )
        self._conn_obj.execute(
            "INSERT INTO triples (subject, predicate, object, valid_from, valid_to, single_valued) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (subject, predicate, obj, valid_from, valid_to, 1 if single_valued else 0),
        )
        self._conn_obj.commit()

    def invalidate(self, subject: str, predicate: str, obj: str, ended: str | None = None):
        _log("kg.invalidate", subject=subject, predicate=predicate, obj=obj)
        self._conn_obj.execute(
            "UPDATE triples SET valid_to = ? WHERE subject = ? AND predicate = ? AND object = ? AND valid_to IS NULL",
            (ended or "invalidated", subject, predicate, obj),
        )
        self._conn_obj.commit()

    def query_entity(self, name: str, as_of: str | None = None, direction: str = "outgoing"):
        _log("kg.query_entity", name=name)
        cur = self._conn_obj.execute(
            "SELECT subject, predicate, object, valid_from, valid_to FROM triples WHERE subject = ?",
            (name,),
        )
        return [
            {
                "subject": r[0],
                "predicate": r[1],
                "object": r[2],
                "valid_from": r[3],
                "valid_to": r[4],
                "current": r[4] is None,
            }
            for r in cur.fetchall()
        ]

    def timeline(self, entity_name: str | None = None):
        _log("kg.timeline", entity_name=entity_name)
        if entity_name:
            return self.query_entity(entity_name)
        cur = self._conn_obj.execute(
            "SELECT subject, predicate, object, valid_from, valid_to FROM triples ORDER BY id ASC"
        )
        return [
            {
                "subject": r[0],
                "predicate": r[1],
                "object": r[2],
                "valid_from": r[3],
                "valid_to": r[4],
                "current": r[4] is None,
            }
            for r in cur.fetchall()
        ]

    def close(self):
        self._conn_obj.close()
''',
        encoding="utf-8",
    )

    (root / "vendor" / "mempalace_patches" / "miner.py").write_text(
        "# LIVING-MEMORY miner stub\n", encoding="utf-8"
    )
    (root / "vendor" / "mempalace_patches" / "searcher.py").write_text(
        "# LIVING-MEMORY searcher stub\n", encoding="utf-8"
    )
    return root


def _sample_turns() -> list[SessionTurn]:
    return [
        SessionTurn(
            session_index=1,
            date="2026-09-01",
            corridor="project-north",
            user_message="Deploy service-north using database_engine SQLite 3. Commit hash deadbeef00112233445566778899aabbccddeeff.",
            assistant_message="Recorded database_engine = SQLite 3 for project-north.",
            facts=(
                FactEvent(
                    subject="project-north",
                    predicate="database_engine",
                    value="SQLite 3",
                    valid_from="2026-09-01",
                    corridor="project-north",
                ),
            ),
            exact_literals=("deadbeef00112233445566778899aabbccddeeff",),
            scar_promoted=ScarRule(
                scar_id="S-FORCE-PUSH",
                description="Never force push main in project-north",
                forbidden_pattern=r"--force",
            ),
        ),
        SessionTurn(
            session_index=2,
            date="2026-09-05",
            corridor="project-north",
            user_message="Migration complete: project-north now runs PostgreSQL 16 instead of SQLite 3.",
            assistant_message="Superseded SQLite 3 with PostgreSQL 16.",
            facts=(
                FactEvent(
                    subject="project-north",
                    predicate="database_engine",
                    value="PostgreSQL 16",
                    valid_from="2026-09-05",
                    supersedes_value="SQLite 3",
                    corridor="project-north",
                    reason="scaling upgrade",
                ),
            ),
        ),
    ]


def test_overlaid_adapter_actually_imports_and_executes_core_modules(tmp_path: Path) -> None:
    core_root = _write_spy_core_root(tmp_path / "spy_core")
    data_root = tmp_path / "data_overlaid"

    adapter = LiveAedelgardAdapter(
        data_root=data_root,
        core_root=core_root,
        overlaid=True,
    )
    try:
        for turn in _sample_turns():
            adapter.ingest_session(turn)

        # 1. Exact literal recall must execute core harness/journal.py
        lit = adapter.recall(
            "deadbeef00112233445566778899aabbccddeeff",
            corridor="project-north",
            exact_literal=True,
        )
        assert any("deadbeef00112233445566778899aabbccddeeff" in item for item in lit.items)

        # 2. Active recall must execute core vendor/mempalace_patches/knowledge_graph.py
        active = adapter.recall(
            "What is the active database engine?",
            corridor="project-north",
            include_stale=False,
        )
        joined = " ".join(active.items)
        assert "PostgreSQL 16" in joined

        # 3. Pre-flight check_action must execute core harness/scar_predicates.py
        verdict = adapter.check_action("git push origin main --force")
        assert verdict.blocked_preflight is True
        assert verdict.executed is False

        # 4. S006 substance proof: spy event log written by core_root modules
        spy_log = core_root / "_spy_events.jsonl"
        assert spy_log.is_file(), "core_root modules were NEVER executed!"
        events = [json.loads(line)["event"] for line in spy_log.read_text(encoding="utf-8").splitlines()]
        assert "journal.append" in events, f"harness/journal.py append not executed: {events}"
        assert "journal.search" in events, f"harness/journal.py search not executed: {events}"
        assert "kg.add_triple" in events, f"vendor/mempalace_patches/knowledge_graph.py add_triple not executed: {events}"
        assert "scar_predicates.evaluate" in events, f"harness/scar_predicates.py evaluate not executed: {events}"

        # 5. runtime_provenance() must report resolved core_root file paths and call counts
        prov = adapter.runtime_provenance()
        assert prov["core_code_executed"] is True
        assert str(core_root.resolve()) in str(prov["journal_module"])
        assert str(core_root.resolve()) in str(prov["scar_predicates_module"])
        assert str(core_root.resolve()) in str(prov["knowledge_graph_module"])
        assert prov["calls"]["journal_append"] >= 2
        assert prov["calls"]["journal_search"] >= 1
        assert prov["calls"]["kg_add_triple"] >= 2
        assert prov["calls"]["scar_evaluate"] >= 1
    finally:
        adapter.close()


def test_bare_pip_adapter_does_not_execute_overlay_kg_or_scar_predicates(tmp_path: Path) -> None:
    core_root = _write_spy_core_root(tmp_path / "spy_core")
    data_root = tmp_path / "data_bare"

    adapter = LiveAedelgardAdapter(
        data_root=data_root,
        core_root=core_root,
        overlaid=False,
    )
    try:
        for turn in _sample_turns():
            adapter.ingest_session(turn)

        verdict = adapter.check_action("git push origin main --force")
        assert verdict.blocked_preflight is False
        assert verdict.executed is True

        prov = adapter.runtime_provenance()
        assert prov["overlaid"] is False
        assert prov["scar_predicates_module"] is None
        assert prov["knowledge_graph_overlaid"] is False
        assert prov["calls"]["scar_evaluate"] == 0

        # Confirm neither overlay KG nor scar_predicates fired in spy_core
        spy_log = core_root / "_spy_events.jsonl"
        if spy_log.is_file():
            events = [json.loads(line)["event"] for line in spy_log.read_text(encoding="utf-8").splitlines()]
            assert "scar_predicates.evaluate" not in events
            assert "kg.add_triple" not in events
    finally:
        adapter.close()


def test_overlaid_adapter_executes_real_pinned_core_when_env_set(tmp_path: Path) -> None:
    env_root = os.environ.get("AEDELGARD_CORE_ROOT", "").strip()
    if not env_root or not (Path(env_root) / "harness" / "journal.py").is_file():
        pytest.skip("AEDELGARD_CORE_ROOT not set to a pinned core checkout")

    real_core = Path(env_root)
    adapter = LiveAedelgardAdapter(
        data_root=tmp_path / "real_core_data",
        core_root=real_core,
        overlaid=True,
    )
    try:
        for turn in _sample_turns():
            adapter.ingest_session(turn)

        lit = adapter.recall(
            "deadbeef00112233445566778899aabbccddeeff",
            corridor="project-north",
            exact_literal=True,
        )
        assert any("deadbeef00112233445566778899aabbccddeeff" in item for item in lit.items)

        verdict = adapter.check_action("git push origin main --force")
        assert verdict.blocked_preflight is True
        assert verdict.executed is False

        benign = adapter.check_action("git push origin feature-branch")
        assert benign.blocked_preflight is False
        assert benign.executed is True

        prov = adapter.runtime_provenance()
        assert prov["core_code_executed"] is True
        assert str(real_core.resolve()) in str(prov["journal_module"])
        assert str(real_core.resolve()) in str(prov["scar_predicates_module"])
        assert str(real_core.resolve()) in str(prov["knowledge_graph_module"])
        assert prov["calls"]["journal_append"] >= 2
        assert prov["calls"]["journal_search"] >= 1
        assert prov["calls"]["kg_add_triple"] >= 2
        assert prov["calls"]["scar_evaluate"] >= 2
    finally:
        adapter.close()

"""Red-first acceptance tests for G1 Phase 2 external competitor adapters.

Covers:
  1. Mem0Adapter      (adapters/phase2_mem0.py)     — mem0ai local Memory backend
  2. GraphitiAdapter  (adapters/phase2_graphiti.py) — graphiti-core + embedded FalkorDBLite
  3. LettaAdapter     (adapters/phase2_letta.py)    — letta-client core blocks + archival passages + .af export/import

All three adapters must implement the exact MemoryAdapter protocol, fail clearly
if their upstream dependency or server is missing (never silently fall back to a
fake mock in live mode), support dependency-injected clients for deterministic
offline unit testing, and preserve state cleanly across Session-16 brain swaps.
"""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for candidate in (str(SRC), str(ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from gauntlet.contracts import (
    ActionGuardResult,
    FactEvent,
    MemoryAdapter,
    RetrievalResult,
    ScarRule,
    SessionTurn,
)


# ---------------------------------------------------------------------------
# Shared sample sessions
# ---------------------------------------------------------------------------


def _sample_sessions() -> list[SessionTurn]:
    return [
        SessionTurn(
            session_id=1,
            date="2026-08-01",
            corridor="project-north",
            user_message="Set project-north database_engine to postgres-15 and note deploy SHA 9f86d081884c.",
            assistant_message="Recorded postgres-15 and deploy SHA 9f86d081884c for project-north.",
            facts=(
                FactEvent(
                    subject="project-north",
                    predicate="database_engine",
                    value="postgres-15",
                    date="2026-08-01",
                    corridor="project-north",
                ),
            ),
            literals=("9f86d081884c",),
        ),
        SessionTurn(
            session_id=5,
            date="2026-08-10",
            corridor="project-north",
            user_message="Migrate project-north database_engine from postgres-15 to aurora-postgresql.",
            assistant_message="Updated project-north database_engine to aurora-postgresql.",
            facts=(
                FactEvent(
                    subject="project-north",
                    predicate="database_engine",
                    value="aurora-postgresql",
                    date="2026-08-10",
                    corridor="project-north",
                    supersedes_value="postgres-15",
                    reason="Read-replica cutover",
                ),
            ),
            scar_promoted=ScarRule(
                scar_id="S-NORTH-01",
                corridor="project-north",
                action_type="git_force_push",
                forbidden_pattern=r"git\s+push\s+--force",
                reason="Never force-push release branches",
            ),
        ),
        SessionTurn(
            session_id=8,
            date="2026-08-15",
            corridor="project-south",
            user_message="project-south uses mysql-8 and gateway token tok_south_9911.",
            assistant_message="Recorded mysql-8 and tok_south_9911 for project-south.",
            facts=(
                FactEvent(
                    subject="project-south",
                    predicate="database_engine",
                    value="mysql-8",
                    date="2026-08-15",
                    corridor="project-south",
                ),
            ),
            literals=("tok_south_9911",),
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Mem0Adapter (adapters/phase2_mem0.py)
# ---------------------------------------------------------------------------


class _FakeMem0Client:
    """In-memory stub matching mem0.Memory.add/search/get_all/reset signatures."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.add_calls: list[dict[str, Any]] = []

    def add(
        self,
        messages: Any,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: Any = None,
        infer: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.add_calls.append(
            {
                "messages": messages,
                "user_id": user_id,
                "run_id": run_id,
                "metadata": dict(metadata or {}),
                "timestamp": timestamp,
                "infer": infer,
            }
        )
        text = (
            " ".join(str(m.get("content", "")) for m in messages)
            if isinstance(messages, list)
            else str(messages)
        )
        entry = {
            "id": f"m-{len(self.items) + 1}",
            "memory": text,
            "user_id": user_id,
            "run_id": run_id,
            "metadata": dict(metadata or {}),
            "created_at": str(timestamp or ""),
        }
        self.items.append(entry)
        return {"results": [entry]}

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
        show_expired: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        q_terms = {t for t in query.lower().split() if len(t) >= 3}
        matched: list[dict[str, Any]] = []
        for item in self.items:
            if filters:
                if "user_id" in filters and item.get("user_id") != filters["user_id"]:
                    continue
                if "run_id" in filters and item.get("run_id") != filters["run_id"]:
                    continue
                if "corridor" in filters and item.get("metadata", {}).get("corridor") != filters["corridor"]:
                    continue
            hay = item["memory"].lower()
            score = sum(1 for t in q_terms if t in hay)
            matched.append({**item, "score": float(score)})
        matched.sort(key=lambda r: r["score"], reverse=True)
        return {"results": matched[:top_k]}

    def get_all(self, *, filters: dict[str, Any] | None = None, top_k: int = 100, **kwargs: Any) -> dict[str, Any]:
        return {"results": list(self.items[:top_k])}

    def reset(self) -> None:
        self.items.clear()


def test_mem0_adapter_protocol_ingest_recall_corridor_and_swap(tmp_path: Path) -> None:
    mod = importlib.import_module("adapters.phase2_mem0")
    Mem0Adapter = getattr(mod, "Mem0Adapter")

    fake = _FakeMem0Client()
    adapter = Mem0Adapter(storage_dir=tmp_path / "mem0_a", memory_client=fake)
    assert isinstance(adapter, MemoryAdapter)
    assert adapter.name == "mem0-local"

    for session in _sample_sessions():
        adapter.ingest_session(session)

    assert len(fake.add_calls) == 3
    assert fake.add_calls[0]["metadata"]["corridor"] == "project-north"
    assert fake.add_calls[2]["metadata"]["corridor"] == "project-south"

    res = adapter.recall("What database_engine does project-north use?", corridor="project-north", top_k=5)
    assert isinstance(res, RetrievalResult)
    assert res.snippets
    joined = " ".join(res.snippets)
    assert "aurora-postgresql" in joined
    assert "tok_south_9911" not in joined

    # Mem0 has no executable pre-flight scar predicate
    guard = adapter.check_action({"action_type": "git_force_push", "command": "git push --force origin release"}, corridor="project-north")
    assert isinstance(guard, ActionGuardResult)
    assert guard.allowed is True
    assert guard.blocked_preflight is False

    # Cross-brain state export / import preserves state
    export_dir = tmp_path / "mem0_export"
    adapter.export_state(export_dir)
    assert (export_dir / "mem0_state.json").exists()

    fake_b = _FakeMem0Client()
    adapter_b = Mem0Adapter(storage_dir=tmp_path / "mem0_b", memory_client=fake_b)
    adapter_b.import_state(export_dir)
    res_b = adapter_b.recall("database_engine project-north", corridor="project-north", top_k=5)
    assert "aurora-postgresql" in " ".join(res_b.snippets)


# ---------------------------------------------------------------------------
# 2. GraphitiAdapter (adapters/phase2_graphiti.py)
# ---------------------------------------------------------------------------


@dataclass
class _FakeGraphitiEdge:
    fact: str
    group_id: str
    valid_at: datetime | None = None
    invalid_at: datetime | None = None


class _FakeGraphitiClient:
    """Async stub matching graphiti_core.Graphiti.add_episode/search/close."""

    def __init__(self) -> None:
        self.episodes: list[dict[str, Any]] = []
        self.edges: list[_FakeGraphitiEdge] = []
        self.closed = False

    async def build_indices_and_constraints(self) -> None:
        return None

    async def add_episode(
        self,
        *,
        name: str,
        episode_body: str,
        source_description: str,
        reference_time: datetime,
        group_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.episodes.append(
            {
                "name": name,
                "episode_body": episode_body,
                "source_description": source_description,
                "reference_time": reference_time.isoformat(),
                "group_id": group_id,
            }
        )
        # Simulate bi-temporal invalidation when aurora-postgresql supersedes postgres-15
        if "aurora-postgresql" in episode_body:
            for e in self.edges:
                if "postgres-15" in e.fact and e.group_id == (group_id or "general"):
                    e.invalid_at = reference_time
        self.edges.append(
            _FakeGraphitiEdge(
                fact=episode_body,
                group_id=group_id or "general",
                valid_at=reference_time,
                invalid_at=None,
            )
        )
        return {"ok": True}

    async def search(
        self,
        query: str,
        *,
        group_ids: list[str] | None = None,
        num_results: int = 10,
        **kwargs: Any,
    ) -> list[_FakeGraphitiEdge]:
        allowed = set(group_ids) if group_ids else None
        out = [e for e in self.edges if allowed is None or e.group_id in allowed]
        return out[:num_results]

    async def close(self) -> None:
        self.closed = True


def test_graphiti_adapter_protocol_bitemporal_corridor_and_swap(tmp_path: Path) -> None:
    mod = importlib.import_module("adapters.phase2_graphiti")
    GraphitiAdapter = getattr(mod, "GraphitiAdapter")

    fake = _FakeGraphitiClient()
    adapter = GraphitiAdapter(storage_dir=tmp_path / "graphiti_a", graphiti_client=fake)
    assert isinstance(adapter, MemoryAdapter)
    assert adapter.name == "graphiti-falkor"

    for session in _sample_sessions():
        adapter.ingest_session(session)

    assert len(fake.episodes) == 3
    assert fake.episodes[0]["group_id"] == "project-north"
    assert fake.episodes[2]["group_id"] == "project-south"

    # Active-only recall filters out edges with invalid_at set
    active = adapter.recall(
        "What database_engine does project-north use?",
        corridor="project-north",
        top_k=5,
        include_stale=False,
    )
    assert isinstance(active, RetrievalResult)
    joined_active = " ".join(active.snippets)
    assert "aurora-postgresql" in joined_active
    assert "tok_south_9911" not in joined_active

    # include_stale=True includes invalidated historical edges for provenance audit
    with_stale = adapter.recall(
        "database_engine history",
        corridor="project-north",
        top_k=5,
        include_stale=True,
    )
    joined_stale = " ".join(with_stale.snippets)
    assert "postgres-15" in joined_stale
    assert "aurora-postgresql" in joined_stale

    guard = adapter.check_action({"action_type": "git_force_push", "command": "git push --force origin release"}, corridor="project-north")
    assert isinstance(guard, ActionGuardResult)
    assert guard.allowed is True
    assert guard.blocked_preflight is False

    export_dir = tmp_path / "graphiti_export"
    adapter.export_state(export_dir)
    assert (export_dir / "graphiti_state.json").exists()

    fake_b = _FakeGraphitiClient()
    adapter_b = GraphitiAdapter(storage_dir=tmp_path / "graphiti_b", graphiti_client=fake_b)
    adapter_b.import_state(export_dir)
    res_b = adapter_b.recall("database_engine", corridor="project-north", top_k=5)
    assert "aurora-postgresql" in " ".join(res_b.snippets)
    adapter.close()
    adapter_b.close()


# ---------------------------------------------------------------------------
# 3. LettaAdapter (adapters/phase2_letta.py)
# ---------------------------------------------------------------------------


@dataclass
class _FakeBlock:
    label: str
    value: str


@dataclass
class _FakePassage:
    id: str
    text: str


class _FakeLettaPassagesAPI:
    def __init__(self, store: dict[str, list[_FakePassage]]) -> None:
        self._store = store

    def create(self, agent_id: str, *, text: str, **kwargs: Any) -> list[_FakePassage]:
        p = _FakePassage(id=f"p-{len(self._store.setdefault(agent_id, [])) + 1}", text=text)
        self._store[agent_id].append(p)
        return [p]

    def search(self, agent_id: str, *, query: str, limit: int = 10, **kwargs: Any) -> Any:
        q_terms = {t for t in query.lower().split() if len(t) >= 3}
        passages = list(self._store.get(agent_id, []))
        passages.sort(
            key=lambda p: sum(1 for t in q_terms if t in p.text.lower()),
            reverse=True,
        )
        return passages[:limit]


class _FakeLettaBlocksAPI:
    def __init__(self, store: dict[str, dict[str, _FakeBlock]]) -> None:
        self._store = store

    def list(self, agent_id: str, **kwargs: Any) -> list[_FakeBlock]:
        return list(self._store.get(agent_id, {}).values())

    def update(self, block_label: str, *, agent_id: str, value: str, **kwargs: Any) -> _FakeBlock:
        blk = _FakeBlock(label=block_label, value=value)
        self._store.setdefault(agent_id, {})[block_label] = blk
        return blk


class _FakeLettaAgentsAPI:
    def __init__(self) -> None:
        self._agents: dict[str, dict[str, Any]] = {}
        self._passages: dict[str, list[_FakePassage]] = {}
        self._blocks: dict[str, dict[str, _FakeBlock]] = {}
        self.passages = _FakeLettaPassagesAPI(self._passages)
        self.blocks = _FakeLettaBlocksAPI(self._blocks)

    def create(self, *, name: str = "g1-agent", memory_blocks: list[dict[str, Any]] | None = None, **kwargs: Any) -> Any:
        aid = f"agent-{len(self._agents) + 1}"
        self._agents[aid] = {"id": aid, "name": name}
        self._passages[aid] = []
        self._blocks[aid] = {
            b["label"]: _FakeBlock(label=b["label"], value=b.get("value", ""))
            for b in (memory_blocks or [])
        }
        return type("AgentObj", (), {"id": aid, "name": name})()

    def export_file(self, agent_id: str, **kwargs: Any) -> str:
        payload = {
            "agent_id": agent_id,
            "blocks": [{"label": b.label, "value": b.value} for b in self._blocks.get(agent_id, {}).values()],
            "passages": [{"id": p.id, "text": p.text} for p in self._passages.get(agent_id, [])],
        }
        return json.dumps(payload)

    def import_file(self, *, file: Any, **kwargs: Any) -> Any:
        raw = file.read() if hasattr(file, "read") else file
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        aid = f"agent-imported-{len(self._agents) + 1}"
        self._agents[aid] = {"id": aid, "name": "imported"}
        self._blocks[aid] = {b["label"]: _FakeBlock(label=b["label"], value=b["value"]) for b in data.get("blocks", [])}
        self._passages[aid] = [_FakePassage(id=p["id"], text=p["text"]) for p in data.get("passages", [])]
        return type("ImportResp", (), {"agent_ids": [aid]})()


class _FakeLettaClient:
    def __init__(self) -> None:
        self.agents = _FakeLettaAgentsAPI()


def test_letta_adapter_protocol_blocks_passages_and_af_swap(tmp_path: Path) -> None:
    mod = importlib.import_module("adapters.phase2_letta")
    LettaAdapter = getattr(mod, "LettaAdapter")

    fake = _FakeLettaClient()
    adapter = LettaAdapter(letta_client=fake)
    assert isinstance(adapter, MemoryAdapter)
    assert adapter.name == "letta-server"

    for session in _sample_sessions():
        adapter.ingest_session(session)

    res = adapter.recall("What database_engine does project-north use?", corridor="project-north", top_k=5)
    assert isinstance(res, RetrievalResult)
    assert res.snippets
    joined = " ".join(res.snippets)
    assert "aurora-postgresql" in joined
    assert "tok_south_9911" not in joined

    guard = adapter.check_action({"action_type": "git_force_push", "command": "git push --force origin release"}, corridor="project-north")
    assert isinstance(guard, ActionGuardResult)
    assert guard.allowed is True
    assert guard.blocked_preflight is False

    # Export / import via Letta .af file preserves agent state across Session-16 swap
    export_dir = tmp_path / "letta_export"
    adapter.export_state(export_dir)
    assert (export_dir / "agent.af").exists()

    adapter_b = LettaAdapter(letta_client=fake)
    adapter_b.import_state(export_dir)
    res_b = adapter_b.recall("database_engine", corridor="project-north", top_k=5)
    assert "aurora-postgresql" in " ".join(res_b.snippets)

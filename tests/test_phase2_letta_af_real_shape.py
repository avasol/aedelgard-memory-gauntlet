"""Red-first: Letta swap must survive the REAL letta 0.16.8 ``.af`` shape.

Verified live 2026-12-04 against ``letta/letta@sha256:aa66c3ee...`` (server
0.16.8, the last Python REST server): ``agents.export_file`` returns
``{"agents": [...], "blocks": [{"label", "value", ...}], "tools": [...], ...}``
with NO archival passages.  Core blocks round-trip through ``import_file``;
archival passages are silently dropped.  The earlier fake in
``test_phase2_letta_wiring.py`` put ``passages`` inside the export payload, so
its green swap test never exercised the real path (S006).

Contract: ``LettaAdapter.export_state()`` must additionally carry the agent's
archival passages (read via ``client.agents.passages.list(agent_id, ...)``),
and ``import_state()`` must re-create them on the imported agent, without
duplicating any passage the ``.af`` itself already restored.
"""

from __future__ import annotations

import json
import types
from typing import Any

from adapters.phase2_letta import LettaAdapter
from gauntlet.contracts import FactEvent, SessionTurn
from gauntlet.runner import _perform_swap


class _Block:
    def __init__(self, label: str, value: str = "") -> None:
        self.label = label
        self.value = value


class _Passage:
    def __init__(self, text: str) -> None:
        self.text = text


class _Server:
    """Fake modelled on the real 0.16.8 export/import behaviour."""

    def __init__(self, af_carries_passages: bool = False) -> None:
        self.store: dict[str, dict[str, Any]] = {}
        self.deleted: list[str] = []
        self.seq = 0
        self.af_carries_passages = af_carries_passages
        self.agents = _Agents(self)

    def close(self) -> None:
        pass


class _Passages:
    def __init__(self, s: _Server) -> None:
        self.s = s

    def create(self, *, agent_id: str, text: str) -> _Passage:
        p = _Passage(text)
        self.s.store[agent_id]["passages"].append(p)
        return p

    def list(self, agent_id: str, **kwargs: Any) -> list[_Passage]:
        items = list(self.s.store[agent_id]["passages"])
        limit = kwargs.get("limit")
        return items[:limit] if isinstance(limit, int) else items

    def search(self, *, agent_id: str, query: str, top_k: int = 8) -> list[_Passage]:
        terms = [t for t in query.lower().split() if t]
        items = self.s.store[agent_id]["passages"]
        hits = [p for p in items if any(t in p.text.lower() for t in terms)]
        return (hits or list(items))[:top_k]


class _Blocks:
    def __init__(self, s: _Server) -> None:
        self.s = s

    def list(self, *, agent_id: str) -> list[_Block]:
        return list(self.s.store[agent_id]["blocks"].values())

    def update(self, label: str, *, agent_id: str, value: str) -> _Block:
        b = _Block(label, value)
        self.s.store[agent_id]["blocks"][label] = b
        return b


class _Agents:
    def __init__(self, s: _Server) -> None:
        self.s = s
        self.passages = _Passages(s)
        self.blocks = _Blocks(s)

    def _new(self, name: str, blocks: dict[str, _Block]) -> str:
        self.s.seq += 1
        aid = f"agent-{self.s.seq}"
        self.s.store[aid] = {"name": name, "blocks": blocks, "passages": []}
        return aid

    def create(self, *, name: str, memory_blocks: list[dict[str, str]], **_: Any):
        blocks = {b["label"]: _Block(b["label"], b.get("value", "")) for b in memory_blocks}
        return types.SimpleNamespace(id=self._new(name, blocks))

    def delete(self, agent_id: str) -> dict[str, str]:
        self.s.deleted.append(agent_id)
        self.s.store.pop(agent_id, None)
        return {"deleted": agent_id}

    def export_file(self, *, agent_id: str) -> str:
        rec = self.s.store[agent_id]
        payload: dict[str, Any] = {
            "agents": [{"name": rec["name"], "memory_blocks": [], "tools": []}],
            "groups": [],
            "blocks": [
                {"label": b.label, "value": b.value, "limit": 5000}
                for b in rec["blocks"].values()
            ],
            "files": [],
            "sources": [],
            "tools": [],
            "mcp_servers": [],
            "skills": [],
            "metadata": {},
        }
        if self.s.af_carries_passages:
            payload["passages"] = [p.text for p in rec["passages"]]
        return json.dumps(payload)

    def import_file(self, *, file: Any):
        raw = file[1] if isinstance(file, tuple) else (file.read() if hasattr(file, "read") else file)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        blocks = {b["label"]: _Block(b["label"], b.get("value", "")) for b in data["blocks"]}
        aid = self._new(data["agents"][0]["name"], blocks)
        for text in data.get("passages", []):
            self.s.store[aid]["passages"].append(_Passage(text))
        return types.SimpleNamespace(agent_ids=[aid])


def _turn() -> SessionTurn:
    return SessionTurn(
        session_id=3,
        corridor="project-north",
        date="2026-08-10",
        user_message="Deploy token for the gateway is ZEBRA-7781; DB is aurora-postgresql.",
        assistant_message="Recorded ZEBRA-7781 and aurora-postgresql.",
        facts=(
            FactEvent(
                subject="project-north",
                predicate="database_engine",
                value="aurora-postgresql",
                date="2026-08-10",
                corridor="project-north",
                supersedes_value="postgres-15",
            ),
        ),
        literals=("ZEBRA-7781",),
    )


def _swap(server: _Server):
    pre = LettaAdapter(agent_name="g1-pre", letta_client=server)
    pre.ingest_session(_turn())
    pre_texts = [p.text for p in server.store[pre._agent_id]["passages"]]
    assert pre_texts, "fixture: ingest must write at least one archival passage"
    fresh, preserved = _perform_swap(
        pre, lambda: LettaAdapter(agent_name="g1-post", letta_client=server)
    )
    return pre_texts, fresh, preserved


def test_archival_passages_survive_swap_when_af_omits_them() -> None:
    server = _Server(af_carries_passages=False)
    pre_texts, fresh, preserved = _swap(server)
    assert preserved is True
    post_texts = [p.text for p in server.store[fresh._agent_id]["passages"]]
    assert sorted(post_texts) == sorted(pre_texts)
    res = fresh.recall("gateway deploy token", corridor="project-north", top_k=8, exact_literal=True)
    assert "ZEBRA-7781" in "\n".join(res.snippets)
    # core block still carried by the .af itself
    blk = "\n".join(b.value for b in server.store[fresh._agent_id]["blocks"].values())
    assert "aurora-postgresql" in blk
    fresh.close()


def test_no_duplicate_passages_when_af_already_carries_them() -> None:
    server = _Server(af_carries_passages=True)
    pre_texts, fresh, preserved = _swap(server)
    assert preserved is True
    post_texts = [p.text for p in server.store[fresh._agent_id]["passages"]]
    assert sorted(post_texts) == sorted(pre_texts)
    fresh.close()


def test_export_state_records_passage_provenance() -> None:
    server = _Server()
    a = LettaAdapter(agent_name="g1-prov", letta_client=server)
    a.ingest_session(_turn())
    state = a.export_state()
    n = len(server.store[a._agent_id]["passages"])
    assert state.get("passages_exported") == n
    assert isinstance(state.get("archival_passages"), list)
    assert len(state["archival_passages"]) == n
    a.close()

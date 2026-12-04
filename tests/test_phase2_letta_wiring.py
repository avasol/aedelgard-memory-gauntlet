"""Red-first acceptance tests for Phase 2 Letta adapter wiring & swap portability."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from adapters.phase2_letta import LettaAdapter, PROJECT_STATE_BLOCK
from gauntlet.contracts import FactEvent, SessionTurn
from gauntlet.live_brains import build_adapter_factories, build_parser
from gauntlet.runner import _perform_swap


class _FakeBlock:
    def __init__(self, label: str, value: str = "") -> None:
        self.label = label
        self.value = value


class _FakePassage:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeLettaServer:
    """In-memory Letta server stub mirroring letta-client==1.12.1 surfaces."""

    def __init__(self) -> None:
        self.agents_store: dict[str, dict[str, Any]] = {}
        self.deleted_ids: list[str] = []
        self._seq = 0
        self.closed = False
        self.agents = _FakeAgentsAPI(self)

    def close(self) -> None:
        self.closed = True


class _FakePassagesAPI:
    def __init__(self, server: _FakeLettaServer) -> None:
        self._server = server

    def create(self, *, agent_id: str, text: str) -> _FakePassage:
        p = _FakePassage(text)
        self._server.agents_store[agent_id]["passages"].append(p)
        return p

    def search(self, *, agent_id: str, query: str, top_k: int = 8) -> list[_FakePassage]:
        passages = self._server.agents_store[agent_id]["passages"]
        return list(passages)[:top_k]


class _FakeBlocksAPI:
    def __init__(self, server: _FakeLettaServer) -> None:
        self._server = server

    def list(self, *, agent_id: str) -> list[_FakeBlock]:
        return list(self._server.agents_store[agent_id]["blocks"].values())

    def update(self, label: str, *, agent_id: str, value: str) -> _FakeBlock:
        blk = _FakeBlock(label, value)
        self._server.agents_store[agent_id]["blocks"][label] = blk
        return blk


class _FakeAgentsAPI:
    def __init__(self, server: _FakeLettaServer) -> None:
        self._server = server
        self.passages = _FakePassagesAPI(server)
        self.blocks = _FakeBlocksAPI(server)

    def create(
        self,
        *,
        name: str,
        memory_blocks: list[dict[str, str]],
        model: str | None = None,
        embedding: str | None = None,
    ) -> types.SimpleNamespace:
        self._server._seq += 1
        agent_id = f"agent-{self._server._seq}"
        blocks = {b["label"]: _FakeBlock(b["label"], b.get("value", "")) for b in memory_blocks}
        self._server.agents_store[agent_id] = {
            "id": agent_id,
            "name": name,
            "model": model,
            "embedding": embedding,
            "blocks": blocks,
            "passages": [],
        }
        return types.SimpleNamespace(id=agent_id)

    def delete(self, agent_id: str) -> dict[str, str]:
        self._server.deleted_ids.append(agent_id)
        self._server.agents_store.pop(agent_id, None)
        return {"deleted": agent_id}

    def export_file(self, *, agent_id: str) -> str:
        rec = self._server.agents_store[agent_id]
        payload = {
            "name": rec["name"],
            "blocks": {k: v.value for k, v in rec["blocks"].items()},
            "passages": [p.text for p in rec["passages"]],
        }
        return json.dumps(payload)

    def import_file(self, *, file: Any) -> types.SimpleNamespace:
        if isinstance(file, tuple):
            raw = file[1]
        elif hasattr(file, "read"):
            raw = file.read()
        else:
            raw = file
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        data = json.loads(raw)
        self._server._seq += 1
        agent_id = f"agent-imported-{self._server._seq}"
        self._server.agents_store[agent_id] = {
            "id": agent_id,
            "name": data["name"],
            "blocks": {k: _FakeBlock(k, v) for k, v in data["blocks"].items()},
            "passages": [_FakePassage(t) for t in data["passages"]],
        }
        return types.SimpleNamespace(agent_ids=[agent_id])


def _sample_turn() -> SessionTurn:
    return SessionTurn(
        session_id=1,
        corridor="project-north",
        date="2026-08-10",
        user_message="Switch database to aurora-postgresql.",
        assistant_message="Recorded aurora-postgresql as active database_engine.",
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
    )


def test_letta_import_state_accepts_mapping_and_runner_swap_preserves_state() -> None:
    server = _FakeLettaServer()
    pre = LettaAdapter(agent_name="g1-pre", letta_client=server)
    pre.ingest_session(_sample_turn())
    pre_agent_id = pre._agent_id
    assert pre_agent_id is not None

    # Runner calls _perform_swap(pre, factory) which passes export_state() dict to import_state().
    def factory() -> LettaAdapter:
        return LettaAdapter(agent_name="g1-post", letta_client=server)

    fresh, preserved = _perform_swap(pre, factory)
    assert preserved is True
    assert pre_agent_id in server.deleted_ids
    assert fresh._agent_id is not None
    assert fresh._agent_id != pre_agent_id

    res = fresh.recall("database_engine", corridor="project-north", top_k=5)
    joined = "\n".join(res.snippets)
    assert "aurora-postgresql" in joined
    fresh.close()


def test_letta_allows_keyless_localhost_but_requires_key_for_remote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_calls: list[dict[str, Any]] = []

    class _RecordingLetta:
        def __init__(self, **kwargs: Any) -> None:
            created_calls.append(kwargs)

        def close(self) -> None:
            pass

    fake_mod = types.ModuleType("letta_client")
    fake_mod.Letta = _RecordingLetta  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "letta_client", fake_mod)
    monkeypatch.delenv("LETTA_API_KEY", raising=False)
    monkeypatch.delenv("LETTA_BASE_URL", raising=False)

    # Localhost self-hosted server must work without LETTA_API_KEY
    local_adapter = LettaAdapter(base_url="http://127.0.0.1:8283")
    client = local_adapter._ensure_client()
    assert isinstance(client, _RecordingLetta)
    assert created_calls[-1]["base_url"] == "http://127.0.0.1:8283"
    assert not created_calls[-1].get("api_key")
    local_adapter.close()

    # Remote server must still require an API key
    remote_adapter = LettaAdapter(base_url="https://api.letta.com")
    with pytest.raises(RuntimeError, match="API key"):
        remote_adapter._ensure_client()


def test_letta_env_overrides_and_close_deletes_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LETTA_MODEL", "openai/gpt-4.1-mini")
    monkeypatch.setenv("LETTA_EMBEDDING", "openai/text-embedding-3-large")
    server = _FakeLettaServer()
    adapter = LettaAdapter(letta_client=server)
    assert adapter.model == "openai/gpt-4.1-mini"
    assert adapter.embedding == "openai/text-embedding-3-large"

    adapter.ingest_session(_sample_turn())
    aid = adapter._agent_id
    assert aid is not None
    adapter.close()
    assert aid in server.deleted_ids


def test_live_brains_wires_letta_cli_flags_and_factory(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--adapters",
            "letta-local",
            "--letta-base-url",
            "http://127.0.0.1:8283",
            "--letta-model",
            "openai/gpt-4.1-mini",
            "--letta-embedding",
            "openai/text-embedding-3-small",
        ]
    )
    assert args.letta_base_url == "http://127.0.0.1:8283"
    assert args.letta_model == "openai/gpt-4.1-mini"
    assert args.letta_embedding == "openai/text-embedding-3-small"

    factories = build_adapter_factories(
        ["letta"],
        output_dir=tmp_path,
        letta_base_url="http://127.0.0.1:9999",
        letta_model="openai/gpt-4.1-mini",
        letta_embedding="openai/text-embedding-3-small",
    )
    assert "letta-local" in factories
    a1 = factories["letta-local"]()
    a2 = factories["letta-local"]()
    assert a1.base_url == "http://127.0.0.1:9999"
    assert a1.model == "openai/gpt-4.1-mini"
    assert a1.embedding == "openai/text-embedding-3-small"
    assert a1.agent_name != a2.agent_name

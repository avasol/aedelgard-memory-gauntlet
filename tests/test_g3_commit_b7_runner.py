"""Commit B.7 red-first tests for ``tracks/g3/runner.py``.

Covers the two runner-side bugs caught in the B.6b 1-seed cloud pilot:
1. Standalone ``--condition g3a`` left ``live_client = None`` because
   ``PLAYBACK_CONDITIONS`` excluded ``"g3a"``, causing ``_run_g3a_leg``
   to crash with ``AttributeError: 'NoneType' object has no attribute 'call_turn'``
   and void the run at $0.00.
2. ``_worker_tool_specs(arm)`` emitted empty ``{"type": "object", "properties": {}}``
   stubs and generic descriptions for every tool, causing live models to
   guess invalid parameter names (e.g. ``palace_kg_query(query=...)`` or
   ``palace_search(corridor=...)`` without ``query``) and hit ``turn_cap=4``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tracks.g3 import runner as g3_runner
from tracks.g3.dispatcher import TOOL_NAMES_BY_ARM


def test_standalone_g3a_live_resolves_live_client_instead_of_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Standalone live ``--condition g3a`` must resolve a non-None client."""
    sentinel_client = object()
    resolved_calls: list[dict[str, Any]] = []
    g3a_seen_clients: list[Any] = []

    def fake_resolve_live_client(**kwargs: Any) -> Any:
        resolved_calls.append(dict(kwargs))
        return sentinel_client

    def fake_run_g3a_leg(*args: Any, **kwargs: Any) -> dict[str, Any]:
        # Accept client either positionally or by keyword
        client_arg = kwargs.get("client")
        if client_arg is None and len(args) >= 4:
            client_arg = args[3]
        g3a_seen_clients.append(client_arg)
        return {
            "available": True,
            "verdict": "PASS",
            "models": ["ministral-8b-2512"],
            "probes": 1,
            "live_model_calls": 1,
            "cost_usd": 0.001,
            "errors": [],
        }

    monkeypatch.setattr(g3_runner, "_resolve_live_client", fake_resolve_live_client)
    monkeypatch.setattr(g3_runner, "_run_g3a_leg", fake_run_g3a_leg)
    monkeypatch.setattr(g3_runner, "is_git_tree_clean", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        g3_runner,
        "verify_core_lockfile",
        lambda *_a, **_kw: {"ok": True, "matches": True, "sha256": "0" * 64},
    )

    g3_runner.run_g3_live(
        output_dir=tmp_path / "out",
        condition="g3a",
        seed="20261211",
        arms=["A2"],
        models=["ministral-8b-2512"],
        client=None,
        cost_abort_usd=5.0,
        require_verified_venv=False,
    )

    assert len(resolved_calls) == 1, "standalone --condition g3a must call _resolve_live_client"
    assert len(g3a_seen_clients) == 1
    assert g3a_seen_clients[0] is sentinel_client, (
        f"_run_g3a_leg received {g3a_seen_clients[0]!r} instead of resolved live client"
    )


def test_worker_tool_specs_have_real_parameters_and_descriptions() -> None:
    """Every arm's tool specs must carry real parameter schemas and descriptions."""
    for arm in ("A1", "A2", "A3", "S1", "S2"):
        specs = g3_runner._worker_tool_specs(arm)
        names = [s["name"] for s in specs]
        assert names == list(TOOL_NAMES_BY_ARM[arm]), f"arm {arm} tool order mismatch"
        by_name = {s["name"]: s for s in specs}

        for name, spec in by_name.items():
            desc = str(spec.get("description") or "").strip()
            assert desc, f"{arm}.{name} missing description"
            assert not desc.startswith(f"Arm {arm} memory tool "), (
                f"{arm}.{name} still uses placeholder description: {desc!r}"
            )
            params = spec.get("parameters")
            assert isinstance(params, dict) and params.get("type") == "object"

        if arm in ("A1", "A2", "A3"):
            ps = by_name["palace_search"]["parameters"]
            assert "query" in ps.get("properties", {})
            assert "corridor" in ps.get("properties", {})
            assert "include_stale" in ps.get("properties", {})
            assert "query" in ps.get("required", [])

            kgq = by_name["palace_kg_query"]["parameters"]
            assert {"subject", "predicate", "object"}.issubset(kgq.get("properties", {}).keys())

            sup = by_name["palace_supersede_drawer"]["parameters"]
            assert {"old_query", "new_content", "drawer_id"}.issubset(sup.get("properties", {}).keys())
            assert {"old_query", "new_content"}.issubset(set(sup.get("required", [])))

            ret = by_name["palace_retire_drawer"]["parameters"]
            assert {"old_query", "reason", "drawer_id"}.issubset(ret.get("properties", {}).keys())

            if arm in ("A2", "A3"):
                jf = by_name["journal_find"]["parameters"]
                assert "query" in jf.get("properties", {})
                assert "query" in jf.get("required", [])
        else:
            ms = by_name["mempalace_search"]["parameters"]
            assert {"query", "limit", "wing", "room"}.issubset(ms.get("properties", {}).keys())
            assert "query" in ms.get("required", [])

            mkg = by_name["mempalace_kg_query"]["parameters"]
            assert "entity" in mkg.get("properties", {})

            mupd = by_name["mempalace_update_drawer"]["parameters"]
            assert {"drawer_id", "content"}.issubset(mupd.get("properties", {}).keys())


def test_tool_schemas_json_exists_and_covers_all_arm_tools() -> None:
    schema_path = Path(__file__).resolve().parents[1] / "tracks" / "g3" / "tool_schemas.json"
    assert schema_path.is_file(), f"missing frozen tool schemas file: {schema_path}"
    data = json.loads(schema_path.read_text(encoding="utf-8"))
    assert set(TOOL_NAMES_BY_ARM["A2"]).issubset(set(data["core"].keys()))
    assert set(TOOL_NAMES_BY_ARM["S1"]).issubset(set(data["stock"].keys()))

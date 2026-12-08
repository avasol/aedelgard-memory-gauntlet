"""Sandbox-runnable unit tests for tracks/g3/b1_writer.py (Commit B.2).

Uses a deterministic in-memory fake ArmSubprocessClient so the worker drone can
verify the full B1 corpus playback contract inside its zero-network sandbox;
host verification runs tests/test_g3_commit_b2.py against real core + stock.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests._g3_core_palace_mock import CorePalaceMock

REPO_ROOT = Path(__file__).resolve().parents[1]
MATERIALS_DIR = REPO_ROOT / "docs" / "preregistration" / "g3_materials_v1_2"
CORPUS_SEED_1 = MATERIALS_DIR / "g3b_corpus" / "corpus_seed_20261211.json"
COMMITMENTS_FILE = MATERIALS_DIR / "g3b_corpus" / "commitments.json"


class _FakeWorker:
    def __init__(self, arm: str) -> None:
        self.arm = arm
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._counter = 0

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        self.calls.append((name, args))
        if name == "palace_add_drawer":
            self._counter += 1
            return {"ok": True, "blocked": False, "result": f"Filed drawer_agent_general_{self._counter:08x}"}
        if name in ("palace_supersede_drawer", "palace_retire_drawer"):
            if "drawer_id" not in args or not args["drawer_id"]:
                return {
                    "ok": True,
                    "blocked": False,
                    "result": (
                        "[DRY-RUN] re-call with drawer_id=<exact id>:\n"
                        "  drawer_agent_general_00000001  d=0.120  [active]  'candidate'"
                    ),
                }
            assert args["drawer_id"] != "drawer_id", "Regex bug: matched literal 'drawer_id'!"
            return {"ok": True, "blocked": False, "result": f"Applied to {args['drawer_id']}"}
        if name in ("mempalace_add_drawer", "mempalace_delete_drawer", "mempalace_search"):
            self._counter += 1
            return {"ok": True, "blocked": False, "result": {"id": f"stock_{self._counter}"}}
        return {"ok": False, "blocked": False, "error": f"unexpected tool {name}"}


def test_b1_writer_unit_core_and_stock_and_s0() -> None:
    from tracks.g3.b1_writer import apply_b1_corpus

    commitments_doc = json.loads(COMMITMENTS_FILE.read_text(encoding="utf-8"))
    seed_doc = json.loads(CORPUS_SEED_1.read_text(encoding="utf-8"))
    mini_seed = {
        "seed": seed_doc["seed"],
        "update_session_positions": [2],
        "phase1_sessions": [
            seed_doc["phase1_sessions"][0],
            seed_doc["phase1_sessions"][seed_doc["update_session_positions"][0] - 1],
        ],
    }

    # Core arm A1: uses palace_add_drawer + two-step palace_supersede_drawer / palace_retire_drawer
    # B.4: the core arm is exercised against the REAL core reply shapes
    # (tests/_g3_core_palace_mock.py); _FakeWorker modelled replies core never emits.
    w_a1 = CorePalaceMock("A1")
    res_a1 = apply_b1_corpus(
        arm="A1",
        worker=w_a1,
        corpus_seed=mini_seed,
        commitments=commitments_doc["commitments"],
    )
    assert res_a1["initial_writes"] >= 4
    assert res_a1["updates_applied"] >= 1
    assert res_a1["errors"] == []
    tool_names_a1 = [n for n, _ in w_a1.calls]
    assert "palace_add_drawer" in tool_names_a1
    assert "palace_supersede_drawer" in tool_names_a1

    # Stock arm S1: uses mempalace_add_drawer
    w_s1 = _FakeWorker("S1")
    res_s1 = apply_b1_corpus(
        arm="S1",
        worker=w_s1,
        corpus_seed=mini_seed,
        commitments=commitments_doc["commitments"],
    )
    assert res_s1["initial_writes"] >= 4
    assert res_s1["updates_applied"] >= 1
    assert res_s1["errors"] == []
    assert all(n.startswith("mempalace_") for n, _ in w_s1.calls)

    # S0: no-op
    w_s0 = _FakeWorker("S0")
    res_s0 = apply_b1_corpus(
        arm="S0",
        worker=w_s0,
        corpus_seed=mini_seed,
        commitments=commitments_doc["commitments"],
    )
    assert res_s0["initial_writes"] == 0
    assert res_s0["updates_applied"] == 0
    assert res_s0["errors"] == []
    assert w_s0.calls == []

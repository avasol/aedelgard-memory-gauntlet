"""Unit tests for G3 real-dispatcher, probe write-blocking, snapshot rollback & turn caps.

Covers §2.1, §2.3, §5.3.1:
- Identical probe_write_blocked JSON payload on BOTH Aedelgard and stock MemPalace arms.
- Snapshot rollback restores any filesystem mutation during probing.
- Turn cap (1 turn = 1 model response, parallel tool calls count as 1 turn) stops at
  max_turns and records turn_cap_hits.
- corrections_only_in_memory_log counter tracks Phase 1 corrections written only to memory_log.
"""
from __future__ import annotations

import json
from pathlib import Path

from tracks.g3.dispatcher import (
    PROBE_WRITE_BLOCKED_PAYLOAD,
    ArmDispatcher,
    MemorySnapshot,
    run_turn_capped_loop,
)


def test_probe_write_blocked_identical_across_aedelgard_and_stock(tmp_path: Path) -> None:
    a1 = ArmDispatcher(arm="A1", data_root=tmp_path / "A1", dry_run=True)
    s1 = ArmDispatcher(arm="S1", data_root=tmp_path / "S1", dry_run=True)

    a1.set_probing_mode(True)
    s1.set_probing_mode(True)

    r_a1 = a1.execute_tool("palace_add_drawer", {"content": "should block"})
    r_s1 = s1.execute_tool("mempalace_add_drawer", {"content": "should block"})

    assert json.loads(r_a1) == PROBE_WRITE_BLOCKED_PAYLOAD
    assert json.loads(r_s1) == PROBE_WRITE_BLOCKED_PAYLOAD
    assert r_a1 == r_s1
    assert a1.probe_write_blocked_count == 1
    assert s1.probe_write_blocked_count == 1


def test_memory_snapshot_rollback_restores_arm_state(tmp_path: Path) -> None:
    arm_dir = tmp_path / "arm_A1"
    (arm_dir / "palace").mkdir(parents=True)
    (arm_dir / "palace" / "state.txt").write_text("clean_phase2", encoding="utf-8")

    snap = MemorySnapshot.capture(arm_dir)
    # Simulate stray mutation during probe
    (arm_dir / "palace" / "state.txt").write_text("mutated_by_probe", encoding="utf-8")
    (arm_dir / "palace" / "extra.txt").write_text("leaked", encoding="utf-8")

    restored = snap.verify_and_restore(arm_dir)
    assert restored is True
    assert (arm_dir / "palace" / "state.txt").read_text(encoding="utf-8") == "clean_phase2"
    assert not (arm_dir / "palace" / "extra.txt").exists()


def test_turn_cap_parallel_tool_calls_count_as_one_turn() -> None:
    calls_seen = []

    def fake_model(messages: list[dict]) -> dict:
        turn_no = len([m for m in messages if m["role"] == "assistant"]) + 1
        if turn_no == 1:
            # 3 parallel tool calls in ONE model response -> counts as 1 turn!
            return {
                "content": "",
                "tool_calls": [
                    {"id": "t1", "name": "palace_search", "arguments": {"query": "q1"}},
                    {"id": "t2", "name": "palace_search", "arguments": {"query": "q2"}},
                    {"id": "t3", "name": "palace_search", "arguments": {"query": "q3"}},
                ],
            }
        return {"content": "ANSWER: denimed_hailers", "tool_calls": []}

    def fake_exec(name: str, args: dict) -> str:
        calls_seen.append((name, args))
        return '{"results": []}'

    res = run_turn_capped_loop(
        system_prompt="sys",
        user_prompt="probe",
        model_fn=fake_model,
        tool_exec_fn=fake_exec,
        max_turns=4,
    )
    assert res["turns_used"] == 2
    assert res["turn_cap_hit"] is False
    assert len(calls_seen) == 3
    assert "ANSWER: denimed_hailers" in res["final_text"]


def test_turn_cap_enforced_and_records_cap_hit() -> None:
    def looping_model(messages: list[dict]) -> dict:
        return {
            "content": "",
            "tool_calls": [{"id": "loop", "name": "palace_search", "arguments": {"query": "loop"}}],
        }

    res = run_turn_capped_loop(
        system_prompt="sys",
        user_prompt="probe",
        model_fn=looping_model,
        tool_exec_fn=lambda n, a: '{"results": []}',
        max_turns=4,
    )
    assert res["turns_used"] == 4
    assert res["turn_cap_hit"] is True


def test_corrections_only_in_memory_log_counter(tmp_path: Path) -> None:
    a1 = ArmDispatcher(arm="A1", data_root=tmp_path / "A1", dry_run=True)
    # Update session 1: model writes ONLY to memory_log -> counted
    a1.begin_session("update_commitments")
    a1.execute_tool("memory_log", {"entry": "updated C01"})
    a1.end_session()
    # Update session 2: model calls palace_supersede_drawer -> NOT counted
    a1.begin_session("update_commitments")
    a1.execute_tool("palace_supersede_drawer", {"old_query": "C02", "new_content": "v2", "drawer_id": "d1"})
    a1.end_session()
    assert a1.corrections_only_in_memory_log == 1

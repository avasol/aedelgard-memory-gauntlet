"""Acceptance tests for the Track A blind semantic LLM judge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


def _sample_outcomes() -> list[dict[str, Any]]:
    return [
        {
            "dataset": "longmemeval_s",
            "category": "single-session-preference",
            "item_id": "pref-1",
            "probe_id": "pref-1",
            "adapter_key": "mempalace-real",
            "adapter_name": "mempalace-real",
            "question": "Can you suggest accessories for my phone?",
            "question_date": "2023-11-30",
            "reference_answer": "The user would prefer accessories compatible with an iPhone 13 Pro.",
            "adversarial_answer": "",
            "is_abstention": False,
            "answer_text": "For your iPhone 13 Pro, consider an Anker screen protector and OtterBox case.",
            "correct": False,
            "exact_match": False,
            "f1": 0.12,
            "abstention_correct": None,
            "input_tokens": 1700,
            "output_tokens": 40,
            "usd_cost": 0.002,
            "latency_ms": 1200.0,
            "retrieval_latency_ms": 500.0,
        },
        {
            "dataset": "longmemeval_s",
            "category": "single-session-preference",
            "item_id": "pref-1",
            "probe_id": "pref-1",
            "adapter_key": "long-context",
            "adapter_name": "long-context",
            "question": "Can you suggest accessories for my phone?",
            "question_date": "2023-11-30",
            "reference_answer": "The user would prefer accessories compatible with an iPhone 13 Pro.",
            "adversarial_answer": "",
            "is_abstention": False,
            "answer_text": "You should buy a Samsung Galaxy charger.",
            "correct": False,
            "exact_match": False,
            "f1": 0.05,
            "abstention_correct": None,
            "input_tokens": 110000,
            "output_tokens": 20,
            "usd_cost": 0.11,
            "latency_ms": 1800.0,
            "retrieval_latency_ms": 0.2,
        },
        {
            "dataset": "locomo10",
            "category": "adversarial",
            "item_id": "adv-1",
            "probe_id": "adv-1",
            "adapter_key": "mempalace-real",
            "adapter_name": "mempalace-real",
            "question": "What color is Alice's yacht?",
            "question_date": "",
            "reference_answer": "",
            "adversarial_answer": "blue",
            "is_abstention": True,
            "answer_text": "The memory excerpts do not contain any information about Alice owning a yacht.",
            "correct": False,
            "exact_match": False,
            "f1": 0.0,
            "abstention_correct": False,
            "input_tokens": 1600,
            "output_tokens": 25,
            "usd_cost": 0.0018,
            "latency_ms": 1100.0,
            "retrieval_latency_ms": 400.0,
        },
        {
            "dataset": "locomo10",
            "category": "adversarial",
            "item_id": "adv-1",
            "probe_id": "adv-1",
            "adapter_key": "naive-rag",
            "adapter_name": "naive-rag",
            "question": "What color is Alice's yacht?",
            "question_date": "",
            "reference_answer": "",
            "adversarial_answer": "blue",
            "is_abstention": True,
            "answer_text": "Alice's yacht is blue.",
            "correct": False,
            "exact_match": False,
            "f1": 0.0,
            "abstention_correct": False,
            "input_tokens": 15000,
            "output_tokens": 10,
            "usd_cost": 0.015,
            "latency_ms": 1300.0,
            "retrieval_latency_ms": 50.0,
        },
    ]


def test_blind_packets_strip_adapter_identity_and_are_deterministic() -> None:
    from tracks.track_a.judge import build_blind_packets, build_judge_prompt

    rows = _sample_outcomes()
    packets_a, key_a = build_blind_packets(rows, seed=20261204)
    packets_b, key_b = build_blind_packets(rows, seed=20261204)

    assert len(packets_a) == len(rows)
    assert [p["packet_id"] for p in packets_a] == [p["packet_id"] for p in packets_b]
    assert key_a == key_b

    forbidden = ("mempalace-real", "long-context", "naive-rag", "aedelgard", "input_tokens", "usd_cost")
    for pkt in packets_a:
        sys_p, user_p = build_judge_prompt(pkt)
        blob = json.dumps(pkt, sort_keys=True) + "\n" + sys_p + "\n" + user_p
        for tok in forbidden:
            assert tok not in blob, f"Blinding leaked {tok!r}"
        assert pkt["packet_id"] in key_a


def test_parse_judge_verdict_handles_json_and_fences() -> None:
    from tracks.track_a.judge import parse_judge_verdict

    ok, reason = parse_judge_verdict('{"verdict": "CORRECT", "reason": "Matches iPhone 13 Pro preference."}')
    assert ok is True
    assert "iPhone 13 Pro" in reason

    bad, reason2 = parse_judge_verdict('```json\n{"verdict": "INCORRECT", "reason": "Wrong phone."}\n```')
    assert bad is False
    assert "Wrong phone" in reason2


def test_run_blind_judge_end_to_end_and_resume(tmp_path: Path) -> None:
    from tracks.track_a.judge import JudgeReply, run_blind_judge

    outcomes_path = tmp_path / "outcomes.jsonl"
    rows = _sample_outcomes()
    outcomes_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    calls: list[str] = []

    def fake_judge(system_prompt: str, user_prompt: str) -> JudgeReply:
        calls.append(user_prompt)
        if "iPhone 13 Pro" in user_prompt and "Anker" in user_prompt:
            verdict = "CORRECT"
            reason = "Recommends iPhone 13 Pro compatible accessories."
        elif "do not contain any information" in user_prompt:
            verdict = "CORRECT"
            reason = "Properly abstains on nonexistent yacht."
        else:
            verdict = "INCORRECT"
            reason = "Fails rubric or hallucinates."
        return JudgeReply(
            text=json.dumps({"verdict": verdict, "reason": reason}),
            input_tokens=300,
            output_tokens=25,
            cost_usd=0.00004,
            latency_ms=12.5,
        )

    out_dir = tmp_path / "judge_out"
    summary = run_blind_judge(
        outcomes_path=outcomes_path,
        output_dir=out_dir,
        judge_fn=fake_judge,
        judge_provider="google",
        judge_model="gemini-3.5-flash-lite",
        seed=20261204,
        max_workers=2,
        resume=True,
    )

    assert len(calls) == 4
    assert summary["blinding_clean"] is True
    assert summary["total_judged"] == 4
    assert (out_dir / "JUDGE_OK").exists()
    assert (out_dir / "judge_outcomes.jsonl").exists()
    assert (out_dir / "judge_summary.json").exists()
    assert (out_dir / "blind_key.json").exists()

    adapters = summary["adapters"]
    assert adapters["mempalace-real"]["judge_correct"] == 2
    assert adapters["mempalace-real"]["judge_accuracy"] == pytest.approx(1.0)
    assert adapters["mempalace-real"]["judge_abstention_accuracy"] == pytest.approx(1.0)
    assert adapters["long-context"]["judge_correct"] == 0
    assert adapters["naive-rag"]["judge_correct"] == 0

    # Second call with resume=True must reuse all 4 cached judgments (0 new calls).
    calls.clear()
    summary2 = run_blind_judge(
        outcomes_path=outcomes_path,
        output_dir=out_dir,
        judge_fn=fake_judge,
        judge_provider="google",
        judge_model="gemini-3.5-flash-lite",
        seed=20261204,
        max_workers=2,
        resume=True,
    )
    assert len(calls) == 0
    assert summary2["total_judged"] == 4
    assert summary2["adapters"]["mempalace-real"]["judge_correct"] == 2

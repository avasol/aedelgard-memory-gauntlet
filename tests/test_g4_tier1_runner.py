"""Protected acceptance tests for G4 Tier 1 isolated runner (`tracks/g4/tier1_runner.py`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import pytest

from tracks.g3.clients import ModelTurnResponse
from tracks.g4.contracts import MAX_SEARCH_CALLS, MAX_UNIQUE_DRAWERS
from tracks.g4.corpus import generate_seed_corpus
from tracks.g4.tier1_contracts import TIER1_MAX_USD_DEFAULT
from tracks.g4.tier1_runner import (
    CostCeilingExceeded,
    Tier1CostGuard,
    execute_probe_with_client,
    main,
    run_tier1_cell,
)


def test_cost_guard_enforces_25_usd_circuit_breaker() -> None:
    guard = Tier1CostGuard(max_usd=TIER1_MAX_USD_DEFAULT)
    assert guard.max_usd == 25.00
    assert guard.spent_usd == 0.0
    guard.record(10.25)
    guard.record(14.75)
    assert pytest.approx(guard.spent_usd, rel=1e-6) == 25.00
    assert not guard.aborted
    with pytest.raises(CostCeilingExceeded):
        guard.record(0.01)
    assert guard.aborted


def test_adversarial_client_cannot_override_k_exceed_4_searches_or_write_in_phase4(
    tmp_path: Path,
) -> None:
    corpus = generate_seed_corpus(20261218)
    # Build one real stock W0C0 cell and test Phase-4 tool enforcement via execute_probe_with_client
    work_root = tmp_path / "adv_w0c0"
    report = run_tier1_cell(
        arm="W0C0",
        corpus=corpus,
        model_id="gemini-4-argon",
        work_root=work_root,
        dry_run=True,
        use_strace=True,
    )
    assert report.dry_run is True
    assert report.live_model_calls == 0
    assert report.total_cost_usd == 0.0

    # Now run an adversarial mock client against the populated palace in Phase 4
    probe = corpus.probes[0]
    step_counter = {"n": 0}

    class _AdversarialClient:
        def call_turn(
            self,
            model_id: str,
            system_prompt: str = "",
            messages: Sequence[Any] | None = None,
            tools: Sequence[Any] | None = None,
            *,
            max_tokens: int | None = None,
        ) -> ModelTurnResponse:
            step_counter["n"] += 1
            n = step_counter["n"]
            if n == 1:
                # Attempt illegal Phase-4 write + oversized k/limit override
                return ModelTurnResponse(
                    model_id=model_id,
                    served_model=model_id,
                    text="",
                    tool_calls=[
                        {
                            "id": "tc_write",
                            "name": "mempalace_add_drawer",
                            "arguments": {
                                "wing": "agent",
                                "room": "decision",
                                "content": "illegal phase4 write",
                            },
                        },
                        {
                            "id": "tc_s1",
                            "name": "mempalace_search",
                            "arguments": {"query": probe.query, "k": 99, "limit": 99},
                        },
                    ],
                )
            if n <= 5:
                # Spam 5 more search calls to test the <= 4 search call cap
                return ModelTurnResponse(
                    model_id=model_id,
                    served_model=model_id,
                    text="",
                    tool_calls=[
                        {
                            "id": f"tc_s{n}",
                            "name": "mempalace_search",
                            "arguments": {"query": f"{probe.query} variant {n}", "limit": 50},
                        }
                    ],
                )
            return ModelTurnResponse(
                model_id=model_id,
                served_model=model_id,
                text="ANSWER: UNKNOWN",
                tool_calls=[],
            )

    rec = execute_probe_with_client(
        arm="W0C0",
        work_root=work_root,
        probe=probe,
        model_id="gemini-4-argon",
        client=_AdversarialClient(),
    )
    assert rec.search_calls <= MAX_SEARCH_CALLS
    assert len(rec.unique_drawer_ids) <= MAX_UNIQUE_DRAWERS
    # Verify the illegal write tool call was blocked and never executed
    write_traces = [t for t in rec.tool_trace if t.get("name") == "mempalace_add_drawer"]
    assert write_traces and write_traces[0].get("blocked") is True
    # First search call must return <= 5 drawers despite k=99/limit=99
    first_search = next(t for t in rec.tool_trace if t.get("name") == "mempalace_search")
    assert int(first_search.get("returned_drawers", 0)) <= 5


def test_dry_run_cells_w1c0_and_w1c1_exercise_real_palace_strace_and_zero_oracle_peeking(
    tmp_path: Path,
) -> None:
    corpus = generate_seed_corpus(20261218)
    root_w1c0 = tmp_path / "cell_w1c0"
    root_w1c1 = tmp_path / "cell_w1c1"
    root_w1c0.mkdir(parents=True, exist_ok=True)
    root_w1c1.mkdir(parents=True, exist_ok=True)

    rep_w1c0 = run_tier1_cell(
        arm="W1C0",
        corpus=corpus,
        model_id="gemini-4-argon",
        work_root=root_w1c0,
        other_arm_roots=[root_w1c1],
        dry_run=True,
        use_strace=True,
    )
    rep_w1c1 = run_tier1_cell(
        arm="W1C1",
        corpus=corpus,
        model_id="claude-haiku-5-5",
        work_root=root_w1c1,
        other_arm_roots=[root_w1c0],
        dry_run=True,
        use_strace=True,
    )

    for rep in (rep_w1c0, rep_w1c1):
        assert rep.dry_run is True
        assert rep.live_model_calls == 0
        assert rep.total_cost_usd == 0.0
        assert rep.ingest_turns_completed == len(corpus.turns)
        assert len(rep.probe_records) == 60
        assert rep.stamp.passed is True
        assert rep.stamp.passive_tunnel_rooms >= 3
        assert rep.strace_audit.passed is True
        assert rep.strace_audit.syscalls_parsed > 0
        assert rep.strace_audit.cross_arm_violations == ()
        assert rep.strace_audit.host_palace_violations == ()
        assert rep.strace_audit.phase4_journal_opens == ()
        for rec in rep.probe_records:
            assert 1 <= rec.search_calls <= MAX_SEARCH_CALLS
            assert len(rec.unique_drawer_ids) <= MAX_UNIQUE_DRAWERS
            assert "ANSWER:" in rec.reply_text

    assert rep_w1c0.stamp.stock_zero_corridor_metadata is True
    assert rep_w1c1.stamp.corridor_stamped_drawers > 0
    assert rep_w1c1.stamp.unheaded_general_unstamped is True

    # Under dry-run retrieval-derived synthesis (no oracle peeking), W1C0 and W1C1 must achieve >= 95% accuracy and 0% P1 interference
    for rep in (rep_w1c0, rep_w1c1):
        p1 = [r for r in rep.probe_records if r.probe_class == "P1"]
        assert all(not r.grade.interfered for r in p1)
        passed_rate = sum(1 for r in rep.probe_records if r.grade.passed) / len(rep.probe_records)
        assert passed_rate >= 0.95


def test_cli_defaults_to_dry_run_and_guards_models_and_budget(tmp_path: Path) -> None:
    # Unknown model rejected (VOID_MODEL_MISSING guard)
    corpus = generate_seed_corpus(20261218)
    with pytest.raises(ValueError):
        run_tier1_cell(
            arm="W0C0",
            corpus=corpus,
            model_id="gpt-unlisted-99",
            work_root=tmp_path / "bad_model",
            dry_run=True,
        )

    # Budget > $25.00 rejected by CLI unless --allow-tier2-budget is set
    with pytest.raises(SystemExit):
        main(["--dry-run", "--max-usd", "30.0", "--output-dir", str(tmp_path / "over_cap")])

    # Single-cell CLI dry-run smoke writes manifest + report with 0 live calls
    out_dir = tmp_path / "cli_dry"
    rc = main(
        [
            "--dry-run",
            "--arms",
            "W0C0",
            "--seeds",
            "20261218",
            "--models",
            "gemini-4-argon",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "cells" / "cell_20261218_W0C0_gemini-4-argon.json").is_file()
    assert (out_dir / "manifest.json").is_file()

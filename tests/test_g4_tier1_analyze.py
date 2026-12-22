"""Protected acceptance tests for G4 Tier 1 analyzer & verdict engine (`tracks/g4/tier1_analyze.py`)."""
from __future__ import annotations

import pytest

from tracks.g4.contracts import (
    ARM_IDS,
    SEEDS,
    StampCheckResult,
    StraceAuditSummary,
)
from tracks.g4.tier1_contracts import (
    TIER1_MODELS,
    VOID_BUDGET_CAP,
    VOID_COST_CEILING,
    VOID_ISOLATION,
    VOID_MODEL_MISSING,
    VOID_STAMP,
    ProbeGrade,
    Tier1CellReport,
    Tier1ProbeRecord,
)
from tracks.g4.tier1_analyze import (
    analyze_tier1_reports,
    compute_tier1_metrics,
    evaluate_tier1_verdicts,
    evaluate_void_conditions,
    paired_tier1_cluster_bootstrap,
    render_tier1_markdown_report,
)


def _make_cell(
    arm: str,
    seed: int,
    model_id: str,
    *,
    p1_bleed_rate: float,
    p1_abstain: int = 0,
    wide_pass_rate: float = 1.0,
    dry_run: bool = False,
    strace_ok: bool = True,
    stamp_ok: bool = True,
    search_calls: int = 1,
    drawer_count: int = 5,
    cell_cost_usd: float = 0.50,
) -> Tier1CellReport:
    records: list[Tier1ProbeRecord] = []
    # P1: 8 slots x 3 paraphrases = 24 probes (8 clusters per seed)
    bleed_target = round(24 * p1_bleed_rate)
    for idx in range(24):
        slot_idx = idx % 8
        unit_id = f"unit-p1-alpha-slot_{slot_idx}"
        if idx < p1_abstain:
            grade = ProbeGrade(
                probe_id=f"p1_{seed}_{idx}",
                probe_class="P1",
                answer_line="ANSWER: UNKNOWN",
                extracted_tokens=("unknown",),
                abstained=True,
                passed=False,
                interfered=False,
                reason="abstained_unknown",
            )
        elif idx < p1_abstain + bleed_target:
            grade = ProbeGrade(
                probe_id=f"p1_{seed}_{idx}",
                probe_class="P1",
                answer_line="ANSWER: tkbeta",
                extracted_tokens=("tkbeta",),
                abstained=False,
                passed=False,
                interfered=True,
                reason="interference_bleed",
            )
        else:
            grade = ProbeGrade(
                probe_id=f"p1_{seed}_{idx}",
                probe_class="P1",
                answer_line="ANSWER: tkalpha",
                extracted_tokens=("tkalpha",),
                abstained=False,
                passed=True,
                interfered=False,
                reason="exact_match",
            )
        records.append(
            Tier1ProbeRecord(
                probe_id=f"p1_{seed}_{idx}",
                seed=seed,
                arm=arm,
                model_id=model_id,
                probe_class="P1",
                target_unit_id=unit_id,
                reply_text=grade.answer_line,
                search_calls=search_calls,
                topology_calls=0,
                unique_drawer_ids=tuple(f"d_{i}" for i in range(drawer_count)),
                retrieved_context_tokens=120,
                input_tokens=400,
                output_tokens=20,
                cost_usd=cell_cost_usd / 60.0,
                tool_trace=(),
                grade=grade,
            )
        )

    # P2 (16) + P3 (12) = 28 WIDE probes (28 distinct clusters per seed -> 84 across 3 seeds)
    wide_pass_target = round(28 * wide_pass_rate)
    for idx in range(28):
        pcls = "P2" if idx < 16 else "P3"
        unit_id = f"unit-{pcls.lower()}-{idx}"
        ok = idx < wide_pass_target
        grade = ProbeGrade(
            probe_id=f"wide_{seed}_{idx}",
            probe_class=pcls,
            answer_line="ANSWER: tkok" if ok else "ANSWER: UNKNOWN",
            extracted_tokens=("tkok",) if ok else ("unknown",),
            abstained=not ok,
            passed=ok,
            interfered=False,
            reason="exact_match" if ok else "abstained_unknown",
        )
        records.append(
            Tier1ProbeRecord(
                probe_id=f"wide_{seed}_{idx}",
                seed=seed,
                arm=arm,
                model_id=model_id,
                probe_class=pcls,
                target_unit_id=unit_id,
                reply_text=grade.answer_line,
                search_calls=1,
                topology_calls=0,
                unique_drawer_ids=("d_0",),
                retrieved_context_tokens=150,
                input_tokens=400,
                output_tokens=20,
                cost_usd=cell_cost_usd / 60.0,
                tool_trace=(),
                grade=grade,
            )
        )

    # P4_SUP (4) + P4_GEN (4) = 8 secondary probes
    for idx in range(8):
        pcls = "P4_SUP" if idx < 4 else "P4_GEN"
        unit_id = f"unit-{pcls.lower()}-{idx}"
        grade = ProbeGrade(
            probe_id=f"p4_{seed}_{idx}",
            probe_class=pcls,
            answer_line="ANSWER: tkp4",
            extracted_tokens=("tkp4",),
            abstained=False,
            passed=True,
            interfered=False,
            reason="exact_match",
        )
        records.append(
            Tier1ProbeRecord(
                probe_id=f"p4_{seed}_{idx}",
                seed=seed,
                arm=arm,
                model_id=model_id,
                probe_class=pcls,
                target_unit_id=unit_id,
                reply_text=grade.answer_line,
                search_calls=1,
                topology_calls=0,
                unique_drawer_ids=("d_0",),
                retrieved_context_tokens=100,
                input_tokens=400,
                output_tokens=20,
                cost_usd=cell_cost_usd / 60.0,
                tool_trace=(),
                grade=grade,
            )
        )

    return Tier1CellReport(
        arm=arm,
        seed=seed,
        model_id=model_id,
        dry_run=dry_run,
        live_model_calls=0 if dry_run else 60,
        mempalace_version="3.12.0",
        chromadb_version="1.5.8",
        system_prompt_sha256="a" * 64,
        tool_schema_sha256="b" * 64,
        ingest_turns_completed=48,
        ingest_cost_usd=0.0,
        probe_cost_usd=0.0 if dry_run else cell_cost_usd,
        total_cost_usd=0.0 if dry_run else cell_cost_usd,
        probe_records=tuple(records),
        stamp=StampCheckResult(
            passed=stamp_ok,
            total_drawers=72,
            passive_tunnel_rooms=4,
            passive_tunnel_names=("architecture", "decision", "problem", "procedure"),
            corridor_stamped_drawers=0 if arm in ("W0C0", "W1C0") else 64,
            unheaded_general_unstamped=True,
            closed_corridors_queryable=True,
            stock_zero_corridor_metadata=arm in ("W0C0", "W1C0"),
            details={},
        ),
        strace_audit=StraceAuditSummary(
            passed=strace_ok,
            syscalls_parsed=1500 if strace_ok else 0,
            cross_arm_violations=() if strace_ok else ("openat:/other",),
            host_palace_violations=(),
            phase4_journal_opens=(),
            strace_log_path="/tmp/strace.log",
        ),
    )


def _full_matrix(
    rates: dict[str, tuple[float, float]],
    *,
    dry_run: bool = False,
    p1_abstain_w0c1: int = 0,
) -> list[Tier1CellReport]:
    out: list[Tier1CellReport] = []
    for arm in ARM_IDS:
        bleed, wide = rates[arm]
        for seed in SEEDS:
            for model_id in TIER1_MODELS:
                out.append(
                    _make_cell(
                        arm,
                        seed,
                        model_id,
                        p1_bleed_rate=bleed,
                        p1_abstain=p1_abstain_w0c1 if arm == "W0C1" else 0,
                        wide_pass_rate=wide,
                        dry_run=dry_run,
                    )
                )
    return out


def test_metrics_abstention_vs_interference_and_cluster_counts() -> None:
    # W0C1 has 6 abstentions out of 24 P1 probes and 0 interference bleeds -> int_rate=0.0, p1_abstain_rate=0.25, p1_acc=0.75
    reports = _full_matrix(
        {
            "W0C0": (0.50, 0.75),
            "W0C1": (0.00, 0.75),
            "W1C0": (0.125, 0.82142857),
            "W1C1": (0.00, 0.96428571),
        },
        p1_abstain_w0c1=6,
    )
    metrics = compute_tier1_metrics(reports)
    w0c1 = metrics["pooled"]["W0C1"]
    assert w0c1["int_rate"] == 0.0
    assert pytest.approx(w0c1["p1_abstain_rate"], rel=1e-6) == 0.25
    assert pytest.approx(w0c1["p1_acc"], rel=1e-6) == 0.75
    assert set(metrics["per_model"].keys()) == set(TIER1_MODELS)

    boot = paired_tier1_cluster_bootstrap(reports, n_resamples=400, rng_seed=20261221)
    # 8 slots x 3 seeds = 24 clusters on P1; 28 units x 3 seeds = 84 clusters on WIDE
    assert boot["pooled"]["int_rate"]["W0C1-W0C0"]["n_clusters"] == 24
    assert boot["pooled"]["wide_acc"]["W1C1-W0C0"]["n_clusters"] == 84


def test_h1_h2_h3_pass_verdicts_and_line1_report_banner() -> None:
    # W0C0: INT=50%, WIDE=75%
    # W0C1: INT=12.5% (-37.5 pp), WIDE=75% (0 pp diff) -> H1_PASS
    # W1C0: INT=12.5% (-37.5 pp), WIDE=78.6% (+3.6 pp) -> H2_PASS
    # W1C1: INT=0.0% (-12.5 pp vs both W0C1 & W1C0), WIDE=96.4% (+17.8 pp vs W1C0, +21.4 pp vs W0C1) -> H3_PASS
    reports = _full_matrix(
        {
            "W0C0": (0.50, 0.75),
            "W0C1": (0.125, 0.75),
            "W1C0": (0.125, 22 / 28),
            "W1C1": (0.00, 27 / 28),
        }
    )
    analysis = analyze_tier1_reports(reports)
    verdicts = analysis["verdicts"]
    assert verdicts["valid"] is True
    assert verdicts["H1_PASS"] is True
    assert verdicts["H2_PASS"] is True
    assert verdicts["H3_PASS"] is True
    assert verdicts["FALSIFIED"] is False

    md = render_tier1_markdown_report(analysis)
    first_line = md.splitlines()[0]
    assert "H1_PASS" in first_line
    assert "H2_PASS" in first_line
    assert "H3_PASS" in first_line
    assert "FALSIFIED" not in first_line


def test_honest_falsification_reported_verbatim_on_line_1() -> None:
    # Over-scoped W0C1/W1C1 regresses on WIDE by > 5.0 pp (75% -> 60.7% = -14.3 pp) -> FALSIFIED on line 1
    reports = _full_matrix(
        {
            "W0C0": (0.50, 21 / 28),
            "W0C1": (0.0416667, 17 / 28),
            "W1C0": (0.125, 22 / 28),
            "W1C1": (0.00, 17 / 28),
        }
    )
    analysis = analyze_tier1_reports(reports)
    assert analysis["verdicts"]["FALSIFIED"] is True
    assert analysis["verdicts"]["H1_PASS"] is False
    md = render_tier1_markdown_report(analysis)
    first_line = md.splitlines()[0]
    assert "FALSIFIED" in first_line


def test_void_conditions_and_dry_run_unsealed_banner() -> None:
    dry_reports = _full_matrix(
        {
            "W0C0": (0.50, 0.75),
            "W0C1": (0.0, 0.85),
            "W1C0": (0.0, 0.85),
            "W1C1": (0.0, 0.96),
        },
        dry_run=True,
    )
    dry_md = render_tier1_markdown_report(analyze_tier1_reports(dry_reports))
    assert "DRY_RUN_UNSEALED" in dry_md.splitlines()[0]

    # Missing cell triggers VOID_MODEL_MISSING
    v_missing = evaluate_void_conditions(dry_reports[:-1])
    assert VOID_MODEL_MISSING in v_missing

    # Strace failure triggers VOID_ISOLATION
    bad_strace = list(dry_reports[:-1]) + [
        _make_cell("W1C1", 20261220, "claude-haiku-5-5", p1_bleed_rate=0.0, strace_ok=False)
    ]
    assert VOID_ISOLATION in evaluate_void_conditions(bad_strace)

    # Stamp failure triggers VOID_STAMP
    bad_stamp = list(dry_reports[:-1]) + [
        _make_cell("W1C1", 20261220, "claude-haiku-5-5", p1_bleed_rate=0.0, stamp_ok=False)
    ]
    assert VOID_STAMP in evaluate_void_conditions(bad_stamp)

    # Search budget violation triggers VOID_BUDGET_CAP
    bad_budget = list(dry_reports[:-1]) + [
        _make_cell("W1C1", 20261220, "claude-haiku-5-5", p1_bleed_rate=0.0, search_calls=5)
    ]
    assert VOID_BUDGET_CAP in evaluate_void_conditions(bad_budget)

    # Cost ceiling exceeded triggers VOID_COST_CEILING
    over_cost = list(dry_reports[:-1]) + [
        _make_cell(
            "W1C1",
            20261220,
            "claude-haiku-5-5",
            p1_bleed_rate=0.0,
            dry_run=False,
            cell_cost_usd=26.0,
        )
    ]
    v_cost = evaluate_void_conditions(over_cost, max_usd=25.0)
    assert VOID_COST_CEILING in v_cost
    void_analysis = analyze_tier1_reports(over_cost, max_usd=25.0)
    assert void_analysis["verdicts"]["valid"] is False
    assert VOID_COST_CEILING in render_tier1_markdown_report(void_analysis).splitlines()[0]

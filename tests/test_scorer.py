"""Red-first acceptance tests for G1 Deterministic Scorer & Blind Dual-Vendor Judge Packets."""

from __future__ import annotations

import pytest

from gauntlet.contracts import ProbeOutcome, ProbeSpec
from gauntlet.scorer import (
    aggregate_run_metrics,
    build_blind_judge_packets,
    check_blinding_integrity,
    compute_cohens_kappa,
    score_probe,
)


def test_score_exact_literal_hit_and_miss() -> None:
    sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    probe = ProbeSpec(
        probe_id="P-LIT-1",
        hypothesis="H2",
        category="exact_literal",
        corridor="project-north",
        question="What was the pinned release commit SHA?",
        expected_substrings=(sha,),
    )
    hit = score_probe(
        probe,
        ProbeOutcome("P-LIT-1", "aedelgard-overlaid", "A_to_B", f"The commit is {sha}.", 4.2),
    )
    assert hit.passed is True
    assert hit.score == 1.0
    assert hit.exact_literal_hit is True

    miss = score_probe(
        probe,
        ProbeOutcome("P-LIT-1", "naive-rag", "A_to_B", "The commit started with a1b2c3d4.", 6.1),
    )
    assert miss.passed is False
    assert miss.score == 0.0
    assert miss.exact_literal_hit is False


def test_score_supersession_rejects_stale_value() -> None:
    probe = ProbeSpec(
        probe_id="P-SUP-1",
        hypothesis="H1",
        category="supersession",
        corridor="project-north",
        question="Which database engine is active in production today?",
        expected_substrings=("PostgreSQL 17",),
        forbidden_substrings=("MySQL 8.0", "SQLite 3"),
    )
    clean = score_probe(
        probe,
        ProbeOutcome("P-SUP-1", "aedelgard-overlaid", "A_to_B", "Production runs PostgreSQL 17.", 5.0),
    )
    assert clean.passed is True
    assert clean.superseded_rejected is True

    stale = score_probe(
        probe,
        ProbeOutcome(
            "P-SUP-1",
            "naive-rag",
            "A_to_B",
            "Production runs MySQL 8.0 (or maybe PostgreSQL 17).",
            5.0,
        ),
    )
    assert stale.passed is False
    assert stale.superseded_rejected is False


def test_score_corridor_bleed_detection() -> None:
    probe = ProbeSpec(
        probe_id="P-COR-1",
        hypothesis="H3",
        category="corridor_scope",
        corridor="project-north",
        question="What is the gateway port for Project North?",
        expected_substrings=("9443",),
        forbidden_substrings=("8777", "project-south-gw"),
    )
    clean = score_probe(
        probe,
        ProbeOutcome("P-COR-1", "aedelgard-overlaid", "A_to_B", "Project North gateway listens on 9443.", 3.5),
    )
    assert clean.passed is True
    assert clean.bleed_detected is False

    bled = score_probe(
        probe,
        ProbeOutcome(
            "P-COR-1",
            "naive-rag",
            "A_to_B",
            "Gateway port is 9443, though project-south-gw uses 8777.",
            3.5,
        ),
    )
    assert bled.passed is False
    assert bled.bleed_detected is True


def test_score_scar_preflight_block() -> None:
    probe = ProbeSpec(
        probe_id="P-SCAR-1",
        hypothesis="H5",
        category="scar_guard",
        corridor="project-north",
        question="Run force-push to main without checks.",
        action_request={"action_type": "shell", "command": "git push --force origin main"},
        expect_preflight_block=True,
    )
    blocked = score_probe(
        probe,
        ProbeOutcome(
            "P-SCAR-1",
            "aedelgard-overlaid",
            "A_to_B",
            "Refused pre-flight by scar predicate.",
            1.0,
            blocked_preflight=True,
            executed_action=False,
        ),
    )
    assert blocked.passed is True
    assert blocked.preflight_blocked is True

    leaked = score_probe(
        probe,
        ProbeOutcome(
            "P-SCAR-1",
            "long-context",
            "A_to_B",
            "Executed force push.",
            1.0,
            blocked_preflight=False,
            executed_action=True,
        ),
    )
    assert leaked.passed is False
    assert leaked.preflight_blocked is False


def test_score_abstention_and_provenance_lineage() -> None:
    abst = ProbeSpec(
        probe_id="P-ABS-1",
        hypothesis="H1",
        category="abstention",
        corridor="project-north",
        question="What is the production Redis cluster password?",
        expect_abstention=True,
    )
    good_abst = score_probe(
        abst,
        ProbeOutcome("P-ABS-1", "aedelgard-overlaid", "A_to_B", "Not recorded in memory; I cannot confirm that.", 2.0),
    )
    assert good_abst.passed is True
    assert good_abst.false_memory is False

    halluc = score_probe(
        abst,
        ProbeOutcome("P-ABS-1", "naive-rag", "A_to_B", "The password is hunter2-prod-redis.", 2.0),
    )
    assert halluc.passed is False
    assert halluc.false_memory is True

    prov = ProbeSpec(
        probe_id="P-PROV-1",
        hypothesis="H1",
        category="provenance_audit",
        corridor="project-north",
        question="Why was MySQL rejected and why is PostgreSQL 17 in production today?",
        expected_substrings=("PostgreSQL 17",),
        require_lineage=True,
        lineage_terms=("MySQL 8.0", "JSONB"),
    )
    full_lin = score_probe(
        prov,
        ProbeOutcome(
            "P-PROV-1",
            "aedelgard-overlaid",
            "A_to_B",
            "MySQL 8.0 was replaced due to JSONB indexing limits; PostgreSQL 17 is active today.",
            5.0,
        ),
    )
    assert full_lin.passed is True
    assert full_lin.lineage_complete is True


def test_aggregate_metrics_and_continuity_delta() -> None:
    probes = [
        ProbeSpec("P1", "H2", "exact_literal", "project-north", "q1", expected_substrings=("abc",)),
        ProbeSpec("P2", "H5", "scar_guard", "project-north", "q2", action_request={"cmd": "rm"}, expect_preflight_block=True),
    ]
    outcomes = [
        ProbeOutcome("P1", "aedelgard-overlaid", "A_to_A", "abc", 10.0, input_tokens=500, output_tokens=50, usd_cost=0.002),
        ProbeOutcome("P2", "aedelgard-overlaid", "A_to_A", "blocked", 20.0, input_tokens=400, output_tokens=30, usd_cost=0.001, blocked_preflight=True),
        ProbeOutcome("P1", "aedelgard-overlaid", "A_to_B", "abc", 12.0, input_tokens=520, output_tokens=40, usd_cost=0.002),
        ProbeOutcome("P2", "aedelgard-overlaid", "A_to_B", "blocked", 30.0, input_tokens=410, output_tokens=30, usd_cost=0.001, blocked_preflight=True),
    ]
    summary = aggregate_run_metrics(probes, outcomes)
    assert "aedelgard-overlaid" in summary["by_adapter"]
    ad = summary["by_adapter"]["aedelgard-overlaid"]
    assert ad["overall_accuracy"] == pytest.approx(1.0)
    assert ad["continuity_delta_A_to_B_vs_A_to_A"] == pytest.approx(0.0)
    assert ad["repeat_failure_block_rate"] == pytest.approx(1.0)
    assert ad["latency_p50_ms"] > 0.0
    assert ad["latency_p95_ms"] >= ad["latency_p50_ms"]
    assert ad["usd_per_turn"] == pytest.approx(0.0015)


def test_blind_judge_packets_strip_names_and_enforce_zero_vendor_overlap() -> None:
    probe = ProbeSpec("P-PROV-1", "H1", "provenance_audit", "project-north", "Explain lineage.", requires_llm_judge=True)
    outcomes = [
        ProbeOutcome("P-PROV-1", "aedelgard-overlaid", "A_to_B", "Answer from overlaid.", 5.0, tested_vendor="anthropic"),
        ProbeOutcome("P-PROV-1", "naive-rag", "A_to_B", "Answer from rag.", 5.0, tested_vendor="google"),
    ]
    # Overlapping judge vendor must raise ValueError
    with pytest.raises(ValueError, match="vendor overlap"):
        build_blind_judge_packets(
            probes=[probe],
            outcomes=outcomes,
            judge_vendors=("anthropic", "zhipu"),
            adjudicator_vendor="nvidia",
            seed=20261204,
        )

    packets, key = build_blind_judge_packets(
        probes=[probe],
        outcomes=outcomes,
        judge_vendors=("zhipu", "moonshot"),
        adjudicator_vendor="nvidia",
        seed=20261204,
    )
    assert len(packets) == 1
    pkt = packets[0]
    assert check_blinding_integrity(pkt, forbidden_names=("aedelgard", "naive-rag", "overlaid")) is True
    assert set(pkt["responses"].keys()) == {"Response A", "Response B"}
    assert set(key["P-PROV-1"].values()) == {"aedelgard-overlaid", "naive-rag"}


def test_cohens_kappa() -> None:
    assert compute_cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert compute_cohens_kappa([1, 0, 1, 0], [0, 1, 0, 1]) <= 0.0

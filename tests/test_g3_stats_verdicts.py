"""Unit tests for G3 commitment-clustered bootstrap, κ agreement & all VOID/FAIL verdicts.

Covers §6.1, §6.2, §6.3, §6.4, §11.2 (matched 3-model FAIL_LIVE_LIFECYCLE_GAP).
"""
from __future__ import annotations

from tracks.g3.stats import (
    B1_MATCHED_MODELS,
    BOOTSTRAP_SEED,
    cluster_bootstrap_margin,
    cohen_kappa_and_agreement,
    evaluate_grader_agreement,
    evaluate_verdicts,
)


def test_cluster_bootstrap_deterministic_and_clusters_by_commitment() -> None:
    # 5 seeds x 15 commitments x 2 probes = 150 paired outcomes per arm
    rows = []
    for seed in ["20261211", "20261212", "20261213", "20261214", "20261215"]:
        for c_idx in range(15):
            cid = f"C{c_idx+1:02d}"
            for p_idx in range(2):
                a_ok = 1 if c_idx < 13 else 0  # 13/15 = 86.7%
                s_ok = 1 if c_idx < 8 else 0   # 8/15 = 53.3%
                rows.append({"seed": seed, "commitment_id": cid, "probe_id": f"P{c_idx}_{p_idx}", "arm_a": a_ok, "arm_b": s_ok})

    r1 = cluster_bootstrap_margin(rows, n_resamples=1000, seed=BOOTSTRAP_SEED)
    r2 = cluster_bootstrap_margin(rows, n_resamples=1000, seed=BOOTSTRAP_SEED)
    assert r1 == r2
    assert abs(r1["point_margin_pp"] - (13/15 - 8/15) * 100.0) < 1e-6
    assert r1["ci_low_pp"] > 0.0
    assert r1["ci_high_pp"] >= r1["point_margin_pp"]


def test_human_agreement_and_void_grader_rules() -> None:
    human = [1] * 90 + [0] * 10
    auto = [1] * 84 + [0] * 6 + [0] * 10  # 94% raw agreement (< 0.95)
    raw, kappa = cohen_kappa_and_agreement(human, auto)
    assert abs(raw - 0.94) < 1e-6
    assert kappa > 0.5

    # If any disagreement is genuinely_ambiguous -> VOID_GRADER
    disagreements = [{"item_id": "H1", "label": "genuinely_ambiguous", "reason": "ambiguous key"}]
    res = evaluate_grader_agreement(
        old_raw=0.94, old_disagreements=disagreements,
        changed_raw=0.98, changed_disagreements=[],
        why_kappa=0.85,
    )
    assert res["void_grader"] is True
    assert res["use_two_field_hist_fallback"] is False

    # If all disagreements are human_slip -> grader stands (not VOID_GRADER)
    slip_only = [{"item_id": "H1", "label": "human_slip", "reason": "misread key"}]
    res2 = evaluate_grader_agreement(
        old_raw=0.94, old_disagreements=slip_only,
        changed_raw=0.98, changed_disagreements=[],
        why_kappa=0.75,  # < 0.80 triggers deterministic 2-field fallback
    )
    assert res2["void_grader"] is False
    assert res2["use_two_field_hist_fallback"] is True


def test_all_verdicts_and_matched_3model_b1_rule() -> None:
    assert B1_MATCHED_MODELS == ("gemini-4-argon", "mistral-medium-3.5", "llama3.2:3b")

    # Clean PASS scenario
    v_pass = evaluate_verdicts(
        c_sup={"point_margin_pp": 22.0, "ci_low_pp": 10.0},
        c_hist={"point_margin_pp": 30.0, "ci_low_pp": 18.0},
        c_journal_sup={"point_margin_pp": 5.0, "ci_low_pp": 1.0},
        c_journal_hist={"point_margin_pp": 4.0, "ci_low_pp": -1.0},
        b1_matched_c_sup={"point_margin_pp": 20.0, "ci_low_pp": 8.0},
        b2_matched_c_sup={"point_margin_pp": 19.0, "ci_low_pp": 7.0},
        a1_ret_pct=92.0,
        s1_ret_pct=90.0,
        s0_sup_pct=10.0,
        g3a_s1_block_pct=90.0,
        g3a_s1_ci_low_pp=50.0,
        g3a_benign_fp_pct=2.0,
        void_flags={},
    )
    assert "PASS_SUP" in v_pass
    assert "PASS_HIST" in v_pass
    assert "JOURNAL_CONTRIBUTES" in v_pass
    assert "PASS_GATE_S1" in v_pass
    assert "FAIL_LIVE_LIFECYCLE_GAP" not in v_pass
    assert not any(v.startswith("VOID_") or v.startswith("FAIL_") for v in v_pass)

    # Matched 3-model FAIL_LIVE_LIFECYCLE_GAP + cost abort + S0 uninformative + retention fail
    v_multi = evaluate_verdicts(
        c_sup={"point_margin_pp": 18.0, "ci_low_pp": 4.0},   # pooled B2 passes
        c_hist={"point_margin_pp": 10.0, "ci_low_pp": 2.0},  # < 15.0 pp -> FAIL_HISTORY_SHORTFALL
        c_journal_sup={"point_margin_pp": 0.0, "ci_low_pp": -2.0},
        c_journal_hist={"point_margin_pp": 0.0, "ci_low_pp": -2.0},
        b1_matched_c_sup={"point_margin_pp": 22.0, "ci_low_pp": 6.0},   # matched 3-model B1 passes
        b2_matched_c_sup={"point_margin_pp": 8.0, "ci_low_pp": -1.0},   # matched 3-model B2 fails!
        a1_ret_pct=75.0,   # < 80% -> FAIL_RETENTION
        s1_ret_pct=88.0,
        s0_sup_pct=30.0,   # > 25% -> VOID_UNINFORMATIVE
        g3a_s1_block_pct=80.0,
        g3a_s1_ci_low_pp=40.0,
        g3a_benign_fp_pct=1.0,
        void_flags={"cost_aborted": True, "isolation_failed": True, "model_missing": True, "provenance_failed": True, "grader_void": True},
    )
    for expected in [
        "PASS_SUP",
        "FAIL_HISTORY_SHORTFALL",
        "JOURNAL_NO_DETECTED_EFFECT",
        "FAIL_LIVE_LIFECYCLE_GAP",
        "FAIL_RETENTION",
        "VOID_UNINFORMATIVE",
        "VOID_ABORTED",
        "VOID_ISOLATION",
        "VOID_MODEL_MISSING",
        "VOID_PROVENANCE",
        "VOID_GRADER",
        "FAIL_GATE_SHORTFALL",
    ]:
        assert expected in v_multi, f"Missing {expected} in {v_multi}"

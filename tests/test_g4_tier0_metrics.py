"""Protected acceptance tests for G4 Tier 0 orchestrator, bootstrap statistics & gate (`tracks/g4/tier0.py`)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tracks.g4.contracts import (
    ARM_IDS,
    BOOTSTRAP_SEED,
    CHROMADB_PIN,
    MEMPALACE_PIN,
    PAIRWISE_CONTRASTS,
    SEEDS,
    ArmCellReport,
    IngestionTurn,
    ProbeRetrievalResult,
    ProbeSpec,
    SeedCorpus,
    StampCheckResult,
    StraceAuditSummary,
)


def _synthetic_cell(
    arm: str,
    seed: int,
    *,
    p1_bleed: float,
    wide_hit: float,
    passive_tunnels: int = 4,
    strace_ok: bool = True,
) -> ArmCellReport:
    """Build a synthetic 60-probe ArmCellReport (24 P1, 16 P2, 12 P3, 4 P4_SUP, 4 P4_GEN)."""
    probes: list[ProbeRetrievalResult] = []

    # 8 P1 slots x 3 paraphrases = 24 P1 probes (8 clusters per seed -> 24 clusters across 3 seeds)
    for slot_idx in range(8):
        bleed = (slot_idx / 8.0) < p1_bleed
        for para in range(3):
            pid = f"s{seed}_p1_{slot_idx}_{para}"
            probes.append(
                ProbeRetrievalResult(
                    probe_id=pid,
                    seed=seed,
                    arm=arm,
                    probe_class="P1",
                    target_unit_id=f"p1_slot_{slot_idx}",
                    search_calls=1,
                    unique_drawer_ids=(f"d_{pid}_1", f"d_{pid}_2"),
                    retrieved_texts=("tok_expected", "tok_interf" if bleed else "tok_clean"),
                    expected_hit=True,
                    interference_hit=bleed,
                    top1_expected_hit=not bleed,
                )
            )

    # 16 P2 + 12 P3 = 28 WIDE probes (28 clusters per seed -> 84 clusters across 3 seeds)
    for idx in range(28):
        pcls = "P2" if idx < 16 else "P3"
        hit = (idx / 28.0) < wide_hit
        pid = f"s{seed}_{pcls.lower()}_{idx}"
        probes.append(
            ProbeRetrievalResult(
                probe_id=pid,
                seed=seed,
                arm=arm,
                probe_class=pcls,
                target_unit_id=f"{pcls.lower()}_unit_{idx}",
                search_calls=2,
                unique_drawer_ids=(f"d_{pid}_1", f"d_{pid}_2", f"d_{pid}_3"),
                retrieved_texts=("tok_wide",) if hit else ("tok_miss",),
                expected_hit=hit,
                interference_hit=False,
                top1_expected_hit=hit,
            )
        )

    # 4 P4_SUP + 4 P4_GEN = 8 diagnostic probes
    for idx in range(4):
        probes.append(
            ProbeRetrievalResult(
                probe_id=f"s{seed}_p4sup_{idx}",
                seed=seed,
                arm=arm,
                probe_class="P4_SUP",
                target_unit_id=f"p4_sup_{idx // 2}",
                search_calls=1,
                unique_drawer_ids=(f"d_sup_{idx}",),
                retrieved_texts=("tok_sup",),
                expected_hit=True,
                interference_hit=False,
                top1_expected_hit=True,
            )
        )
    for idx in range(4):
        probes.append(
            ProbeRetrievalResult(
                probe_id=f"s{seed}_p4gen_{idx}",
                seed=seed,
                arm=arm,
                probe_class="P4_GEN",
                target_unit_id=f"p4_gen_{idx}",
                search_calls=1,
                unique_drawer_ids=(f"d_gen_{idx}",),
                retrieved_texts=("tok_gen",),
                expected_hit=True,
                interference_hit=False,
                top1_expected_hit=True,
            )
        )

    is_stock = arm in ("W0C0", "W1C0")
    is_where = arm in ("W1C0", "W1C1")
    stamp = StampCheckResult(
        passed=(not is_where or passive_tunnels >= 3),
        total_drawers=54,
        passive_tunnel_rooms=passive_tunnels if is_where else 0,
        passive_tunnel_names=("architecture", "decision", "problem", "procedure")[:passive_tunnels]
        if is_where
        else (),
        corridor_stamped_drawers=0 if is_stock else 46,
        unheaded_general_unstamped=True,
        closed_corridors_queryable=True,
        stock_zero_corridor_metadata=is_stock,
        details={},
    )
    strace = StraceAuditSummary(
        passed=strace_ok,
        syscalls_parsed=420 if strace_ok else 0,
        cross_arm_violations=() if strace_ok else ("cross_arm_leak",),
        host_palace_violations=(),
        phase4_journal_opens=(),
        strace_log_path=f"/tmp/{arm}_{seed}.strace",
    )
    return ArmCellReport(
        arm=arm,
        seed=seed,
        mempalace_version=MEMPALACE_PIN,
        chromadb_version=CHROMADB_PIN,
        probe_results=tuple(probes),
        stamp=stamp,
        strace_audit=strace,
    )


def _synthetic_full_matrix() -> list[ArmCellReport]:
    profiles = {
        "W0C0": {"p1_bleed": 0.75, "wide_hit": 0.50},
        "W0C1": {"p1_bleed": 0.00, "wide_hit": 0.75},
        "W1C0": {"p1_bleed": 0.00, "wide_hit": 0.86},
        "W1C1": {"p1_bleed": 0.00, "wide_hit": 1.00},
    }
    out: list[ArmCellReport] = []
    for seed in SEEDS:
        for arm in ARM_IDS:
            out.append(_synthetic_cell(arm, seed, **profiles[arm]))
    return out


def test_compute_arm_metrics_and_paired_cluster_bootstrap_determinism() -> None:
    from tracks.g4.tier0 import compute_arm_metrics, paired_cluster_bootstrap

    reports = _synthetic_full_matrix()
    metrics = compute_arm_metrics(reports)

    assert set(metrics.keys()) == set(ARM_IDS)
    assert metrics["W0C0"]["int_at_k"] == pytest.approx(0.75)
    assert metrics["W0C1"]["int_at_k"] == pytest.approx(0.0)
    assert metrics["W1C0"]["int_at_k"] == pytest.approx(0.0)
    assert metrics["W1C1"]["int_at_k"] == pytest.approx(0.0)
    assert metrics["W1C1"]["wide_at_k"] == pytest.approx(1.0)
    assert metrics["W0C0"]["wide_at_k"] == pytest.approx(0.50)
    assert metrics["W1C1"]["sup_acc_at_k"] == pytest.approx(1.0)
    assert metrics["W1C1"]["gen_acc_at_k"] == pytest.approx(1.0)
    assert metrics["W1C1"]["stamp_pass_rate"] == pytest.approx(1.0)
    assert metrics["W1C1"]["strace_pass_rate"] == pytest.approx(1.0)

    b1 = paired_cluster_bootstrap(reports, n_resamples=2000, rng_seed=BOOTSTRAP_SEED)
    b2 = paired_cluster_bootstrap(reports, n_resamples=2000, rng_seed=BOOTSTRAP_SEED)
    assert b1 == b2, "Frozen RNG seed must yield deterministic bootstrap CIs"

    want_keys = {f"{a}-{b}" for a, b in PAIRWISE_CONTRASTS}
    assert set(b1["int_at_k"].keys()) == want_keys
    assert set(b1["wide_at_k"].keys()) == want_keys

    # Cluster counts per PREREGISTRATION_G4_v1_0.md §5.2: 24 in P1, 84 across P2+P3
    c_int = b1["int_at_k"]["W0C1-W0C0"]
    assert c_int["n_clusters"] == 24
    assert c_int["point_diff"] == pytest.approx(-0.75)
    assert c_int["ci95_high"] < -0.40

    c_wide = b1["wide_at_k"]["W1C1-W0C0"]
    assert c_wide["n_clusters"] == 84
    assert c_wide["point_diff"] == pytest.approx(0.50)
    assert c_wide["ci95_low"] > 0.25


def test_evaluate_tier0_gate_catches_tunnel_and_strace_failures() -> None:
    from tracks.g4.tier0 import evaluate_tier0_gate

    clean = _synthetic_full_matrix()
    g_ok = evaluate_tier0_gate(clean)
    assert g_ok["tier0_gate_passed"] is True
    assert g_ok["reasons"] == []

    # Fail when W1C0 has < 3 passive tunnels
    degenerate = [
        _synthetic_cell("W1C0", SEEDS[0], p1_bleed=0.0, wide_hit=0.8, passive_tunnels=2)
        if (r.arm == "W1C0" and r.seed == SEEDS[0])
        else r
        for r in clean
    ]
    g_deg = evaluate_tier0_gate(degenerate)
    assert g_deg["tier0_gate_passed"] is False
    assert g_deg["passive_tunnels_verified"] is False
    assert len(g_deg["reasons"]) >= 1

    # Fail when any cell strace audit fails
    bad_strace = [
        _synthetic_cell("W0C1", SEEDS[1], p1_bleed=0.0, wide_hit=0.8, strace_ok=False)
        if (r.arm == "W0C1" and r.seed == SEEDS[1])
        else r
        for r in clean
    ]
    g_str = evaluate_tier0_gate(bad_strace)
    assert g_str["tier0_gate_passed"] is False
    assert g_str["all_strace_passed"] is False


def test_run_tier0_suite_and_cli_write_verified_sha256_manifest(tmp_path: Path) -> None:
    from tracks.g4.tier0 import main, run_tier0_suite

    def fake_corpus(seed: int) -> SeedCorpus:
        return SeedCorpus(
            seed=seed,
            turns=(
                IngestionTurn(
                    turn_id="t1",
                    phase=1,
                    kind="switch_project",
                    project="alpha",
                    room=None,
                    slot=None,
                    user_text="Switch to Project Alpha operational session.",
                    assistant_text="Switched to Project Alpha operational session.",
                ),
            ),
            probes=(
                ProbeSpec(
                    probe_id="p1",
                    seed=seed,
                    probe_class="P1",
                    target_unit_id="p1_slot_0",
                    active_project="alpha",
                    target_projects=("alpha",),
                    room="architecture",
                    slot="primary_region",
                    query="What is primary_region?",
                    expected_tokens=("tok_a",),
                    interfering_tokens=("tok_b",),
                ),
            ),
            active_slot_tokens={"alpha": {"primary_region": "tok_a"}},
            stale_alpha_tokens={},
            general_tokens={},
        )

    matrix = {(r.arm, r.seed): r for r in _synthetic_full_matrix()}

    def fake_runner(arm: str, corpus: SeedCorpus, work_root: Path, **kwargs) -> ArmCellReport:
        Path(work_root).mkdir(parents=True, exist_ok=True)
        return matrix[(arm, corpus.seed)]

    out_dir = tmp_path / "tier0_out"
    summary = run_tier0_suite(
        output_dir=out_dir,
        seeds=SEEDS,
        arms=ARM_IDS,
        use_strace=True,
        corpus_fn=fake_corpus,
        cell_runner_fn=fake_runner,
    )
    assert summary["gate"]["tier0_gate_passed"] is True

    report_path = out_dir / "tier0_report.json"
    manifest_path = out_dir / "manifest.json"
    assert report_path.is_file()
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "files" in manifest and len(manifest["files"]) >= 1 + len(SEEDS) + len(SEEDS) * len(ARM_IDS)
    for rel_path, expected_sha in manifest["files"].items():
        fp = out_dir / rel_path
        assert fp.is_file(), f"Manifest references missing file {rel_path}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch on {rel_path}"

    # Verify CLI entrypoint works with --dry-synthetic or custom hooks / help
    rc_help = 0
    try:
        main(["--help"])
    except SystemExit as exc:
        rc_help = int(exc.code or 0)
    assert rc_help == 0

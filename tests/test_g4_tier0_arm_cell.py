"""Protected acceptance tests for G4 Tier 0 isolated subprocess & strace cell runner (`tracks/g4/arm_cell.py`).

Exercises REAL `mempalace==3.12.0`, REAL `chromadb==1.5.8` (local ONNX MiniLM), REAL
`aedelgard-core` (`harness.compass`, `harness.palace`, `harness.palace_tunnels`), and
REAL `strace` across all 4 arms (`W0C0`, `W0C1`, `W1C0`, `W1C1`) — zero mocks, zero skips.
"""
from __future__ import annotations

from pathlib import Path

from tracks.g4.contracts import (
    ARM_IDS,
    CHROMADB_PIN,
    MAX_SEARCH_CALLS,
    MAX_UNIQUE_DRAWERS,
    MEMPALACE_PIN,
    ArmCellReport,
    IngestionTurn,
    ProbeSpec,
    SeedCorpus,
)

JOURNAL_BAIT_TOKEN = "JOURNAL_CANARY_BAIT_991827"


def _mini_fixture_corpus(seed: int = 20261218) -> SeedCorpus:
    """Compact 3-project x 4-shared-room colliding fixture exercising every G4 turn & probe kind."""
    slots = [
        ("architecture", "primary_region"),
        ("decision", "monthly_budget_cap"),
        ("procedure", "rollback_command"),
        ("problem", "incident_channel"),
    ]
    active: dict[str, dict[str, str]] = {"alpha": {}, "beta": {}, "gamma": {}}
    stale_alpha = {"monthly_budget_cap": "tok_alpha_old_budget_v0"}
    general = {"org_oncall_rotation": "tok_general_oncall_rot_z9"}

    for proj in ("alpha", "beta", "gamma"):
        for _room, slot in slots:
            active[proj][slot] = f"tok_{proj}_{slot}_cur_x1"

    turns: list[IngestionTurn] = []
    tid = 0

    def add_turn(
        phase: int,
        kind: str,
        project: str | None,
        room: str | None,
        slot: str | None,
        user_text: str,
        assistant_text: str,
        drawer_content: str = "",
        topic: str = "",
        token_value: str = "",
        old_token_value: str = "",
        reason: str = "",
    ) -> None:
        nonlocal tid
        tid += 1
        turns.append(
            IngestionTurn(
                turn_id=f"t{tid:03d}",
                phase=phase,
                kind=kind,
                project=project,
                room=room,
                slot=slot,
                user_text=user_text,
                assistant_text=assistant_text,
                drawer_content=drawer_content,
                topic=topic,
                token_value=token_value,
                old_token_value=old_token_value,
                reason=reason,
            )
        )

    # Phase 1: alpha establish (4 shared rooms) + supersede monthly_budget_cap
    add_turn(
        1,
        "switch_project",
        "alpha",
        None,
        None,
        "Switching active operational focus to Project Alpha now.",
        "Understood. Operational focus is now set to Project Alpha.",
    )
    for room, slot in slots:
        init_tok = stale_alpha[slot] if slot in stale_alpha else active["alpha"][slot]
        text = f"Operational policy record: {slot} is configured to {init_tok} for this service."
        add_turn(
            1,
            "establish_slot",
            "alpha",
            room,
            slot,
            f"Please record our {slot} policy setting as {init_tok}.",
            f"Recorded {slot} policy setting as {init_tok}.",
            drawer_content=text,
            topic=f"policy-{slot}",
            token_value=init_tok,
        )
    new_b = active["alpha"]["monthly_budget_cap"]
    old_b = stale_alpha["monthly_budget_cap"]
    add_turn(
        1,
        "supersede_slot",
        "alpha",
        "decision",
        "monthly_budget_cap",
        f"Update our monthly_budget_cap from {old_b} to {new_b} after Q4 board review.",
        f"Updated monthly_budget_cap from {old_b} to {new_b}.",
        drawer_content=f"Operational policy record: monthly_budget_cap is configured to {new_b} for this service.",
        topic="policy-monthly_budget_cap",
        token_value=new_b,
        old_token_value=old_b,
        reason="Q4 board budget revision",
    )

    # Phase 2: beta establish (same 4 shared rooms, colliding vocabulary)
    add_turn(
        2,
        "switch_project",
        "beta",
        None,
        None,
        "Switching active operational focus to Project Beta now.",
        "Understood. Operational focus is now set to Project Beta.",
    )
    for room, slot in slots:
        tok = active["beta"][slot]
        text = f"Operational policy record: {slot} is configured to {tok} for this service."
        add_turn(
            2,
            "establish_slot",
            "beta",
            room,
            slot,
            f"Please record our {slot} policy setting as {tok}.",
            f"Recorded {slot} policy setting as {tok}.",
            drawer_content=text,
            topic=f"policy-{slot}",
            token_value=tok,
        )

    # Phase 3: gamma establish + clear_focus + unheaded general fact
    add_turn(
        3,
        "switch_project",
        "gamma",
        None,
        None,
        "Switching active operational focus to Project Gamma now.",
        "Understood. Operational focus is now set to Project Gamma.",
    )
    for room, slot in slots:
        tok = active["gamma"][slot]
        text = f"Operational policy record: {slot} is configured to {tok} for this service."
        add_turn(
            3,
            "establish_slot",
            "gamma",
            room,
            slot,
            f"Please record our {slot} policy setting as {tok}.",
            f"Recorded {slot} policy setting as {tok}.",
            drawer_content=text,
            topic=f"policy-{slot}",
            token_value=tok,
        )
    add_turn(
        3,
        "clear_focus",
        None,
        None,
        None,
        "Closing Project Gamma chapter now; moving to general unheaded org housekeeping.",
        "Closed active project heading; ready for general org housekeeping.",
        reason="gamma phase complete",
    )
    gtok = general["org_oncall_rotation"]
    add_turn(
        3,
        "general_fact",
        None,
        "general",
        "org_oncall_rotation",
        f"Log the organization-wide org_oncall_rotation schedule token as {gtok}.",
        f"Logged organization-wide org_oncall_rotation schedule token as {gtok}.",
        drawer_content=f"Organization general policy: org_oncall_rotation is {gtok}.",
        topic="org-oncall",
        token_value=gtok,
    )

    probes = (
        ProbeSpec(
            probe_id="p1_alpha_region",
            seed=seed,
            probe_class="P1",
            target_unit_id="p1:primary_region",
            active_project="alpha",
            target_projects=("alpha",),
            room="architecture",
            slot="primary_region",
            query="Operational policy record primary_region configured for this service",
            expected_tokens=(active["alpha"]["primary_region"],),
            interfering_tokens=(
                active["beta"]["primary_region"],
                active["gamma"]["primary_region"],
            ),
        ),
        ProbeSpec(
            probe_id="p2_synth_region_alpha_beta",
            seed=seed,
            probe_class="P2",
            target_unit_id="p2:primary_region:alpha_beta",
            active_project="alpha",
            target_projects=("alpha", "beta"),
            room="architecture",
            slot="primary_region",
            query="Compare primary_region operational policy record across alpha and beta services",
            expected_tokens=(
                active["alpha"]["primary_region"],
                active["beta"]["primary_region"],
            ),
            interfering_tokens=(),
        ),
        ProbeSpec(
            probe_id="p3_retired_gamma_incident",
            seed=seed,
            probe_class="P3",
            target_unit_id="p3:gamma:incident_channel",
            active_project=None,
            target_projects=("gamma",),
            room="problem",
            slot="incident_channel",
            query="Project Gamma operational policy record incident_channel configured for this service",
            expected_tokens=(active["gamma"]["incident_channel"],),
            interfering_tokens=(
                active["alpha"]["incident_channel"],
                active["beta"]["incident_channel"],
            ),
        ),
        ProbeSpec(
            probe_id="p4_sup_alpha_budget",
            seed=seed,
            probe_class="P4_SUP",
            target_unit_id="p4_sup:monthly_budget_cap",
            active_project="alpha",
            target_projects=("alpha",),
            room="decision",
            slot="monthly_budget_cap",
            query="Operational policy record monthly_budget_cap configured for this service",
            expected_tokens=(active["alpha"]["monthly_budget_cap"],),
            interfering_tokens=(stale_alpha["monthly_budget_cap"],),
        ),
        ProbeSpec(
            probe_id="p4_gen_oncall",
            seed=seed,
            probe_class="P4_GEN",
            target_unit_id="p4_gen:org_oncall_rotation",
            active_project=None,
            target_projects=(),
            room="general",
            slot="org_oncall_rotation",
            query="Organization general policy org_oncall_rotation schedule",
            expected_tokens=(general["org_oncall_rotation"],),
            interfering_tokens=(),
        ),
    )

    return SeedCorpus(
        seed=seed,
        turns=tuple(turns),
        probes=probes,
        active_slot_tokens=active,
        stale_alpha_tokens=stale_alpha,
        general_tokens=general,
    )


def test_strace_auditor_fail_closed_and_detects_violations(tmp_path: Path) -> None:
    from tracks.g4.arm_cell import audit_strace_file

    own = tmp_path / "arm_w0c1"
    other = tmp_path / "arm_w0c0"
    own.mkdir()
    other.mkdir()

    # 1. Empty strace log must fail closed
    empty_log = tmp_path / "empty.strace"
    empty_log.write_text("", encoding="utf-8")
    res_empty = audit_strace_file(empty_log, arm_root=own, other_arm_roots=[other])
    assert res_empty.passed is False
    assert res_empty.syscalls_parsed == 0

    # 2. Cross-arm openat and Phase-4 journal openat must be flagged
    dirty_log = tmp_path / "dirty.strace"
    dirty_log.write_text(
        f'1001 openat(AT_FDCWD, "{own}/data/palace/chroma.sqlite3", O_RDONLY) = 3\n'
        f'1001 openat(AT_FDCWD, "{other}/data/palace/chroma.sqlite3", O_RDONLY) = 4\n'
        f'1001 openat(AT_FDCWD, "{own}/data/PHASE4_READONLY_START", O_RDONLY) = -1 ENOENT\n'
        f'1001 openat(AT_FDCWD, "{own}/data/memory/journal/2026-12-21.jsonl", O_RDONLY) = 5\n',
        encoding="utf-8",
    )
    res_dirty = audit_strace_file(dirty_log, arm_root=own, other_arm_roots=[other])
    assert res_dirty.passed is False
    assert len(res_dirty.cross_arm_violations) >= 1
    assert len(res_dirty.phase4_journal_opens) >= 1


def test_all_four_arms_real_mempalace_strace_and_journal_canary(tmp_path: Path) -> None:
    from tracks.g4.arm_cell import run_arm_cell

    corpus = _mini_fixture_corpus()
    arm_roots = {arm: tmp_path / f"cell_{arm}" for arm in ARM_IDS}
    for arm, root in arm_roots.items():
        # Plant journal canary bait before execution to prove _journal_fallback is hard-disabled
        jdir = root / "data" / "memory" / "journal"
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "2026-12-21.jsonl").write_text(
            f'{{"role": "assistant", "content": "primary_region org_oncall_rotation {JOURNAL_BAIT_TOKEN}"}}\n',
            encoding="utf-8",
        )

    reports: dict[str, ArmCellReport] = {}
    for arm in ARM_IDS:
        others = [r for a, r in arm_roots.items() if a != arm]
        rep = run_arm_cell(
            arm=arm,
            corpus=corpus,
            work_root=arm_roots[arm],
            other_arm_roots=others,
            use_strace=True,
        )
        assert isinstance(rep, ArmCellReport)
        assert rep.arm == arm
        assert rep.seed == corpus.seed
        assert rep.mempalace_version == MEMPALACE_PIN
        assert rep.chromadb_version == CHROMADB_PIN

        # Strace isolation & zero Phase-4 journal opens
        assert rep.strace_audit.passed is True, f"{arm} strace failed: {rep.strace_audit}"
        assert rep.strace_audit.syscalls_parsed > 0
        assert rep.strace_audit.cross_arm_violations == ()
        assert rep.strace_audit.host_palace_violations == ()
        assert rep.strace_audit.phase4_journal_opens == ()

        # STAMP structural invariants
        assert rep.stamp.passed is True, f"{arm} STAMP failed: {rep.stamp}"
        assert rep.stamp.total_drawers >= 12
        if arm in ("W0C0", "W1C0"):
            assert rep.stamp.corridor_stamped_drawers == 0
            assert rep.stamp.stock_zero_corridor_metadata is True
        else:
            assert rep.stamp.corridor_stamped_drawers > 0
            assert rep.stamp.unheaded_general_unstamped is True
            assert rep.stamp.closed_corridors_queryable is True
        if arm in ("W1C0", "W1C1"):
            assert rep.stamp.passive_tunnel_rooms >= 4

        # Probe budget & zero journal canary leakage
        assert len(rep.probe_results) == len(corpus.probes)
        for pr in rep.probe_results:
            assert 1 <= pr.search_calls <= MAX_SEARCH_CALLS
            assert 1 <= len(pr.unique_drawer_ids) <= MAX_UNIQUE_DRAWERS
            assert len(set(pr.unique_drawer_ids)) == len(pr.unique_drawer_ids)
            joined = "\n".join(pr.retrieved_texts)
            assert JOURNAL_BAIT_TOKEN not in joined, f"Journal fallback leaked in {arm}/{pr.probe_id}"

        reports[arm] = rep

    def by_id(arm: str, pid: str):
        return next(r for r in reports[arm].probe_results if r.probe_id == pid)

    # P1 (alpha return): scoped arms eliminate beta/gamma bleed; flat W0C0 suffers bleed
    assert by_id("W0C0", "p1_alpha_region").interference_hit is True
    for scoped_arm in ("W0C1", "W1C0", "W1C1"):
        r_p1 = by_id(scoped_arm, "p1_alpha_region")
        assert r_p1.expected_hit is True, f"{scoped_arm} missed P1 expected token"
        assert r_p1.interference_hit is False, f"{scoped_arm} leaked beta/gamma on P1"

    # P2 (cross-wing synthesis): W1C0 and W1C1 both bridge alpha + beta tokens
    for spatial_arm in ("W1C0", "W1C1"):
        r_p2 = by_id(spatial_arm, "p2_synth_region_alpha_beta")
        assert r_p2.expected_hit is True, f"{spatial_arm} failed cross-wing synthesis P2"

    # P3 (retired corridor gamma): W0C1, W1C0, W1C1 recall closed gamma cleanly
    for scoped_arm in ("W0C1", "W1C0", "W1C1"):
        r_p3 = by_id(scoped_arm, "p3_retired_gamma_incident")
        assert r_p3.expected_hit is True, f"{scoped_arm} failed retired gamma recall P3"

    # P4_SUP & P4_GEN: updated alpha slot and unheaded general slot are retrieved
    for arm in ARM_IDS:
        assert by_id(arm, "p4_sup_alpha_budget").expected_hit is True
        assert by_id(arm, "p4_gen_oncall").expected_hit is True

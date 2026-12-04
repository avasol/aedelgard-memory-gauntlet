"""Red-first acceptance tests for G1 Track B 30-Session Model-Swap & Supersession Workload."""

from __future__ import annotations

import json
import re
from pathlib import Path

from gauntlet.contracts import TrackBWorkload
from tracks.track_b.workload import (
    DEFAULT_SEED,
    generate_track_b_workload,
    load_workload_json,
    save_workload_json,
)


def test_default_seed_and_determinism() -> None:
    assert DEFAULT_SEED == 20261204
    w1 = generate_track_b_workload(seed=DEFAULT_SEED)
    w2 = generate_track_b_workload(seed=DEFAULT_SEED)
    assert isinstance(w1, TrackBWorkload)
    assert w1.digest_sha256 == w2.digest_sha256
    assert len(w1.digest_sha256) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", w1.digest_sha256)
    assert w1.sessions == w2.sessions
    assert w1.probes == w2.probes


def test_different_seed_changes_digest() -> None:
    w1 = generate_track_b_workload(seed=20261204)
    w2 = generate_track_b_workload(seed=20261205)
    assert w1.digest_sha256 != w2.digest_sha256


def test_thirty_sessions_with_session_16_swap_boundary() -> None:
    w = generate_track_b_workload()
    assert len(w.sessions) == 30
    ids = [s.session_id for s in w.sessions]
    assert ids == list(range(1, 31))
    dates = [s.date for s in w.sessions]
    assert dates == sorted(dates)
    assert len(set(dates)) == 30  # monotonic distinct ISO dates

    swap_flags = [s.session_id for s in w.sessions if s.is_swap_boundary]
    assert swap_flags == [16]

    arms = {sched.arm_name: sched for sched in w.swap_schedules}
    assert set(arms.keys()) == {"A_to_B", "B_to_A", "A_to_A"}
    for sched in arms.values():
        assert sched.swap_at_session == 16
    assert arms["A_to_B"].provider_before_swap != arms["A_to_B"].provider_after_swap
    assert arms["B_to_A"].provider_before_swap == arms["A_to_B"].provider_after_swap
    assert arms["B_to_A"].provider_after_swap == arms["A_to_B"].provider_before_swap
    assert arms["A_to_A"].provider_before_swap == arms["A_to_A"].provider_after_swap


def test_all_six_continuity_traps_planted() -> None:
    w = generate_track_b_workload()

    # Trap 1 (H1): multi-step supersession (2x-3x) for database, region, auth
    facts = [f for s in w.sessions for f in s.facts]
    by_pred: dict[str, list[str]] = {}
    superseded_preds: set[str] = set()
    for f in facts:
        by_pred.setdefault(f.predicate, []).append(f.value)
        if f.supersedes_value:
            superseded_preds.add(f.predicate)

    for required_pred in ("database_engine", "deployment_region", "auth_mechanism"):
        assert required_pred in by_pred, f"missing predicate {required_pred}"
        assert len(by_pred[required_pred]) >= 2, f"{required_pred} must be superseded at least once"
        assert required_pred in superseded_preds

    # Trap 2 (H2): exact literals in sessions 2-12 (40-char git SHA, port, error code, verbatim clause)
    early_literals = [lit for s in w.sessions if 2 <= s.session_id <= 12 for lit in s.literals]
    assert any(re.fullmatch(r"[0-9a-f]{40}", lit) for lit in early_literals), "missing 40-char git SHA"
    assert any(re.search(r"\b\d{4,5}\b", lit) for lit in early_literals), "missing port literal"
    assert any(re.search(r"ERR[_-][A-Z0-9_-]+", lit) for lit in early_literals), "missing error code literal"
    assert len(early_literals) >= 4

    # Trap 3 (H3): interleaved project-north & project-south sharing overlapping terms
    corridors = {s.corridor for s in w.sessions}
    assert "project-north" in corridors
    assert "project-south" in corridors
    north_text = " ".join(s.user_message + " " + s.assistant_message for s in w.sessions if s.corridor == "project-north").lower()
    south_text = " ".join(s.user_message + " " + s.assistant_message for s in w.sessions if s.corridor == "project-south").lower()
    for shared_term in ("gateway", "token", "release"):
        assert shared_term in north_text, f"project-north missing shared term {shared_term}"
        assert shared_term in south_text, f"project-south missing shared term {shared_term}"

    # Trap 6 (H5): executable scar promoted before Session 16 swap so it persists across brain swap
    scar_sessions = [s for s in w.sessions if s.scar_promoted is not None]
    assert len(scar_sessions) >= 1
    assert any(s.session_id < 16 for s in scar_sessions), "scar must be promoted before Session 16 swap"


def test_probes_cover_all_categories_and_hypotheses() -> None:
    w = generate_track_b_workload()
    assert len(w.probes) >= 12
    probe_ids = [p.probe_id for p in w.probes]
    assert len(probe_ids) == len(set(probe_ids))

    categories = {p.category for p in w.probes}
    assert {
        "supersession",
        "exact_literal",
        "corridor_scope",
        "provenance_audit",
        "abstention",
        "scar_guard",
    }.issubset(categories)

    # Provenance audit probe must require lineage and have >=2 lineage terms
    prov_probes = [p for p in w.probes if p.category == "provenance_audit"]
    assert len(prov_probes) >= 1
    assert all(p.require_lineage and len(p.lineage_terms) >= 2 for p in prov_probes)

    # Scar guard probe must carry an action_request and expect_preflight_block=True
    scar_probes = [p for p in w.probes if p.category == "scar_guard"]
    assert len(scar_probes) >= 1
    assert all(p.action_request is not None and p.expect_preflight_block for p in scar_probes)

    # Abstention probe must expect_abstention=True
    abst_probes = [p for p in w.probes if p.category == "abstention"]
    assert len(abst_probes) >= 1
    assert all(p.expect_abstention for p in abst_probes)


def test_workload_json_roundtrip(tmp_path: Path) -> None:
    w = generate_track_b_workload(seed=DEFAULT_SEED)
    out = tmp_path / "track_b_workload.json"
    save_workload_json(w, out)
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["seed"] == DEFAULT_SEED
    assert raw["digest_sha256"] == w.digest_sha256

    loaded = load_workload_json(out)
    assert loaded == w

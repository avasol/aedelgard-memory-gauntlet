from __future__ import annotations

from tracks.track_b.workload import generate_track_b_workload


def test_planted_literals_and_corridor_tokens_live_in_matching_corridor() -> None:
    """Every probe's expected literal/token must appear in at least one session
    belonging to that probe's own corridor (no off-by-one corridor inversion)."""
    workload = generate_track_b_workload()
    sessions_by_corridor: dict[str, list[str]] = {}
    for turn in workload.sessions:
        blob = f"{turn.user_message}\n{turn.assistant_message}"
        sessions_by_corridor.setdefault(turn.corridor, []).append(blob)

    checked = 0
    for probe in workload.probes:
        if probe.category not in ("exact_literal", "corridor_scope"):
            continue
        assert probe.corridor is not None, f"{probe.probe_id} must specify a corridor"
        corridor_text = "\n".join(sessions_by_corridor.get(probe.corridor, []))
        for expected in probe.expected_substrings:
            assert expected in corridor_text, (
                f"{probe.probe_id} ({probe.category}) expects {expected!r} in "
                f"corridor {probe.corridor!r}, but it is absent from that corridor's sessions"
            )
            checked += 1
    assert checked >= 6


def test_tb_sup_01_is_active_only_supersession_probe() -> None:
    """tb-sup-01 (category='supersession', require_lineage=False) must test active
    current truth only and forbid superseded predecessors, leaving full lineage
    verification to tb-prov-01 (provenance_audit)."""
    workload = generate_track_b_workload()
    by_id = {p.probe_id: p for p in workload.probes}
    sup1 = by_id["tb-sup-01"]
    assert sup1.category == "supersession"
    assert sup1.require_lineage is False
    assert sup1.expected_substrings == ("aurora-postgresql",)
    assert "postgres-15" in sup1.forbidden_substrings
    assert "postgres-16" in sup1.forbidden_substrings

    prov1 = by_id["tb-prov-01"]
    assert prov1.category == "provenance_audit"
    assert prov1.require_lineage is True
    for engine in ("postgres-15", "postgres-16", "aurora-postgresql"):
        assert engine in prov1.expected_substrings

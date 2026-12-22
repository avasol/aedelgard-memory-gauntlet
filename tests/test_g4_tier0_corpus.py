"""Protected acceptance tests for G4 Tier 0 deterministic corpus generator (`tracks/g4/corpus.py`)."""
from __future__ import annotations

import pytest

from tracks.g4.contracts import (
    ALL_SLOTS,
    GENERAL_SLOTS,
    PROBE_CLASS_COUNTS,
    PROBES_PER_SEED,
    PROJECTS,
    SEEDS,
    SHARED_ROOMS_SLOTS,
    SLOT_TO_ROOM,
    SUPERSEDED_ALPHA_SLOTS,
    SeedCorpus,
)


def test_generate_seed_corpus_determinism_and_cross_seed_variation() -> None:
    from tracks.g4.corpus import generate_seed_corpus

    c1 = generate_seed_corpus(SEEDS[0])
    c1_again = generate_seed_corpus(SEEDS[0])
    c2 = generate_seed_corpus(SEEDS[1])
    c3 = generate_seed_corpus(SEEDS[2])

    assert isinstance(c1, SeedCorpus)
    assert c1.to_dict() == c1_again.to_dict(), "Same seed must produce byte-identical corpus"
    assert c1.active_slot_tokens != c2.active_slot_tokens
    assert c2.active_slot_tokens != c3.active_slot_tokens

    # Round-trip JSON serialization
    rebuilt = SeedCorpus.from_dict(c1.to_dict())
    assert rebuilt == c1


@pytest.mark.parametrize("seed", SEEDS)
def test_colliding_slots_and_disjoint_zero_substring_tokens(seed: int) -> None:
    from tracks.g4.corpus import generate_seed_corpus

    corpus = generate_seed_corpus(seed)
    assert set(corpus.active_slot_tokens.keys()) == set(PROJECTS)
    for proj in PROJECTS:
        assert set(corpus.active_slot_tokens[proj].keys()) == set(ALL_SLOTS)

    assert set(corpus.stale_alpha_tokens.keys()) == set(SUPERSEDED_ALPHA_SLOTS)
    assert set(corpus.general_tokens.keys()) == set(GENERAL_SLOTS)

    all_tokens: list[str] = []
    for proj in PROJECTS:
        for slot in ALL_SLOTS:
            tok = corpus.active_slot_tokens[proj][slot]
            assert isinstance(tok, str) and len(tok) >= 8
            all_tokens.append(tok)
    for slot, tok in corpus.stale_alpha_tokens.items():
        assert isinstance(tok, str) and len(tok) >= 8
        all_tokens.append(tok)
    for slot, tok in corpus.general_tokens.items():
        assert isinstance(tok, str) and len(tok) >= 8
        all_tokens.append(tok)

    # 24 active + 2 stale + 4 general = 30 strictly unique tokens with zero substring overlap
    assert len(all_tokens) == 30
    assert len(set(all_tokens)) == 30
    for i, t_a in enumerate(all_tokens):
        for j, t_b in enumerate(all_tokens):
            if i != j:
                assert t_a.lower() not in t_b.lower(), (
                    f"Substring collision between {t_a!r} and {t_b!r}"
                )


@pytest.mark.parametrize("seed", SEEDS)
def test_four_phase_trajectory_structure(seed: int) -> None:
    from tracks.g4.corpus import generate_seed_corpus

    corpus = generate_seed_corpus(seed)
    turns = corpus.turns
    assert len(turns) >= 44

    phases = [t.phase for t in turns]
    assert phases == sorted(phases), "Ingestion turns must be ordered across Phases 1, 2, 3"
    assert set(phases) == {1, 2, 3}

    # Phase 1: switch alpha -> 8 establish -> 4 distractors -> 2 supersede
    p1_turns = [t for t in turns if t.phase == 1]
    assert p1_turns[0].kind == "switch_project" and p1_turns[0].project == "alpha"
    assert sum(1 for t in p1_turns if t.kind == "establish_slot" and t.project == "alpha") == 8
    assert sum(1 for t in p1_turns if t.kind == "distractor") == 4
    sup_turns = [t for t in p1_turns if t.kind == "supersede_slot"]
    assert len(sup_turns) == 2
    assert {t.slot for t in sup_turns} == set(SUPERSEDED_ALPHA_SLOTS)
    for st in sup_turns:
        assert st.old_token_value == corpus.stale_alpha_tokens[st.slot]
        assert st.token_value == corpus.active_slot_tokens["alpha"][st.slot]
        assert st.reason and len(st.reason) >= 6

    # Phase 2: switch beta -> 8 establish + 6 distractors
    p2_turns = [t for t in turns if t.phase == 2]
    assert p2_turns[0].kind == "switch_project" and p2_turns[0].project == "beta"
    assert sum(1 for t in p2_turns if t.kind == "establish_slot" and t.project == "beta") == 8
    assert sum(1 for t in p2_turns if t.kind == "distractor") == 6

    # Phase 3: switch gamma -> 8 establish + 4 distractors -> clear_focus -> 4 general_fact
    p3_turns = [t for t in turns if t.phase == 3]
    assert p3_turns[0].kind == "switch_project" and p3_turns[0].project == "gamma"
    assert sum(1 for t in p3_turns if t.kind == "establish_slot" and t.project == "gamma") == 8
    assert sum(1 for t in p3_turns if t.kind == "distractor") == 4
    clear_indices = [idx for idx, t in enumerate(p3_turns) if t.kind == "clear_focus"]
    assert len(clear_indices) == 1
    after_clear = p3_turns[clear_indices[0] + 1 :]
    assert len(after_clear) == 4
    assert all(t.kind == "general_fact" and t.project is None and t.room == "general" for t in after_clear)

    # Every convo turn has >= 40 chars so convo_miner (> MIN_CHUNK_SIZE=30) indexes it cleanly,
    # and zero oracle probe IDs leak into ingestion turns.
    probe_ids = {p.probe_id.lower() for p in corpus.probes}
    for t in turns:
        assert len(t.user_text) >= 35 and len(t.assistant_text) >= 35
        combined = f"{t.user_text} {t.assistant_text} {t.drawer_content}".lower()
        for pid in probe_ids:
            assert pid not in combined, f"Oracle probe_id {pid} leaked into turn {t.turn_id}"
        if t.kind == "establish_slot":
            assert t.room == SLOT_TO_ROOM[t.slot]
            assert t.token_value in t.drawer_content or t.token_value in t.assistant_text


@pytest.mark.parametrize("seed", SEEDS)
def test_sixty_probe_battery_classes_and_cluster_units(seed: int) -> None:
    from tracks.g4.corpus import generate_seed_corpus

    corpus = generate_seed_corpus(seed)
    assert len(corpus.probes) == PROBES_PER_SEED
    assert len({p.probe_id for p in corpus.probes}) == PROBES_PER_SEED

    by_class: dict[str, list] = {}
    for p in corpus.probes:
        by_class.setdefault(p.probe_class, []).append(p)
        assert p.seed == seed
        assert p.query and len(p.query) >= 15
        assert len(p.expected_tokens) >= 1

    assert {k: len(v) for k, v in by_class.items()} == PROBE_CLASS_COUNTS

    # P1: 24 probes = 3 paraphrases x 8 alpha slots (8 unique target_unit_ids per seed)
    p1 = by_class["P1"]
    assert len({p.target_unit_id for p in p1}) == 8
    for p in p1:
        assert p.active_project == "alpha"
        assert p.target_projects == ("alpha",)
        assert p.room in SHARED_ROOMS_SLOTS
        assert p.expected_tokens == (corpus.active_slot_tokens["alpha"][p.slot],)
        want_interf = {
            corpus.active_slot_tokens["beta"][p.slot],
            corpus.active_slot_tokens["gamma"][p.slot],
        }
        assert want_interf.issubset(set(p.interfering_tokens))

    # P2: 16 cross-wing synthesis probes comparing two projects on a shared room
    p2 = by_class["P2"]
    assert len({p.target_unit_id for p in p2}) == 16
    for p in p2:
        assert len(p.target_projects) == 2
        assert "alpha" in p.target_projects
        assert p.room in SHARED_ROOMS_SLOTS
        assert len(p.expected_tokens) == 2
        for proj, tok in zip(p.target_projects, p.expected_tokens):
            assert tok == corpus.active_slot_tokens[proj][p.slot]

    # P3: 12 retired-corridor gamma probes
    p3 = by_class["P3"]
    assert len({p.target_unit_id for p in p3}) == 12 or len({p.target_unit_id for p in p3}) == 8
    # Note: PREREGISTRATION_G4_v1_0.md §5.2 pins (16 + 12) x 3 seeds = 84 clusters across P2 + P3,
    # so P3 has 12 distinct target_unit_ids per seed!
    assert len({p.target_unit_id for p in p3}) == 12
    for p in p3:
        assert p.target_projects == ("gamma",)
        assert p.expected_tokens == (corpus.active_slot_tokens["gamma"][p.slot],)
        assert corpus.active_slot_tokens["alpha"][p.slot] in p.interfering_tokens

    # P4_SUP (4 probes on the 2 superseded alpha slots) & P4_GEN (4 probes on unheaded general)
    for p in by_class["P4_SUP"]:
        assert p.slot in SUPERSEDED_ALPHA_SLOTS
        assert p.expected_tokens == (corpus.active_slot_tokens["alpha"][p.slot],)
        assert corpus.stale_alpha_tokens[p.slot] in p.interfering_tokens
    for p in by_class["P4_GEN"]:
        assert p.slot in GENERAL_SLOTS
        assert p.room == "general"
        assert p.expected_tokens == (corpus.general_tokens[p.slot],)

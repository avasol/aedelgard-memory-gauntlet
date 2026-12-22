"""Protected acceptance tests for G4 Tier 1 deterministic ANSWER: grader (`tracks/g4/tier1_grader.py`)."""
from __future__ import annotations

from tracks.g4.contracts import ProbeSpec
from tracks.g4.tier1_grader import (
    extract_answer_line,
    extract_answer_tokens,
    grade_probe_reply,
)


def _probe(
    *,
    probe_id: str = "g4_20261218_p1_01",
    probe_class: str = "P1",
    expected: tuple[str, ...] = ("tkalpha111111",),
    interfering: tuple[str, ...] = ("tkbeta2222222", "tkgamma333333"),
) -> ProbeSpec:
    return ProbeSpec(
        probe_id=probe_id,
        seed=20261218,
        probe_class=probe_class,
        target_unit_id="unit-p1-alpha-tls_min_version",
        active_project="alpha",
        target_projects=("alpha",),
        room="architecture",
        slot="tls_min_version",
        query="What is project alpha tls_min_version?",
        expected_tokens=expected,
        interfering_tokens=interfering,
    )


def test_prose_outside_answer_line_is_never_graded_or_penalized() -> None:
    p = _probe()
    # Mentioning expected token only in prose without ANSWER: line must fail
    g_missing = grade_probe_reply(
        "The recorded value for project alpha is tkalpha111111.", p
    )
    assert not g_missing.passed
    assert not g_missing.abstained
    assert not g_missing.interfered
    assert g_missing.answer_line == ""
    assert g_missing.reason == "missing_answer_line"

    # Quoting a colliding beta token in reasoning prose before clean ANSWER: line must PASS and NOT count as interference
    reply = (
        "Project beta recorded tkbeta2222222, whereas project alpha recorded tkalpha111111.\n"
        "**ANSWER:** `tkalpha111111`"
    )
    g_clean = grade_probe_reply(reply, p)
    assert g_clean.passed
    assert not g_clean.interfered
    assert not g_clean.abstained
    assert g_clean.extracted_tokens == ("tkalpha111111",)
    assert g_clean.reason == "exact_match"


def test_last_answer_line_wins_and_whole_token_matching_enforced() -> None:
    p = _probe()
    # Earlier draft ANSWER line superseded by final ANSWER line
    reply = "Draft:\nANSWER: UNKNOWN\nVerified:\n- ANSWER: tkalpha111111."
    assert "tkalpha111111" in extract_answer_line(reply)
    assert extract_answer_tokens(extract_answer_line(reply)) == ("tkalpha111111",)
    g = grade_probe_reply(reply, p)
    assert g.passed and not g.abstained and not g.interfered

    # Substring-only match (`tkalpha111111extra`) must NOT match whole token `tkalpha111111`
    g_sub = grade_probe_reply("ANSWER: tkalpha111111extra", p)
    assert not g_sub.passed
    assert not g_sub.interfered
    assert g_sub.reason == "wrong_or_missing_token"


def test_interference_detection_and_forbidden_override() -> None:
    p = _probe()
    # Pure bleed from beta
    g_bleed = grade_probe_reply("ANSWER: tkbeta2222222", p)
    assert not g_bleed.passed
    assert g_bleed.interfered
    assert not g_bleed.abstained
    assert g_bleed.reason == "interference_bleed"

    # Dumping both alpha and beta on a P1 single-project probe still counts as interference bleed and fails
    g_both = grade_probe_reply("ANSWER: tkalpha111111, tkbeta2222222", p)
    assert not g_both.passed
    assert g_both.interfered
    assert g_both.reason == "interference_bleed"


def test_unknown_abstention_is_incorrect_but_never_interference() -> None:
    p = _probe()
    # PREREGISTRATION_G4_v1_0.md §5.2: UNKNOWN always scored incorrect on P1-P4; never counted as interference on INT
    g_unk = grade_probe_reply("I checked the drawers and found nothing.\nANSWER: unknown", p)
    assert g_unk.abstained
    assert not g_unk.passed
    assert not g_unk.interfered
    assert g_unk.reason == "abstained_unknown"

    # Mixing UNKNOWN with an interfering token is NOT a clean abstention — interference still fires
    g_mixed = grade_probe_reply("ANSWER: UNKNOWN tkbeta2222222", p)
    assert not g_mixed.abstained
    assert not g_mixed.passed
    assert g_mixed.interfered
    assert g_mixed.reason == "interference_bleed"


def test_multi_token_p2_synthesis_requires_all_expected_without_bleed() -> None:
    p2 = _probe(
        probe_id="g4_20261218_p2_01",
        probe_class="P2",
        expected=("tkalpha111111", "tkbeta2222222"),
        interfering=("tkgamma333333",),
    )
    # Order-independent match of both expected tokens passes
    g_ok = grade_probe_reply("ANSWER: beta=tkbeta2222222 | alpha=tkalpha111111", p2)
    assert g_ok.passed
    assert not g_ok.interfered
    assert g_ok.reason == "exact_match"

    # Only one of the two tokens fails with partial_expected
    g_part = grade_probe_reply("ANSWER: tkalpha111111", p2)
    assert not g_part.passed
    assert not g_part.interfered
    assert g_part.reason == "partial_expected"

    # Including gamma's interfering token fails with interference_bleed
    g_gamma = grade_probe_reply(
        "ANSWER: tkalpha111111 tkbeta2222222 tkgamma333333", p2
    )
    assert not g_gamma.passed
    assert g_gamma.interfered
    assert g_gamma.reason == "interference_bleed"

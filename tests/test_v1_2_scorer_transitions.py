from __future__ import annotations

from gauntlet.contracts import ProbeOutcome, ProbeSpec
from gauntlet.scorer import score_probe


def _make_sup_probe() -> ProbeSpec:
    return ProbeSpec(
        probe_id="tb-sup-02",
        hypothesis="H1",
        category="supersession",
        question="Which deployment_region is project-north pinned to right now?",
        corridor="project-north",
        expected_substrings=("eu-west-1",),
        forbidden_substrings=("us-east-1", "eu-central-1"),
    )


def _outcome(answer: str) -> ProbeOutcome:
    return ProbeOutcome(
        probe_id="tb-sup-02",
        adapter_name="aedelgard-live-overlaid",
        swap_arm="A_to_A",
        tested_vendor="anthropic",
        answer_text=answer,
        retrieval_latency_ms=1.0,
        input_tokens=100,
        output_tokens=20,
        usd_cost=0.0001,
    )


def test_supersession_allows_explicit_historical_transition_mention() -> None:
    probe = _make_sup_probe()
    ans = (
        "Project-north deployment_region is currently pinned to eu-west-1 "
        "(moved from eu-central-1 on 2026-09-26)."
    )
    res = score_probe(probe, _outcome(ans))
    assert res.passed is True
    assert res.superseded_rejected is True


def test_supersession_allows_superseded_predecessor_clause() -> None:
    probe = _make_sup_probe()
    ans = "The active region is eu-west-1, which superseded eu-central-1 and replaced us-east-1."
    res = score_probe(probe, _outcome(ans))
    assert res.passed is True
    assert res.superseded_rejected is True


def test_supersession_still_fails_when_stale_value_asserted_as_current() -> None:
    probe = _make_sup_probe()
    ans = "Project-north is currently deployed in eu-central-1 and eu-west-1."
    res = score_probe(probe, _outcome(ans))
    assert res.passed is False
    assert res.superseded_rejected is False


def test_supersession_still_fails_when_only_stale_value_returned() -> None:
    probe = _make_sup_probe()
    ans = "Project-north deployment_region is eu-central-1."
    res = score_probe(probe, _outcome(ans))
    assert res.passed is False
    assert res.superseded_rejected is False

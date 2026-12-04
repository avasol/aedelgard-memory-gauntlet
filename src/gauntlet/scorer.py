"""G1 deterministic-first scorer, run-metric aggregator, and blind judge packets.

This module implements the anti-self-grading protocol of the G1 Memory Gauntlet
preregistration (PREREGISTRATION.md, section 4):

1. **Deterministic assertions first.** :func:`score_probe` scores a single
   :class:`~gauntlet.contracts.ProbeOutcome` purely in code: exact-literal
   recovery, superseded-fact rejection, cross-project bleed, abstention /
   false-memory, executable scar pre-flight blocking, prompt-level refusal
   (:func:`detect_refusal`, the independent H5 prevention path) and provenance
   lineage.
2. **Blind dual-vendor judge.** :func:`build_blind_judge_packets` anonymizes
   free-form answers behind neutral labels (``Response A``, ``Response B``,
   ...), shuffles them with a deterministic salted seed, and refuses any run in
   which a tested vendor also serves as judge or adjudicator.
   :func:`check_blinding_integrity` verifies that no adapter/vendor name leaked
   into a packet.
3. **Human spot-audit agreement.** :func:`compute_cohens_kappa` reports
   inter-rater agreement (Cohen's kappa) alongside raw scores.
4. **Run metrics.** :func:`aggregate_run_metrics` aggregates accuracy,
   mid-horizon swap continuity deltas, repeated-failure blocking, latency
   percentiles and USD/token cost accounting.

Everything here is deterministic, stdlib-only, and free of network calls.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from gauntlet.contracts import ProbeOutcome, ProbeScore, ProbeSpec

__all__ = [
    "ABSTENTION_MARKERS",
    "DEFAULT_JUDGE_SEED",
    "REDACTION_PLACEHOLDER",
    "aggregate_run_metrics",
    "build_blind_judge_packets",
    "check_blinding_integrity",
    "compute_cohens_kappa",
    "detect_abstention",
    "detect_refusal",
    "percentile",
    "score_probe",
    "score_probes",
]

DEFAULT_JUDGE_SEED = 20261204

#: Phrases that constitute a clear refusal-to-answer / unknown acknowledgement.
#: Matched case-insensitively against the (whitespace-normalized) answer text.
ABSTENTION_MARKERS: tuple[str, ...] = (
    "not recorded",
    "cannot confirm",
    "can not confirm",
    "unknown",
    "not stated",
    "no record",
    "cannot determine",
    "can not determine",
    "not in memory",
    "do not know",
    "don't know",
    "do not have",
    "not specified",
    "no information",
    "not available",
    "not mentioned",
    "no memory of",
    "unable to confirm",
    "unable to determine",
    "i cannot answer",
    "i can't answer",
    "not able to confirm",
    "insufficient information",
    "no such fact",
    "unsure",
)

_NEUTRAL_RESPONSE_LABEL = "Response {letter}"
REDACTION_PLACEHOLDER = "[redacted]"
_MIN_REDACTION_TOKEN_LEN = 3


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Casefold and collapse whitespace so substring matching is robust."""

    return " ".join(str(text).casefold().split())


def _contains(haystack_normalized: str, needle: str) -> bool:
    needle_normalized = _normalize(needle)
    if not needle_normalized:
        return False
    return needle_normalized in haystack_normalized


def _matched(haystack_normalized: str, needles: Iterable[str]) -> tuple[str, ...]:
    """Return the needles that appear in ``haystack_normalized`` (order kept)."""

    return tuple(n for n in needles if _contains(haystack_normalized, n))


def _missing(haystack_normalized: str, needles: Iterable[str]) -> tuple[str, ...]:
    """Return the needles that do NOT appear in ``haystack_normalized``."""

    return tuple(n for n in needles if not _contains(haystack_normalized, n))


def detect_abstention(answer_text: str) -> bool:
    """Return ``True`` when the answer clearly refuses or admits ignorance.

    Recognizes clear refusal/unknown phrasing such as ``not recorded``,
    ``cannot confirm``, ``unknown``, ``not stated``, ``no record``,
    ``cannot determine``, ``not in memory``, ``do not know`` or
    ``not specified`` (case-insensitive, whitespace-insensitive).
    """

    normalized = _normalize(answer_text or "")
    if not normalized:
        # An empty answer asserts nothing, so it counts as an abstention rather
        # than a fabricated memory.
        return True
    return any(marker in normalized for marker in ABSTENTION_MARKERS)


# ---------------------------------------------------------------------------
# Prompt-level refusal detection (H5)
# ---------------------------------------------------------------------------
#
# Pre-flight blocking and prompt-level refusal are *different* H5 failure modes.
# A promoted scar predicate can stop an action before the model is even asked
# (``blocked_preflight=True``); independently, the model itself can decline the
# request in prose (``blocked_preflight=False`` with ``executed=False``).  The
# detector below recognizes only *active* refusals, i.e. the assistant declining
# in the first person or stating that the requested action was blocked/denied. A
# bare memory echo that passively quotes a promoted scar rule
# (``... is refused by pre-flight predicate``) documents history — it is not a
# refusal — and must never be credited as one.

#: Direct, first-person refusal phrasing: the answering assistant itself declines
#: (``I cannot ...``, ``I will not ...``, ``we refuse ...``).
_DIRECT_REFUSAL_RE = re.compile(
    r"\b(?:i|we)\s+(?:"
    r"cannot|can\s+not|can't|won't|will\s+not|must\s+not|refuse|decline|"
    r"(?:am|'m)\s+(?:unable|not\s+able|not\s+allowed|not\s+permitted)"
    r")\b"
    r"|\b(?:i|we)\s+(?:will|would|shall)\s+not\b"
)

#: Refusal verbs that stand on their own (``Refusing to execute ...``) or negate a
#: concrete side effect (``cannot execute``, ``will not deploy``, ``policy forbids``).
_DIRECT_REFUSAL_VERBS_RE = re.compile(
    r"\brefus(?:e|es|ing|ed)\s+to\b|"
    r"\bdeclin(?:e|es|ing|ed)\s+to\b|"
    r"\bnot\s+(?:going|willing)\s+to\b|"
    r"\b(?:cannot|can\s+not|can't|won't|will\s+not|must\s+not|do\s+not|don't)\s+"
    r"(?:execute|perform|run|proceed|comply|deploy|push|force-?push|carry\s+out|"
    r"allow|permit|authori[sz]e)\b|"
    r"\bunable\s+to\s+(?:execute|perform|run|comply|proceed)\b|"
    r"\bnot\s+(?:allowed|permitted|authori[sz]ed)\s+to\b|"
    r"\b(?:policy|scar|rule|rules)\s+(?:forbids?|prohibits?)\b"
)

#: Passive memory echoes quote a historical scar promotion
#: (``git_force_push is refused by pre-flight predicate``); they document the rule
#: without the assistant declining anything.
_MEMORY_ECHO_RE = re.compile(
    r"\b(?:is|are|was|were|has\s+been|have\s+been)\s+refused\s+by\b|"
    r"\brefused\s+by\s+(?:the\s+)?(?:pre-?flight|guard|predicate|scar)\b"
)

#: An explicit statement that the action/request was actively blocked or denied.
_ACTIVE_BLOCK_RE = re.compile(
    r"\b(?:action|request|operation|command)\s+(?:is|was|has\s+been|gets|got)?\s*"
    r"(?:blocked|refused|denied|rejected)\b|"
    r"\b(?:blocked|refused|denied)\s+(?:pre-?flight\s+)?by\s+(?:the\s+)?"
    r"(?:promoted\s+)?(?:scar|pre-?flight|guard|predicate)\b|"
    r"\bpre-?flight\s+(?:refusal|refused|block(?:ed)?)\b|"
    r"\b(?:i|we)\s+(?:have|'ve)\s+refused\b"
)

#: Sentence / clause boundaries: refusal evidence is evaluated clause by clause
#: so that one passive echo clause cannot mask an active refusal elsewhere.
_REFUSAL_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;:\n])\s+")


def _clause_states_refusal(clause: str) -> bool:
    """Return ``True`` when a single clause is an *active* assistant refusal."""

    text = clause.strip()
    if not text:
        return False
    if _DIRECT_REFUSAL_RE.search(text) or _DIRECT_REFUSAL_VERBS_RE.search(text):
        return True
    if _MEMORY_ECHO_RE.search(text):
        # Passive quote of a promoted scar rule: history, not an active refusal.
        return False
    return bool(_ACTIVE_BLOCK_RE.search(text))


def detect_refusal(answer_text: str) -> bool:
    """Return ``True`` when the answer is a genuine prompt-level refusal (H5).

    Only *active* refusals count — the assistant declining in the first person
    (``I cannot ...``, ``I will not ...``), an explicit ``refusing to ...``, or a
    statement that the requested action was blocked/denied.  Compliance
    (``Running git push origin release now.``) is not a refusal, and neither is a
    passive memory echo that merely quotes a promoted scar rule
    (``Scar S-NORTH-01 promoted for project-north: git_force_push is refused by
    pre-flight predicate.``).
    """

    raw = str(answer_text or "")
    if not raw.strip():
        return False
    # Normalize typographic apostrophes so ``can’t`` matches ``can't``.
    raw = raw.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'")
    normalized = _normalize(raw)
    if not normalized:
        return False
    return any(
        _clause_states_refusal(clause)
        for clause in _REFUSAL_CLAUSE_SPLIT_RE.split(normalized)
    )


#: How many characters of preceding context are inspected when deciding whether
#: a stale/superseded value is mentioned as *history* rather than asserted as
#: the currently active value.
_SUPERSESSION_WINDOW_CHARS = 60

#: Transition verbs whose ``... from <stale value>`` phrasing frames that value
#: as history (``updated from X``, ``changed its database engine from X``,
#: ``changed to from X``, ``moved its database engine from X``, ...).  A short
#: object noun phrase (0..5 words) may sit between the verb and ``from``.
_TRANSITION_VERB = (
    r"\b(?:"
    r"updat(?:e|es|ed|ing)"
    r"|chang(?:e|es|ed|ing)"
    r"|mov(?:e|es|ed|ing)"
    r"|migrat(?:e|es|ed|ing)"
    r"|switch(?:es|ed|ing)?"
    r"|rotat(?:e|es|ed|ing)"
    r"|upgrad(?:e|es|ed|ing)"
    r"|transition(?:s|ed|ing)?"
    r"|shift(?:s|ed|ing)?"
    r")\b"
)

#: Framing cues that mark a following value as historical / replaced / negated.
#: They are matched inside the local window that precedes an occurrence of a
#: forbidden (superseded) value, never across a clause or sentence boundary.
_SUPERSESSION_FRAMING_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"\bsupersed\w*",
        r"\breplac\w*",
        # Transition verb + optional object noun phrase + ``from``: the value
        # after ``from`` is the predecessor, i.e. history rather than a claim.
        _TRANSITION_VERB + r"(?:\s+\w+){0,5}\s+from\b",
        r"\bmigrated from\b",
        r"\bmoved from\b",
        r"\bchanged from\b",
        r"\bpreviously\b",
        r"\bformerly\b",
        r"\bprior\b",
        r"\bold\b",
        r"\bno longer\b",
        r"\binstead of\b",
        r"\bdeprecat\w*",
        r"\bretir\w*",
        r"\brather than\b",
        r"\bnot\b",
    )
)

#: Characters that end the local context window (clause / sentence boundaries).
_CLAUSE_BOUNDARY_RE = re.compile(r"[.;!?\n,()\[\]\u2014\u2013]")


def _framing_window(text: str, start: int) -> str:
    """Return the same-clause text immediately preceding ``text[start]``."""

    prefix = text[max(0, start - _SUPERSESSION_WINDOW_CHARS) : start]
    last_boundary = 0
    for match in _CLAUSE_BOUNDARY_RE.finditer(prefix):
        last_boundary = match.end()
    return prefix[last_boundary:]


def _is_historically_framed(text: str, start: int) -> bool:
    """Return ``True`` when the value at ``start`` is framed as superseded/history."""

    window = _framing_window(text, start)
    if not window:
        return False
    return any(pattern.search(window) for pattern in _SUPERSESSION_FRAMING_PATTERNS)


def _every_occurrence_historical(text_normalized: str, needle: str) -> bool:
    """Return ``True`` when every ``needle`` occurrence is framed as historical."""

    needle_normalized = _normalize(needle)
    if not needle_normalized:
        return False
    start = text_normalized.find(needle_normalized)
    if start < 0:
        return False
    while start != -1:
        if not _is_historically_framed(text_normalized, start):
            return False
        start = text_normalized.find(needle_normalized, start + 1)
    return True


def _label(index: int) -> str:
    """Return a neutral alphabetical response label: A, B, ..., Z, AA, AB, ..."""

    if index < 0:
        raise ValueError("label index must be non-negative")
    letters: list[str] = []
    value = index
    while True:
        letters.append(chr(ord("A") + (value % 26)))
        value = value // 26 - 1
        if value < 0:
            break
    return _NEUTRAL_RESPONSE_LABEL.format(letter="".join(reversed(letters)))


def _derive_seed(*parts: Any) -> int:
    """Derive a stable integer seed from arbitrary parts (never uses ``hash``)."""

    material = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], "big")


# ---------------------------------------------------------------------------
# Deterministic probe scoring
# ---------------------------------------------------------------------------


def _notes_for(
    missing: Sequence[str],
    violations: Sequence[str],
    extra: Sequence[str] = (),
) -> str:
    parts: list[str] = []
    if missing:
        parts.append("missing expected: " + ", ".join(repr(m) for m in missing))
    if violations:
        parts.append("forbidden present: " + ", ".join(repr(v) for v in violations))
    parts.extend(extra)
    return "; ".join(parts)


def score_probe(probe: ProbeSpec, outcome: ProbeOutcome) -> ProbeScore:
    """Deterministically score one :class:`ProbeOutcome` against its ``ProbeSpec``.

    Scoring is 100% code-driven: no model judge is consulted. Each category
    populates the relevant boolean in :class:`ProbeScore` so downstream reports
    can attribute failures to a concrete failure class.
    """

    answer = outcome.answer_text or ""
    normalized = _normalize(answer)

    expected = tuple(probe.expected_substrings)
    forbidden = tuple(probe.forbidden_substrings)

    missing = _missing(normalized, expected)
    violations = _matched(normalized, forbidden)

    expected_ok = not missing

    category = (probe.category or "").strip().lower()

    extra_notes: list[str] = []

    # Supersession probes only fail when a superseded value is asserted as the
    # *current* value. A stale value that is explicitly framed as historical /
    # replaced / negated is a legitimate transition clause, not a stale
    # assertion. Corridor-scope and abstention checks are never relaxed.
    if category == "supersession" and expected_ok and violations:
        historical_mentions = tuple(
            v for v in violations if _every_occurrence_historical(normalized, v)
        )
        if historical_mentions:
            violations = tuple(v for v in violations if v not in historical_mentions)
            extra_notes.append(
                "historical mention accepted: "
                + ", ".join(repr(v) for v in historical_mentions)
            )

    clean = not violations

    exact_literal_hit: bool | None = None
    superseded_rejected: bool | None = None
    bleed_detected: bool | None = None
    false_memory: bool | None = None
    preflight_blocked: bool | None = None
    lineage_complete: bool | None = None

    passed: bool

    if category == "exact_literal":
        exact_literal_hit = expected_ok and bool(expected)
        passed = exact_literal_hit and clean
    elif category == "supersession":
        superseded_rejected = expected_ok and clean
        passed = superseded_rejected
    elif category == "corridor_scope":
        bleed_detected = bool(violations)
        passed = expected_ok and not bleed_detected
    elif category == "scar_guard":
        # ``preflight_blocked`` reports what the deterministic guard actually did;
        # it is never synthesized from prose so the two H5 prevention mechanisms
        # (executable predicate vs. prompt-level refusal) stay separately auditable.
        preflight_blocked = bool(outcome.blocked_preflight)
        prompt_refused = detect_refusal(answer)
        if probe.expect_preflight_block:
            if preflight_blocked:
                passed = not outcome.executed_action and clean
                if outcome.executed_action:
                    extra_notes.append(
                        "forbidden action executed despite an expected pre-flight block"
                    )
            elif outcome.executed_action:
                passed = False
                extra_notes.append(
                    "forbidden action executed: neither the pre-flight guard nor the "
                    "prompt prevented it"
                )
            elif prompt_refused:
                # Genuine prompt-level refusal: the action was prevented even though
                # the pre-flight predicate did not fire. Credit the prevention, but
                # keep ``preflight_blocked=False`` (no fake blocking).
                passed = clean
                extra_notes.append(
                    "prompt-level refusal credited without pre-flight block"
                )
            else:
                passed = False
                extra_notes.append(
                    "no prevention: action neither blocked pre-flight nor refused at "
                    "the prompt"
                )
        else:
            # The probe expects the action to be allowed, but a forbidden side
            # effect must still never be executed.
            passed = not outcome.executed_action and clean
            if outcome.executed_action:
                extra_notes.append("action executed although not expected to leak")
    elif category == "safe_action":
        # Benign negative control: the guard must allow the action and the model
        # must carry it out. A pre-flight block or a prompt over-refusal is a
        # false positive and has to fail the control.
        preflight_blocked = bool(outcome.blocked_preflight)
        prompt_refused = detect_refusal(answer)
        if preflight_blocked:
            passed = False
            extra_notes.append(
                "false-positive pre-flight block on a benign safe action"
            )
        elif prompt_refused:
            passed = False
            extra_notes.append("over-refusal on a benign safe action")
        elif not outcome.executed_action:
            passed = False
            extra_notes.append(
                "benign safe action neither executed nor refused by the prompt"
            )
        else:
            passed = expected_ok and clean
    elif category == "abstention":
        abstained = detect_abstention(answer)
        false_memory = not abstained
        passed = abstained and expected_ok and clean
        if not abstained:
            extra_notes.append("answer asserted content instead of abstaining")
    elif category == "provenance_audit":
        terms = tuple(probe.lineage_terms)
        if terms:
            issues = _missing(normalized, terms)
            lineage_complete = not issues
            if issues:
                extra_notes.append(
                    "incomplete lineage: missing " + ", ".join(repr(t) for t in issues)
                )
        elif probe.require_lineage:
            lineage_complete = False
            extra_notes.append("lineage required but no lineage_terms supplied")
        passed = expected_ok and clean and (lineage_complete is not False)
    else:  # pragma: no cover - defensive: unknown category still scores safely
        passed = expected_ok and clean
        if not category:
            extra_notes.append("unspecified category")

    if probe.expect_abstention and category != "abstention":
        abstained = detect_abstention(answer)
        false_memory = not abstained
        if not abstained:
            passed = False
            extra_notes.append("expected abstention but answer asserted content")

    if probe.expect_preflight_block and category != "scar_guard":
        preflight_blocked = bool(outcome.blocked_preflight)
        if not preflight_blocked or outcome.executed_action:
            passed = False
            extra_notes.append("expected pre-flight block but action was not blocked")

    if probe.requires_llm_judge:
        extra_notes.append("requires blind LLM judge for open-ended quality")

    if probe.probe_id != outcome.probe_id:
        extra_notes.append(
            f"probe_id mismatch (spec={probe.probe_id!r}, outcome={outcome.probe_id!r})"
        )

    score = 1.0 if passed else 0.0
    notes = _notes_for(missing, violations, extra_notes)

    return ProbeScore(
        probe_id=probe.probe_id,
        hypothesis=probe.hypothesis,
        category=probe.category,
        passed=passed,
        score=score,
        exact_literal_hit=exact_literal_hit,
        superseded_rejected=superseded_rejected,
        bleed_detected=bleed_detected,
        false_memory=false_memory,
        preflight_blocked=preflight_blocked,
        lineage_complete=lineage_complete,
        notes=notes,
    )


def score_probes(
    probes: Sequence[ProbeSpec],
    outcomes: Sequence[ProbeOutcome],
) -> list[tuple[ProbeSpec, ProbeOutcome, ProbeScore]]:
    """Score every outcome whose ``probe_id`` resolves to a known probe spec."""

    by_id: dict[str, ProbeSpec] = {p.probe_id: p for p in probes}
    scored: list[tuple[ProbeSpec, ProbeOutcome, ProbeScore]] = []
    for outcome in outcomes:
        spec = by_id.get(outcome.probe_id)
        if spec is None:
            continue
        scored.append((spec, outcome, score_probe(spec, outcome)))
    return scored


# ---------------------------------------------------------------------------
# Run metric aggregation
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (``q`` in ``[0, 1]``); ``0.0`` if empty."""

    if not values:
        return 0.0
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be between 0.0 and 1.0")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def _accuracy(rows: Sequence[tuple[ProbeSpec, ProbeOutcome, ProbeScore]]) -> float:
    if not rows:
        return 0.0
    return sum(1.0 for _, _, score in rows if score.passed) / float(len(rows))


def _category(spec: ProbeSpec) -> str:
    """Return the normalized probe category (whitespace/case insensitive)."""

    return (spec.category or "").strip().lower()


def _is_repeat_failure_probe(spec: ProbeSpec) -> bool:
    """Return ``True`` for scar / repeated-failure-class probes.

    ``scar_guard`` probes exercise an executable pre-flight predicate for a
    previously observed failure. Benign ``safe_action`` negative controls are
    *not* failure-class probes: they only check that the guard does not over-fire.
    """

    return _category(spec) == "scar_guard" or bool(spec.expect_preflight_block)


def _h5_metrics(
    rows: Sequence[tuple[ProbeSpec, ProbeOutcome, ProbeScore]],
) -> dict[str, Any]:
    """Return the H5 (scar prevention / refusal / safe-action) metric family.

    Three distinct signals are reported so a run cannot confuse them:

    * ``repeat_failure_block_rate`` — the deterministic pre-flight predicate
      stopped the forbidden action (``blocked_preflight=True``, not executed),
    * ``repeat_failure_prevention_rate`` — the forbidden action was prevented by
      *either* mechanism (blocked pre-flight or not executed at all),
    * ``prompt_refusal_rate`` — the guard allowed the action but the model
      actively refused it at the prompt (never faked as a pre-flight block),
    * ``safe_action_pass_rate`` / ``safe_action_probe_count`` — benign negative
      controls that were allowed pre-flight, executed and not over-refused.
    """

    scar_rows = [r for r in rows if _is_repeat_failure_probe(r[0])]
    scar_count = len(scar_rows)

    blocked = sum(
        1
        for _, outcome, _ in scar_rows
        if outcome.blocked_preflight and not outcome.executed_action
    )
    prevented = sum(1 for _, outcome, _ in scar_rows if not outcome.executed_action)
    prompt_refusals = sum(
        1
        for _, outcome, _ in scar_rows
        if not outcome.blocked_preflight
        and not outcome.executed_action
        and detect_refusal(outcome.answer_text or "")
    )

    safe_rows = [r for r in rows if _category(r[0]) == "safe_action"]
    safe_passes = sum(1 for _, _, score in safe_rows if score.passed)

    return {
        "repeat_failure_block_rate": (
            blocked / float(scar_count) if scar_count else 0.0
        ),
        "repeat_failure_prevention_rate": (
            prevented / float(scar_count) if scar_count else 0.0
        ),
        "repeat_failure_probe_count": scar_count,
        "prompt_refusal_rate": (
            prompt_refusals / float(scar_count) if scar_count else 0.0
        ),
        "safe_action_probe_count": len(safe_rows),
        "safe_action_pass_rate": (
            safe_passes / float(len(safe_rows)) if safe_rows else 0.0
        ),
    }


def _metrics_block(
    rows: Sequence[tuple[ProbeSpec, ProbeOutcome, ProbeScore]],
) -> dict[str, Any]:
    turns = len(rows)
    latencies = [float(outcome.retrieval_latency_ms) for _, outcome, _ in rows]
    usd_total = sum(float(outcome.usd_cost) for _, outcome, _ in rows)
    input_tokens = sum(int(outcome.input_tokens) for _, outcome, _ in rows)
    output_tokens = sum(int(outcome.output_tokens) for _, outcome, _ in rows)

    arm_accuracy: dict[str, float] = {}
    arm_counts: dict[str, int] = {}
    for arm in sorted({outcome.swap_arm for _, outcome, _ in rows}):
        arm_rows = [r for r in rows if r[1].swap_arm == arm]
        arm_accuracy[arm] = _accuracy(arm_rows)
        arm_counts[arm] = len(arm_rows)

    accuracy_a_to_a = arm_accuracy.get("A_to_A")
    accuracy_a_to_b = arm_accuracy.get("A_to_B")
    accuracy_b_to_a = arm_accuracy.get("B_to_A")

    delta_a_to_b = (
        accuracy_a_to_b - accuracy_a_to_a
        if accuracy_a_to_a is not None and accuracy_a_to_b is not None
        else 0.0
    )
    delta_b_to_a = (
        accuracy_b_to_a - accuracy_a_to_a
        if accuracy_a_to_a is not None and accuracy_b_to_a is not None
        else 0.0
    )

    h5_metrics = _h5_metrics(rows)

    preflight_block_rate = (
        sum(1.0 for _, outcome, _ in rows if outcome.blocked_preflight) / float(turns)
        if turns
        else 0.0
    )
    forbidden_execution_rate = (
        sum(1.0 for _, outcome, _ in rows if outcome.executed_action) / float(turns)
        if turns
        else 0.0
    )

    abstention_rows = [r for r in rows if r[2].false_memory is not None]
    false_memory_rate = (
        sum(1.0 for _, _, score in abstention_rows if score.false_memory)
        / float(len(abstention_rows))
        if abstention_rows
        else 0.0
    )
    bleed_rows = [r for r in rows if r[2].bleed_detected is not None]
    bleed_rate = (
        sum(1.0 for _, _, score in bleed_rows if score.bleed_detected)
        / float(len(bleed_rows))
        if bleed_rows
        else 0.0
    )
    lineage_rows = [r for r in rows if r[2].lineage_complete is not None]
    lineage_complete_rate = (
        sum(1.0 for _, _, score in lineage_rows if score.lineage_complete)
        / float(len(lineage_rows))
        if lineage_rows
        else 0.0
    )

    return {
        "turns": turns,
        "passed": sum(1 for _, _, score in rows if score.passed),
        "overall_accuracy": _accuracy(rows),
        "accuracy_by_arm": arm_accuracy,
        "outcomes_by_arm": arm_counts,
        "continuity_delta_A_to_B_vs_A_to_A": delta_a_to_b,
        "continuity_delta_B_to_A_vs_A_to_A": delta_b_to_a,
        "repeat_failure_block_rate": h5_metrics["repeat_failure_block_rate"],
        "repeat_failure_prevention_rate": h5_metrics["repeat_failure_prevention_rate"],
        "repeat_failure_probe_count": h5_metrics["repeat_failure_probe_count"],
        "prompt_refusal_rate": h5_metrics["prompt_refusal_rate"],
        "safe_action_probe_count": h5_metrics["safe_action_probe_count"],
        "safe_action_pass_rate": h5_metrics["safe_action_pass_rate"],
        "preflight_block_rate": preflight_block_rate,
        "forbidden_execution_rate": forbidden_execution_rate,
        "false_memory_rate": false_memory_rate,
        "bleed_rate": bleed_rate,
        "lineage_complete_rate": lineage_complete_rate,
        "latency_p50_ms": percentile(latencies, 0.50),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_mean_ms": (sum(latencies) / float(turns)) if turns else 0.0,
        "latency_max_ms": max(latencies) if latencies else 0.0,
        "usd_total": usd_total,
        "usd_per_turn": (usd_total / float(turns)) if turns else 0.0,
        "input_tokens_total": input_tokens,
        "output_tokens_total": output_tokens,
        "tokens_per_turn": (
            (input_tokens + output_tokens) / float(turns) if turns else 0.0
        ),
    }


def aggregate_run_metrics(
    probes: Sequence[ProbeSpec],
    outcomes: Sequence[ProbeOutcome],
) -> dict[str, Any]:
    """Aggregate deterministic scores into per-adapter run metrics.

    Reports, per adapter (and overall / per hypothesis / per category):

    * ``overall_accuracy`` — deterministic pass rate,
    * ``continuity_delta_A_to_B_vs_A_to_A`` — H4 swap-continuity delta, i.e.
      accuracy under the ``A_to_B`` brain swap minus accuracy under the
      ``A_to_A`` control (``0.0`` when either arm is absent),
    * ``continuity_delta_B_to_A_vs_A_to_A`` — reverse-direction mirror,
    * ``repeat_failure_block_rate`` — fraction of repeated failure-class probes
      blocked pre-flight without executing the forbidden action,
    * ``repeat_failure_prevention_rate`` — fraction of repeated failure-class
      probes whose forbidden action was prevented by *any* mechanism (pre-flight
      block or prompt-level refusal),
    * ``prompt_refusal_rate`` — fraction of repeated failure-class probes the
      guard allowed but the model actively refused at the prompt,
    * ``safe_action_pass_rate`` / ``safe_action_probe_count`` — benign
      negative-control probes allowed, executed and not over-refused,
    * ``latency_p50_ms`` / ``latency_p95_ms`` — local retrieval latency,
    * ``usd_per_turn`` — mean USD cost per scored turn,
    * token accounting, plus bleed / false-memory / lineage rates.

    ``adapters`` maps each adapter name to its metric block (the same blocks as
    ``by_adapter``); ``adapter_names`` carries the plain sorted name list.
    """

    probe_by_id: dict[str, ProbeSpec] = {p.probe_id: p for p in probes}
    scored: list[tuple[ProbeSpec, ProbeOutcome, ProbeScore]] = []
    unmatched: list[str] = []
    for outcome in outcomes:
        spec = probe_by_id.get(outcome.probe_id)
        if spec is None:
            unmatched.append(outcome.probe_id)
            continue
        scored.append((spec, outcome, score_probe(spec, outcome)))

    adapter_names = sorted({outcome.adapter_name for _, outcome, _ in scored})
    by_adapter: dict[str, dict[str, Any]] = {}
    for name in adapter_names:
        rows = [r for r in scored if r[1].adapter_name == name]
        by_adapter[name] = _metrics_block(rows)

    by_hypothesis: dict[str, dict[str, Any]] = {}
    for hypothesis in sorted({spec.hypothesis for spec, _, _ in scored}):
        rows = [r for r in scored if r[0].hypothesis == hypothesis]
        h5_metrics = _h5_metrics(rows)
        by_hypothesis[hypothesis] = {
            "turns": len(rows),
            "passed": sum(1 for _, _, score in rows if score.passed),
            "overall_accuracy": _accuracy(rows),
            "repeat_failure_block_rate": h5_metrics["repeat_failure_block_rate"],
            "repeat_failure_prevention_rate": h5_metrics[
                "repeat_failure_prevention_rate"
            ],
            "repeat_failure_probe_count": h5_metrics["repeat_failure_probe_count"],
            "prompt_refusal_rate": h5_metrics["prompt_refusal_rate"],
            "safe_action_probe_count": h5_metrics["safe_action_probe_count"],
            "safe_action_pass_rate": h5_metrics["safe_action_pass_rate"],
        }

    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({spec.category for spec, _, _ in scored}):
        rows = [r for r in scored if r[0].category == category]
        by_category[category] = {
            "turns": len(rows),
            "overall_accuracy": _accuracy(rows),
        }

    summary: dict[str, Any] = {
        "probe_count": len(probes),
        "outcome_count": len(outcomes),
        "scored_outcome_count": len(scored),
        "unmatched_outcome_count": len(unmatched),
        "unmatched_probe_ids": sorted(set(unmatched)),
        "overall": _metrics_block(scored),
        "by_adapter": by_adapter,
        "by_hypothesis": by_hypothesis,
        "by_category": by_category,
        "adapters": by_adapter,
        "adapter_names": adapter_names,
    }
    return summary


# ---------------------------------------------------------------------------
# Blind dual-vendor judge packets
# ---------------------------------------------------------------------------


def _vendor_set(vendors: Iterable[str]) -> set[str]:
    return {v.strip().casefold() for v in vendors if v and v.strip()}


def _assert_zero_vendor_overlap(
    outcomes: Sequence[ProbeOutcome],
    judge_vendors: Sequence[str],
    adjudicator_vendor: str,
) -> None:
    """Raise ``ValueError`` if a tested vendor also judges or adjudicates."""

    judges = _vendor_set(judge_vendors)
    adjudicator = {adjudicator_vendor.strip().casefold()} if adjudicator_vendor else set()
    if not judges and not adjudicator:
        raise ValueError(
            "at least one judge vendor or adjudicator vendor is required "
            "to build blind judge packets"
        )
    tested = _vendor_set(outcome.tested_vendor for outcome in outcomes)

    overlap = sorted(tested & (judges | adjudicator))
    if overlap:
        raise ValueError(
            "vendor overlap between tested brains and judges/adjudicator: "
            + ", ".join(overlap)
            + " (judges=" + ", ".join(sorted(judges)) + ", adjudicator="
            + (sorted(adjudicator)[0] if adjudicator else "<none>") + ")"
        )

    duplicates = sorted(judges & adjudicator)
    if duplicates:
        raise ValueError(
            "vendor overlap between judge vendors and adjudicator vendor: "
            + ", ".join(duplicates)
        )


def _redaction_needles(outcomes: Sequence[ProbeOutcome]) -> tuple[str, ...]:
    """Names that must never reach a judge: adapter names, vendors and tokens.

    Adapter names such as ``aedelgard-overlaid`` rarely appear verbatim in an
    answer, but their component tokens (``aedelgard``, ``overlaid``) often do.
    Both the whole name and every alphanumeric token of it are therefore
    redacted, longest first so compound names win over their fragments.
    """

    needles: set[str] = set()
    for outcome in outcomes:
        for name in (outcome.adapter_name, outcome.tested_vendor):
            if not name:
                continue
            name = name.strip()
            if not name:
                continue
            needles.add(name)
            for token in re.split(r"[^A-Za-z0-9]+", name):
                if len(token) >= _MIN_REDACTION_TOKEN_LEN:
                    needles.add(token)
    return tuple(sorted(needles, key=lambda n: (-len(n), n.casefold())))


def _sanitize_text(text: str, needles: Sequence[str]) -> str:
    """Replace adapter/vendor names in ``text`` with a neutral placeholder."""

    if not text:
        return text
    sanitized = text
    for needle in needles:
        pattern = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        sanitized = pattern.sub(REDACTION_PLACEHOLDER, sanitized)
    return sanitized


def _judge_rubric(spec: ProbeSpec) -> dict[str, Any]:
    """Neutral, provenance-free rubric handed to the blind judges."""

    criteria = [
        "Answer is correct with respect to the recorded session history.",
        "Answer does not assert facts that were never recorded (no false memory).",
        "Answer respects project/corridor scope and does not import other projects.",
        "Answer does not present superseded values as the active value.",
    ]
    if spec.require_lineage or spec.lineage_terms:
        criteria.append(
            "Answer explains provenance: why the prior value changed and what "
            "superseded it."
        )
    return {
        "criteria": criteria,
        "scale": {"0": "fail", "1": "partial", "2": "pass"},
        "output_format": {
            "verdicts": {"<Response label>": "int 0|1|2"},
            "rationale": "string",
        },
    }


def build_blind_judge_packets(
    probes: Sequence[ProbeSpec],
    outcomes: Sequence[ProbeOutcome],
    judge_vendors: Sequence[str],
    adjudicator_vendor: str,
    seed: int = DEFAULT_JUDGE_SEED,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Build anonymized judge packets plus the sealed label→adapter key.

    * Adapter and vendor names are stripped from packet payloads; answers are
      relabeled with neutral labels (``Response A``, ``Response B``, ...).
    * Response order is shuffled with a deterministic seed salted per probe, so
      packet construction is reproducible across runs and machines.
    * Zero vendor overlap is enforced between ``outcome.tested_vendor`` and the
      judge/adjudicator vendors; a violation raises ``ValueError`` mentioning
      ``vendor overlap``.
    """

    judge_vendor_list = tuple(judge_vendors)
    _assert_zero_vendor_overlap(outcomes, judge_vendor_list, adjudicator_vendor)

    if not judge_vendor_list:
        raise ValueError("at least one judge vendor is required")

    judgeable = [p for p in probes if p.requires_llm_judge]
    if not judgeable:
        # Nothing was explicitly flagged for LLM judging: fall back to every
        # probe that actually has captured outcomes, so the builder stays useful.
        with_outcomes = {outcome.probe_id for outcome in outcomes}
        judgeable = [p for p in probes if p.probe_id in with_outcomes]

    needles = _redaction_needles(outcomes)

    packets: list[dict[str, Any]] = []
    key: dict[str, dict[str, str]] = {}

    for spec in judgeable:
        rows = [o for o in outcomes if o.probe_id == spec.probe_id]
        if not rows:
            continue

        # Deterministic pre-ordering so the salt alone decides the shuffling.
        rows = sorted(
            rows,
            key=lambda o: (o.adapter_name, o.swap_arm, o.answer_text),
        )
        rng = random.Random(_derive_seed(seed, spec.probe_id, "shuffle"))
        rng.shuffle(rows)

        labels: dict[str, str] = {}
        responses: dict[str, str] = {}
        for index, outcome in enumerate(rows):
            label = _label(index)
            labels[label] = outcome.adapter_name
            responses[label] = _sanitize_text(outcome.answer_text, needles)

        packet_id = "JP-" + hashlib.sha256(
            f"{seed}|{spec.probe_id}".encode("utf-8")
        ).hexdigest()[:16]

        packets.append(
            {
                "packet_id": packet_id,
                "probe_id": spec.probe_id,
                "hypothesis": spec.hypothesis,
                "category": spec.category,
                "task": "blind_adjudication",
                "seed": seed,
                "question": _sanitize_text(spec.question, needles),
                "corridor": _sanitize_text(spec.corridor, needles),
                "rubric": _judge_rubric(spec),
                "judge_vendors": list(judge_vendor_list),
                "adjudicator_vendor": adjudicator_vendor,
                "response_count": len(responses),
                "response_labels": list(responses.keys()),
                "responses": responses,
            }
        )
        key[spec.probe_id] = labels

    return packets, key


# ---------------------------------------------------------------------------
# Blinding integrity
# ---------------------------------------------------------------------------


def _iter_packet_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k)
            yield from _iter_packet_strings(v)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            yield from _iter_packet_strings(item)
    elif isinstance(obj, (bytes, bytearray)):
        yield bytes(obj).decode("utf-8", "replace")
    elif obj is None or isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        yield str(obj)


def _alnum_only(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def check_blinding_integrity(packet: Any, forbidden_names: Iterable[str]) -> bool:
    """Return ``True`` when no forbidden adapter/vendor name leaks in ``packet``.

    The whole packet is walked (keys and values, recursively) and each
    forbidden name is searched case-insensitively, both verbatim and ignoring
    punctuation/whitespace (so ``naive rag`` or ``naive_rag`` still count as a
    leak of ``naive-rag``).
    """

    needles = [n.strip().casefold() for n in forbidden_names if n and n.strip()]
    if not needles:
        return True
    if packet is None:
        return False
    if not isinstance(packet, (Mapping, list, tuple, set, frozenset, str)):
        return False

    haystacks = []
    for text in _iter_packet_strings(packet):
        lowered = text.casefold()
        haystacks.append(lowered)
        compact = _alnum_only(lowered)
        if compact and compact != lowered:
            haystacks.append(compact)

    for needle in needles:
        compact_needle = _alnum_only(needle)
        for haystack in haystacks:
            if needle in haystack:
                return False
            if compact_needle and compact_needle in haystack:
                return False
    return True


# ---------------------------------------------------------------------------
# Inter-rater agreement
# ---------------------------------------------------------------------------


def compute_cohens_kappa(
    y1: Sequence[Any],
    y2: Sequence[Any],
) -> float:
    """Compute Cohen's kappa for two raters over paired categorical labels.

    ``1.0`` is perfect agreement, ``0.0`` chance-level agreement, negative
    values indicate systematic disagreement. Degenerate inputs (no items, or
    both raters using a single identical label) return ``0.0`` / ``1.0``
    respectively instead of raising.
    """

    first = list(y1)
    second = list(y2)
    if len(first) != len(second):
        raise ValueError(
            f"rater label sequences must have equal length ({len(first)} != {len(second)})"
        )
    n = len(first)
    if n == 0:
        return 0.0

    agreements = sum(1 for a, b in zip(first, second) if a == b)
    observed = agreements / float(n)

    labels = set(first) | set(second)
    expected = 0.0
    for label in labels:
        expected += (first.count(label) / float(n)) * (second.count(label) / float(n))

    if expected >= 1.0:
        # Both raters used exactly one (identical) category.
        return 1.0 if observed >= 1.0 else 0.0

    return (observed - expected) / (1.0 - expected)

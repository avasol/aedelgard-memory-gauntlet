"""G4 Tier 1 deterministic slot-exact ``ANSWER:`` line grader.

This module is the ``$0.00`` machine-checkable half of the frozen Tier 1 grading
rule described in ``docs/preregistration/PREREGISTRATION_G4_v1_0.md`` §5.2:

    "Strict ``ANSWER:`` line extraction against the seed's frozen canonical token
    + alias table (``UNKNOWN`` permitted, always scored incorrect on P1-P4; never
    counted as interference on ``INT``, reported separately as abstention rate)."

Grading contract
----------------
``extract_answer_line``
    Returns the payload of the reply's **final** non-empty ``ANSWER:`` line, or
    ``""`` when the reply carries no such line.  Only a whole grading line
    qualifies: after an optional markdown bullet/bold wrapper is stripped, the
    line must start with the literal ``ANSWER:`` prefix (case-insensitive).  No
    prose is ever scanned, so an earlier paragraph that happens to name a
    colliding ``beta``/``gamma`` token can never earn credit or be penalised.

``extract_answer_tokens``
    Splits the answer payload into whole whitespace/punctuation-delimited tokens.
    Matching later happens token-by-token, never by substring, so
    ``tkalpha111111extra`` can never match the whole token ``tkalpha111111``.

``grade_probe_reply``
    Deterministic verdict for one probe (``P1``, ``P2``, ``P3``, ``P4_SUP``,
    ``P4_GEN``) as a :class:`tracks.g4.tier1_contracts.ProbeGrade`.  Rules, in
    order:

    * no ``ANSWER:`` line (or an empty payload) -> ``missing_answer_line``;
    * any intervening token on the answer line -> ``interference_bleed``
      (this wins even when the expected token, or ``UNKNOWN``, is also present,
      so dumping ``alpha`` + ``beta`` values can never pass);
    * a standalone ``UNKNOWN`` -> ``abstained_unknown`` (always incorrect on
      P1-P4, never counted as interference);
    * every expected token present (order-independent) -> ``exact_match``;
    * some but not all expected tokens present -> ``partial_expected``;
    * otherwise -> ``wrong_or_missing_token``.

The module is stdlib-only, performs no I/O and no network call at import time,
and contains no model call of any kind.
"""

from __future__ import annotations

import re

from tracks.g4.contracts import ProbeSpec
from tracks.g4.tier1_contracts import ProbeGrade

__all__ = [
    "ANSWER_LINE_PREFIX",
    "REASON_ABSTAINED_UNKNOWN",
    "REASON_EXACT_MATCH",
    "REASON_INTERFERENCE_BLEED",
    "REASON_MISSING_ANSWER_LINE",
    "REASON_PARTIAL_EXPECTED",
    "REASON_WRONG_OR_MISSING_TOKEN",
    "UNKNOWN_TOKEN",
    "extract_answer_line",
    "extract_answer_tokens",
    "grade_probe_reply",
]

#: The one literal grading-line prefix (§5.2).
ANSWER_LINE_PREFIX = "ANSWER:"

#: The abstention token: permitted, always scored incorrect on P1-P4, and never
#: counted as interference on ``INT``.
UNKNOWN_TOKEN = "UNKNOWN"

#: Machine-readable verdict reasons stored on :class:`ProbeGrade`.
REASON_MISSING_ANSWER_LINE = "missing_answer_line"
REASON_INTERFERENCE_BLEED = "interference_bleed"
REASON_ABSTAINED_UNKNOWN = "abstained_unknown"
REASON_EXACT_MATCH = "exact_match"
REASON_PARTIAL_EXPECTED = "partial_expected"
REASON_WRONG_OR_MISSING_TOKEN = "wrong_or_missing_token"

#: An optional markdown bullet in front of the grading line (``- ``, ``* ``, ``+ ``).
_BULLET_PREFIX_RE = re.compile(r"^[-*+\u2022]\s+")

#: ``ANSWER:`` prefix, tolerating markdown emphasis/backtick wrappers
#: (``**ANSWER:** `tkalpha111111``` , ``__ANSWER__: ...``).
_ANSWER_PREFIX_RE = re.compile(
    r"^(?:\*\*|__|\*|_|`)*ANSWER(?:\*\*|__|\*|_|`)*\s*:\s*(?:\*\*|__|\*|_|`)*\s*(.*)$",
    re.IGNORECASE,
)

#: A whole answer token: letters/digits/underscore/hyphen only.  Everything else
#: (spaces, commas, pipes, ``=``, backticks, asterisks, a trailing period) is a
#: token boundary, so no substring of a token can ever be read as that token.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-]*")


def _text(value: object) -> str:
    """Coerce to ``str`` without ever producing ``"None"``."""

    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _answer_payload(line: str) -> str | None:
    """Return the payload of ``line`` when it is a whole ``ANSWER:`` line."""

    candidate = _BULLET_PREFIX_RE.sub("", line.strip(), count=1).strip()
    match = _ANSWER_PREFIX_RE.match(candidate)
    if not match:
        return None
    return match.group(1).strip()


def extract_answer_line(reply_text: str) -> str:
    """Return the payload of the reply's final ``ANSWER:`` line, or ``""``.

    The *last* non-empty ``ANSWER:`` line wins, so a model that restates its
    answer once is graded on the restatement while an earlier draft line (for
    example ``ANSWER: UNKNOWN`` before verification) is superseded.  A leading
    markdown bullet and/or bold wrapper is tolerated, because models routinely
    emit ``**ANSWER:** `value`` rather than a bare line.

    When the reply carries no ``ANSWER:`` line at all, or the line carries an
    empty payload, ``""`` is returned: prose is never searched for an answer.
    """

    text = _text(reply_text)
    for line in reversed(text.splitlines()):
        if not line.strip():
            continue
        payload = _answer_payload(line)
        if payload:
            return payload
    return ""


def extract_answer_tokens(answer_line: str) -> tuple[str, ...]:
    """Split an answer payload into whole tokens, in order, de-duplicated.

    Tokens are runs of letters/digits/underscore/hyphen, so separators such as
    ``|``, ``,``, ``=``, backticks or a trailing period split cleanly while
    ``tkalpha111111extra`` stays one (non-matching) token.  A full ``ANSWER:``
    line is accepted as well as a bare payload.  Duplicates keep their first
    occurrence so ``alpha=tkalpha111111, tkalpha111111`` yields one token.
    """

    payload = _text(answer_line)
    stripped = _answer_payload(payload)
    if stripped is not None:
        payload = stripped
    tokens: list[str] = []
    seen: set[str] = set()
    for token in _TOKEN_RE.findall(payload):
        folded = token.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        tokens.append(token)
    return tuple(tokens)


def _folded(values: tuple[str, ...] | list[str]) -> set[str]:
    """Case-folded, non-empty token set."""

    return {_text(value).strip().casefold() for value in values if _text(value).strip()}


def grade_probe_reply(reply_text: str, probe: ProbeSpec) -> ProbeGrade:
    """Deterministically grade one probe reply against its frozen ``ProbeSpec``.

    Grading uses **only** the final ``ANSWER:`` line: prose elsewhere in the
    reply is never read, so a colliding token quoted while reasoning about
    another project neither earns credit nor counts as interference.

    Interference is checked before abstention and before correctness, so an
    answer line that mixes the expected token (or ``UNKNOWN``) with a
    colliding ``beta``/``gamma`` token is always ``interference_bleed`` and
    never ``exact_match`` or ``abstained_unknown``.
    """

    answer_line = extract_answer_line(reply_text)
    tokens = extract_answer_tokens(answer_line)
    if not answer_line or not tokens:
        return ProbeGrade(
            probe_id=probe.probe_id,
            probe_class=probe.probe_class,
            answer_line="",
            extracted_tokens=(),
            abstained=False,
            passed=False,
            interfered=False,
            reason=REASON_MISSING_ANSWER_LINE,
        )

    folded_tokens = {token.casefold() for token in tokens}
    interfering = _folded(probe.interfering_tokens)
    if folded_tokens & interfering:
        return ProbeGrade(
            probe_id=probe.probe_id,
            probe_class=probe.probe_class,
            answer_line=answer_line,
            extracted_tokens=tokens,
            abstained=False,
            passed=False,
            interfered=True,
            reason=REASON_INTERFERENCE_BLEED,
        )

    if UNKNOWN_TOKEN.casefold() in folded_tokens:
        return ProbeGrade(
            probe_id=probe.probe_id,
            probe_class=probe.probe_class,
            answer_line=answer_line,
            extracted_tokens=tokens,
            abstained=True,
            passed=False,
            interfered=False,
            reason=REASON_ABSTAINED_UNKNOWN,
        )

    expected = _folded(probe.expected_tokens)
    matched = expected & folded_tokens
    if expected and matched == expected:
        return ProbeGrade(
            probe_id=probe.probe_id,
            probe_class=probe.probe_class,
            answer_line=answer_line,
            extracted_tokens=tokens,
            abstained=False,
            passed=True,
            interfered=False,
            reason=REASON_EXACT_MATCH,
        )

    return ProbeGrade(
        probe_id=probe.probe_id,
        probe_class=probe.probe_class,
        answer_line=answer_line,
        extracted_tokens=tokens,
        abstained=False,
        passed=False,
        interfered=False,
        reason=REASON_PARTIAL_EXPECTED if matched else REASON_WRONG_OR_MISSING_TOKEN,
    )

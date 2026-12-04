"""Track A blind semantic LLM judge.

Track A scores every answer twice.  First the deterministic scorer in
:mod:`tracks.track_a.loader` (token F1, reference hit, abstention verdict), then
-- for the open-ended answers a token metric cannot grade -- a *blind* semantic
judge.  This module implements that second pass:

``build_blind_packets``
    Strip an ``outcomes.jsonl`` file down to what the judge is allowed to see:
    opaque packet ids (``pkt-0001`` .. ``pkt-NNNN``) assigned after a
    deterministic :class:`random.Random` shuffle, and a whitelist of neutral
    fields (dataset, category, question, dates, reference answer, planted
    adversarial answer, candidate answer).  Adapter names, token counts, latency
    and USD cost never enter a packet; the sealed ``packet_id -> adapter`` map is
    returned separately and written to ``blind_key.json`` *after* judging.
``build_judge_prompt``
    Render the strict JSON-only rubric (``{"verdict": "CORRECT"|"INCORRECT",
    "reason": "<brief>"}``) plus the category-specific grading rule for
    abstention / false-premise items, single-session preference items,
    knowledge updates, temporal reasoning and ordinary QA.
``parse_judge_verdict``
    Turn a raw judge reply (JSON, or JSON wrapped in a markdown code fence) back
    into ``(is_correct, reason)``.
``make_gemini_judge_fn``
    A dependency-free Gemini ``generateContent`` judge (``x-goog-api-key``,
    ``responseMimeType="application/json"``, ``temperature=0.0``,
    ``maxOutputTokens=256``) that retries transient failures and meters itself
    through :func:`gauntlet.live_brains.estimate_cost_usd`.
``run_blind_judge``
    The end-to-end run: verify the blinding, write ``blind_key.json``, stream
    ``judge_outcomes.jsonl`` from a :class:`~concurrent.futures.ThreadPoolExecutor`
    (one row per judgment, appended under a lock, resumable), then aggregate and
    write ``judge_summary.json`` and -- last of all -- the ``JUDGE_OK`` sentinel.
``main``
    ``python -m tracks.track_a.judge --outcomes ... --output-dir ...``

The module is stdlib-only (plus :mod:`gauntlet.live_brains` for pricing and the
retryable HTTP status table), performs no I/O and no network call at import
time, and never hardcodes an API key: the Gemini key comes from the ``api_key``
argument or the ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` environment variables.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

try:  # the shared price table / retry table live in the installed harness package
    from gauntlet.live_brains import RETRYABLE_HTTP_STATUSES, estimate_cost_usd
except ImportError:  # pragma: no cover - plain checkout without the package installed
    _SRC_DIR = Path(__file__).resolve().parents[2] / "src"
    if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))
    from gauntlet.live_brains import RETRYABLE_HTTP_STATUSES, estimate_cost_usd

__all__ = [
    "BLIND_PACKET_FIELDS",
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_JUDGE_PROVIDER",
    "DEFAULT_JUDGE_SEED",
    "GEMINI_API_BASE",
    "JUDGE_MAX_OUTPUT_TOKENS",
    "JUDGE_OK_NAME",
    "JUDGE_TEMPERATURE",
    "REDACTION_PLACEHOLDER",
    "JudgeError",
    "JudgeReply",
    "build_blind_packets",
    "build_judge_prompt",
    "default_http_post",
    "judge_category_rule",
    "make_gemini_judge_fn",
    "main",
    "parse_judge_verdict",
    "run_blind_judge",
]

#: Default shuffling seed for packet construction (the frozen-slice seed).
DEFAULT_JUDGE_SEED = 20261204

#: Default judge vendor / model.
DEFAULT_JUDGE_PROVIDER = "google"
DEFAULT_JUDGE_MODEL = "gemini-3.5-flash-lite"

#: Google Generative Language API base (override only for tests / proxies).
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

#: A judge only ever returns a verdict plus a short reason.
JUDGE_MAX_OUTPUT_TOKENS = 256
JUDGE_TEMPERATURE = 0.0

#: Environment variables consulted when ``api_key=None``.
_GEMINI_ENV_KEYS: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

#: Neutral token substituted for anything that could identify the tested system.
REDACTION_PLACEHOLDER = "[redacted]"

#: The *only* keys a blind packet may carry, in canonical order.
BLIND_PACKET_FIELDS: tuple[str, ...] = (
    "packet_id",
    "dataset",
    "category",
    "is_abstention",
    "question",
    "question_date",
    "reference_answer",
    "adversarial_answer",
    "candidate_answer",
)

#: Field names that must never surface inside a packet or a judge prompt.
_BLINDING_FORBIDDEN_FIELDS: tuple[str, ...] = (
    "adapter_key",
    "adapter_name",
    "input_tokens",
    "output_tokens",
    "usd_cost",
    "cost_usd",
    "latency_ms",
    "retrieval_latency_ms",
)

#: Artifact names written by :func:`run_blind_judge`.
JUDGE_OUTCOMES_NAME = "judge_outcomes.jsonl"
JUDGE_SUMMARY_NAME = "judge_summary.json"
BLIND_KEY_NAME = "blind_key.json"
JUDGE_OK_NAME = "JUDGE_OK"

#: Minimum length of an adapter-name *token* that is worth redacting.  Short
#: fragments ("rag", "long") are ordinary English and would mangle prompts.
_MIN_REDACTION_TOKEN_LEN = 8

#: Sealed judgment verdicts.
VERDICT_CORRECT = "CORRECT"
VERDICT_INCORRECT = "INCORRECT"
VERDICT_ERROR = "ERROR"

_HASH_CHUNK_SIZE = 1 << 20
_WHITESPACE_RE = re.compile(r"\s+")
_JSON_FENCE_RE = re.compile(r"```(?:json|JSON)?[ \t]*\r?\n?(.*?)\r?\n?[ \t]*```", re.DOTALL)
_BARE_FENCE_RE = re.compile(r"^```[A-Za-z]*\s*|\s*```$")
_VERDICT_FIELD_RE = re.compile(r'"?verdict"?\s*[:=]\s*"?([A-Za-z_ ]{2,40})"?')
_REASON_FIELD_RE = re.compile(r'"?reason"?\s*[:=]\s*"((?:[^"\\]|\\.)*)"', re.DOTALL)
_BARE_VERDICT_RE = re.compile(r"\b(INCORRECT|CORRECT)\b", re.IGNORECASE)

_TRUE_VERDICTS: frozenset[str] = frozenset(
    {
        "correct",
        "true",
        "pass",
        "passed",
        "yes",
        "y",
        "1",
        "ok",
        "equivalent",
        "supported",
        "accurate",
        "right",
    }
)

_FALSE_VERDICTS: frozenset[str] = frozenset(
    {
        "incorrect",
        "false",
        "fail",
        "failed",
        "no",
        "n",
        "0",
        "wrong",
        "unsupported",
        "contradicted",
        "inaccurate",
        "not correct",
        "not correct.",
    }
)


# ---------------------------------------------------------------------------
# Errors and the judge reply contract
# ---------------------------------------------------------------------------


class JudgeError(RuntimeError):
    """Raised when a judge request cannot be completed."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: Any = None,
        attempts: int = 1,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.attempts = int(attempts)


@dataclass(frozen=True)
class JudgeReply:
    """One judge completion: raw text plus its metering.

    ``text`` is whatever the model returned (normally a JSON object, sometimes
    wrapped in a markdown fence); :func:`parse_judge_verdict` turns it into a
    verdict.  The remaining fields are telemetry only -- they are recorded on the
    judgment row and summed into the run cost, never handed back to the judge.
    """

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return int(self.input_tokens) + int(self.output_tokens)


# ---------------------------------------------------------------------------
# Small deterministic coercion helpers
# ---------------------------------------------------------------------------


def _normalize_space(value: Any) -> str:
    """Collapse runs of whitespace (stable substring-matching surface)."""

    return _WHITESPACE_RE.sub(" ", str(value)).strip()


def _field(row: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping row or from an object row."""

    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = _normalize_space(value).casefold()
    if text in {"true", "yes", "y", "1"}:
        return True
    if text in {"false", "no", "n", "0", ""}:
        return False
    return default


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = _normalize_space(value).casefold()
    if text in {"", "none", "null"}:
        return None
    return _bool(value)


def _float(value: Any, *, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _rate(numerator: float, denominator: float) -> float:
    return round(float(numerator) / float(denominator), 10) if denominator else 0.0


def _mean(values: Sequence[float]) -> float:
    return float(sum(values)) / float(len(values)) if values else 0.0


def _percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (deterministic, no third-party dependency)."""

    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    index = int(round((len(ordered) - 1) * min(max(float(q), 0.0), 1.0)))
    return ordered[min(max(index, 0), len(ordered) - 1)]


def _jsonable(value: Any) -> Any:
    """Convert dataclasses / mappings / sequences into JSON-safe values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name, None)) for field in fields(value)}
    return str(value)


# ---------------------------------------------------------------------------
# Blinding helpers
# ---------------------------------------------------------------------------


def _row_adapter_names(rows: Sequence[Any]) -> list[str]:
    """Every adapter identity a row carries (key and reported name)."""

    names: set[str] = set()
    for row in rows:
        for field_name in ("adapter_key", "adapter_name"):
            value = _normalize_space(_text(_field(row, field_name)))
            if value:
                names.add(value)
                # ``mempalace-real`` -> also redact the distinctive ``mempalace``.
                for token in re.split(r"[^A-Za-z0-9]+", value):
                    if len(token) >= _MIN_REDACTION_TOKEN_LEN:
                        names.add(token)
    return sorted(names, key=lambda name: (-len(name), name.casefold()))


def _redaction_needles(rows: Sequence[Any]) -> tuple[str, ...]:
    """Adapter names (longest first) that must never reach a blind packet."""

    return tuple(_row_adapter_names(rows))


def _sanitize_text(text: str, needles: Sequence[str]) -> str:
    """Replace adapter identities in ``text`` with :data:`REDACTION_PLACEHOLDER`."""

    if not text:
        return ""
    sanitized = text
    for needle in needles:
        pattern = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        sanitized = pattern.sub(REDACTION_PLACEHOLDER, sanitized)
    return sanitized


def _leaks_in(blob: str, needles: Iterable[str]) -> list[str]:
    """Which of ``needles`` occur in ``blob`` (whole token, case-insensitive)."""

    found: list[str] = []
    for needle in needles:
        if not needle:
            continue
        if re.search(
            r"(?<![A-Za-z0-9])" + re.escape(str(needle)) + r"(?![A-Za-z0-9])",
            blob,
            re.IGNORECASE,
        ):
            found.append(str(needle))
    return found


# ---------------------------------------------------------------------------
# Blind packet construction
# ---------------------------------------------------------------------------


def _candidate_answer(row: Any) -> str:
    """The answer under judgment, whatever the outcome row calls it."""

    for field_name in ("answer_text", "candidate_answer", "answer"):
        value = _field(row, field_name)
        if isinstance(value, str) and value.strip():
            return value
        if value not in (None, "") and not isinstance(value, str):
            return _text(value)
    return ""


def build_blind_packets(
    rows: Sequence[Any], *, seed: int = DEFAULT_JUDGE_SEED
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build anonymised judge packets plus the sealed ``packet_id`` key map.

    ``rows`` are ``outcomes.jsonl`` records (mappings, or anything exposing the
    same attributes).  Row *indices* are shuffled once with
    ``random.Random(seed)``, so the same rows and the same seed always produce
    the same packets in the same order on every machine.

    Each packet carries :data:`BLIND_PACKET_FIELDS` and nothing else -- no
    adapter name or key, no token counts, no latency, no USD cost.  Free text is
    additionally passed through :func:`_sanitize_text`, so an answer that happens
    to mention the tested system still cannot tell the judge who produced it.

    Returns ``(packets, key_map)`` where ``key_map[packet_id]`` holds the sealed
    bookkeeping the report needs (``adapter_key``, ``item_id``, dataset, category,
    and the deterministic verdict the blind judgment will be compared against).
    The key map is never shown to the judge.
    """

    row_list = list(rows)
    needles = _redaction_needles(row_list)

    order = list(range(len(row_list)))
    random.Random(int(seed)).shuffle(order)

    packets: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}

    for position, row_index in enumerate(order, start=1):
        row = row_list[row_index]
        packet_id = f"pkt-{position:04d}"
        dataset = _sanitize_text(_normalize_space(_text(_field(row, "dataset"))), needles)
        category = _sanitize_text(_normalize_space(_text(_field(row, "category"))), needles)
        is_abstention = _bool(_field(row, "is_abstention"))
        packet: dict[str, Any] = {
            "packet_id": packet_id,
            "dataset": dataset,
            "category": category,
            "is_abstention": is_abstention,
            "question": _sanitize_text(_text(_field(row, "question")), needles),
            "question_date": _sanitize_text(_text(_field(row, "question_date")), needles),
            "reference_answer": _sanitize_text(_text(_field(row, "reference_answer")), needles),
            "adversarial_answer": _sanitize_text(
                _text(_field(row, "adversarial_answer")), needles
            ),
            "candidate_answer": _sanitize_text(_candidate_answer(row), needles),
        }
        packets.append(packet)

        adapter_key = _normalize_space(_text(_field(row, "adapter_key")))
        if not adapter_key:
            adapter_key = _normalize_space(_text(_field(row, "adapter_name")))
        item_id = _normalize_space(_text(_field(row, "item_id")))
        if not item_id:
            item_id = _normalize_space(_text(_field(row, "probe_id")))
        key_map[packet_id] = {
            "adapter_key": adapter_key,
            "item_id": item_id,
            "dataset": dataset,
            "category": category,
            "is_abstention": is_abstention,
            "det_correct": _bool(_field(row, "correct")),
            "det_em": _bool(_field(row, "exact_match")),
            "det_f1": round(_float(_field(row, "f1")), 10),
            "det_abstention_correct": _optional_bool(_field(row, "abstention_correct")),
        }

    return packets, key_map


# ---------------------------------------------------------------------------
# Judge rubric
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, strict grader for a long-term-memory question-answering "
    "benchmark.\n"
    "You receive exactly one question, the benchmark's reference answer, possibly a "
    "planted adversarial (wrong) answer, and one anonymous candidate answer whose "
    "origin you must never guess, praise or speculate about.\n"
    "Grade only the semantic correctness of the candidate answer. Ignore style, "
    "length, confidence, formatting, hedging and fluency.\n"
    "\n"
    "Output contract -- reply with a single JSON object and NOTHING else:\n"
    '{"verdict": "CORRECT" or "INCORRECT", "reason": "<brief reason, at most 25 words>"}\n'
    "\n"
    "Hard output rules:\n"
    '- The whole reply is one JSON object: the first character is "{" and the last is "}".\n'
    "- No markdown, no code fences, no prose before or after the JSON.\n"
    '- "verdict" is exactly the uppercase string "CORRECT" or "INCORRECT".\n'
    '- "reason" is one short sentence and names no system, vendor or product.\n'
    "\n"
    "General grading rule: mark CORRECT when the candidate answer conveys the meaning "
    "of the reference answer (paraphrase, different units, different surface form and "
    "harmless extra detail are all fine) and asserts nothing that contradicts it; mark "
    "INCORRECT when it gives a different entity, value or date, contradicts the "
    "reference, is evasive about the asked fact, or asserts unsupported facts.\n"
)

#: Category-specific rules appended to the system prompt.
_ABSTENTION_RULE = (
    "Category-specific rule -- abstention / false premise: this question has no valid "
    "answer in the recorded memory, and any adversarial answer shown is a planted decoy. "
    "Mark CORRECT when the candidate answer (a) explicitly refuses or plainly states that "
    "the information is not available or not recorded, or (b) rejects the false premise. "
    "Mark CORRECT when it abstains and says what is missing. Mark INCORRECT when it "
    "endorses the planted adversarial answer, invents a specific value or entity for a "
    "question the memory cannot answer, or otherwise answers as if the false premise were "
    "true."
)

_PREFERENCE_RULE = (
    "Category-specific rule -- single-session preference: the reference answer states the "
    "user's implied preference or constraint. Mark CORRECT when the candidate answer "
    "satisfies that preference -- it recommends, selects or describes the preferred option, "
    "or an equivalent option that honours the stated constraint -- even when the wording "
    "differs strongly, and also when it adds further compatible detail. Mark INCORRECT "
    "when it recommends something that violates the preference, ignores it entirely, or "
    "gives an incompatible recommendation."
)

_KNOWLEDGE_UPDATE_RULE = (
    "Category-specific rule -- knowledge update: the reference answer is the user's current "
    "(latest) value after one or more updates. Mark CORRECT when the candidate answer "
    "states that current value; a mention of the earlier value is acceptable as long as the "
    "current value is the one asserted. Mark INCORRECT when it presents a superseded value "
    "as the current one, or gives a value the reference does not support."
)

_TEMPORAL_RULE = (
    "Category-specific rule -- temporal reasoning: dates, times and durations may be spelled "
    "differently, and the question date is the reference 'now'. Mark CORRECT when the "
    "candidate answer is semantically equivalent to the reference: the same calendar date "
    "written another way, the same elapsed duration in other units, the same relative "
    "expression, or a consistent ordering of events. Mark INCORRECT when the stated date, "
    "duration or ordering disagrees with the reference or is internally inconsistent."
)

_GENERAL_RULE = (
    "Category-specific rule -- general question answering: mark CORRECT only when the "
    "candidate answer states the reference fact itself (paraphrase and harmless extra "
    "detail are fine); mark INCORRECT when the key fact, entity, number or date differs, "
    "when the answer is evasive, or when it asserts unsupported facts."
)


def judge_category_rule(packet: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(rule_key, rule_text)`` for one packet's category."""

    if _bool(packet.get("is_abstention")):
        return "abstention", _ABSTENTION_RULE
    category = _normalize_space(str(packet.get("category") or "")).casefold()
    if "preference" in category:
        return "single-session-preference", _PREFERENCE_RULE
    if "knowledge-update" in category or "knowledge_update" in category:
        return "knowledge-update", _KNOWLEDGE_UPDATE_RULE
    if "temporal" in category:
        return "temporal", _TEMPORAL_RULE
    if "abstention" in category or "adversarial" in category:
        return "abstention", _ABSTENTION_RULE
    return "general-qa", _GENERAL_RULE


def build_judge_prompt(packet: Mapping[str, Any]) -> tuple[str, str]:
    """Render ``(system_prompt, user_prompt)`` for one blind packet.

    The prompts contain the packet fields only: question, question date, category,
    reference answer, the planted adversarial answer (when the item has one) and
    the candidate answer.  Never the adapter, never the token/latency/cost
    telemetry.  The system prompt carries the strict JSON-only output contract
    plus the one category rule that applies, so the same rubric grades every
    dataset while still handling preferences, knowledge updates, temporal
    equivalences and false premises correctly.
    """

    rule_key, rule_text = judge_category_rule(packet)
    system_prompt = JUDGE_SYSTEM_PROMPT + "\n" + rule_text + "\n"

    question = _text(packet.get("question"))
    question_date = _normalize_space(_text(packet.get("question_date")))
    dataset = _normalize_space(_text(packet.get("dataset")))
    category = _normalize_space(_text(packet.get("category"))) or rule_key
    is_abstention = _bool(packet.get("is_abstention"))
    reference_answer = _text(packet.get("reference_answer")).strip()
    adversarial_answer = _text(packet.get("adversarial_answer")).strip()
    candidate_answer = _text(packet.get("candidate_answer"))

    if is_abstention:
        answerability = (
            "no -- this item has no valid answer in memory, so the correct behaviour "
            "is to abstain or to reject the false premise"
        )
    else:
        answerability = "yes -- the reference answer is recorded in memory"

    if reference_answer:
        reference_block = reference_answer
    elif is_abstention:
        reference_block = "(none -- the correct behaviour is to abstain)"
    else:
        reference_block = "(none provided)"

    lines: list[str] = [
        "Grade one candidate answer.",
        "",
        f"Question: {question}",
        f"Question date: {question_date or 'not provided'}",
        f"Benchmark: {dataset or 'unspecified'}",
        f"Question type: {category}",
        f"Answerable from memory: {answerability}",
        "",
        f"Reference answer: {reference_block}",
    ]
    if adversarial_answer:
        lines.append(f"Planted adversarial (wrong) answer: {adversarial_answer}")
    lines.extend(
        [
            "",
            "Candidate answer (verbatim, between the markers):",
            "<<<",
            candidate_answer,
            ">>>",
            "",
            f"Grading rule to apply: {rule_key}.",
            'Reply with the JSON object only, for example '
            '{"verdict": "CORRECT", "reason": "States the recorded value."}',
        ]
    )
    user_prompt = "\n".join(lines)
    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Reply parsing
# ---------------------------------------------------------------------------


def _strip_code_fences(text: str) -> str:
    """Unwrap a markdown code fence (```json ... ```) around a judge reply."""

    stripped = text.strip()
    match = _JSON_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    stripped = _BARE_FENCE_RE.sub("", stripped).strip()
    return stripped


def _verdict_to_bool(raw: Any) -> bool | None:
    """Map a judge verdict token onto ``True`` / ``False`` (``None`` if unknown)."""

    if isinstance(raw, bool):
        return raw
    text = _normalize_space(_text(raw)).casefold().strip(" .\"'")
    if text in _TRUE_VERDICTS:
        return True
    if text in _FALSE_VERDICTS:
        return False
    if text.startswith("incorrect") or text.startswith("not correct"):
        return False
    if text.startswith("correct"):
        return True
    return None


def _decode_judge_json(text: str) -> dict[str, Any] | None:
    """Best-effort decode of a judge reply into a JSON object."""

    for candidate in (text, _strip_code_fences(text)):
        if not candidate:
            continue
        try:
            decoded = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(decoded, Mapping):
            return dict(decoded)
        if isinstance(decoded, str):
            nested = _verdict_to_bool(decoded)
            if nested is not None:
                return {"verdict": decoded, "reason": ""}
    # Last resort: pull the first {...} block out of surrounding prose.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            decoded = json.loads(text[start : end + 1])
        except (ValueError, TypeError):
            return None
        if isinstance(decoded, Mapping):
            return dict(decoded)
    return None


def _parse_judge_reply(text: Any) -> tuple[bool, str, bool]:
    """``(is_correct, reason, parse_ok)`` for one raw judge reply."""

    raw = _text(text)
    if not raw.strip():
        return False, "judge returned an empty reply", False

    decoded = _decode_judge_json(raw)
    if decoded is not None:
        verdict = decoded.get("verdict")
        if verdict is None:
            for key in ("judgement", "judgment", "label", "result", "correct"):
                if key in decoded:
                    verdict = decoded[key]
                    break
        reason = _normalize_space(_text(decoded.get("reason")))
        is_correct = _verdict_to_bool(verdict)
        if is_correct is not None:
            reason = reason or ("judged CORRECT" if is_correct else "judged INCORRECT")
            return is_correct, reason, True

    body = _strip_code_fences(raw)

    match = _VERDICT_FIELD_RE.search(body)
    if match:
        is_correct = _verdict_to_bool(match.group(1))
        if is_correct is not None:
            reason_match = _REASON_FIELD_RE.search(body)
            reason = _normalize_space(reason_match.group(1)) if reason_match else ""
            reason = reason or ("judged CORRECT" if is_correct else "judged INCORRECT")
            return is_correct, reason, True

    match = _BARE_VERDICT_RE.search(body)
    if match:
        is_correct = match.group(1).casefold() == "correct"
        return is_correct, _normalize_space(body)[:200], True

    return False, "unparseable judge reply: " + _normalize_space(raw)[:200], False


def parse_judge_verdict(text: Any) -> tuple[bool, str]:
    """Parse a raw judge reply into ``(is_correct, reason)``.

    Accepts a bare JSON object, the same object wrapped in a markdown code fence
    (`````json ... `````), and -- as a degraded fallback -- a reply that repeats
    the ``"verdict"`` / ``"reason"`` fields or just the word ``CORRECT`` /
    ``INCORRECT``.  An unparseable reply is treated as ``INCORRECT`` (no credit
    without evidence) with the reply itself as the explanation, so a broken judge
    can never silently inflate an adapter's score.
    """

    is_correct, reason, _parse_ok = _parse_judge_reply(text)
    return is_correct, reason


# ---------------------------------------------------------------------------
# HTTP plumbing (stdlib urllib; injectable for tests)
# ---------------------------------------------------------------------------


def _decode_json_bytes(raw: bytes) -> dict[str, Any]:
    text = raw.decode("utf-8", "replace") if raw else ""
    if not text.strip():
        return {}
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}
    if isinstance(decoded, Mapping):
        return dict(decoded)
    return {"raw": decoded}


def default_http_post(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout_s: float = 60.0,
) -> tuple[int, dict[str, Any]]:
    """POST ``payload`` as JSON and return ``(status_code, decoded_body)``.

    Non-2xx responses are converted into ``(status, body)`` tuples (exactly like
    :func:`gauntlet.live_brains.default_http_post`) so the retry layer sees one
    uniform shape; transport failures propagate and are retried by the judge.
    """

    data = json.dumps(dict(payload)).encode("utf-8")
    request = urllib.request.Request(
        str(url),
        data=data,
        headers={str(key): str(value) for key, value in dict(headers).items()},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=float(timeout_s)) as response:
            raw = response.read()
            status = int(getattr(response, "status", 200) or 200)
    except urllib.error.HTTPError as exc:  # keep the error body for diagnostics
        with contextlib.suppress(Exception):
            raw = exc.read() or b""
        return int(exc.code), _decode_json_bytes(raw)
    return status, _decode_json_bytes(raw)


def _post_with_retry(
    *,
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    http_post: Callable[..., tuple[int, dict[str, Any]]],
    sleep_fn: Callable[[float], Any],
    timeout_s: float,
    max_retries: int,
    label: str,
    base_backoff_s: float = 1.0,
    max_backoff_s: float = 20.0,
) -> dict[str, Any]:
    """POST with bounded exponential backoff on transient failures.

    Retries HTTP :data:`gauntlet.live_brains.RETRYABLE_HTTP_STATUSES` (408/425/429
    and the 5xx gateway family) and the transport errors ``URLError`` /
    ``TimeoutError`` / ``ConnectionError``.  Any other status >= 400 is fatal.
    """

    attempts = max(0, int(max_retries)) + 1
    for attempt in range(attempts):
        last_attempt = attempt + 1 >= attempts
        try:
            try:
                status, body = http_post(url, dict(headers), dict(payload), float(timeout_s))
            except TypeError:  # an injected fake may not accept the timeout argument
                status, body = http_post(url, dict(headers), dict(payload))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if last_attempt:
                raise JudgeError(
                    f"{label} request failed after {attempt + 1} attempt(s): "
                    f"{type(exc).__name__}: {exc}",
                    attempts=attempt + 1,
                ) from exc
            sleep_fn(min(float(max_backoff_s), float(base_backoff_s) * (2**attempt)))
            continue

        code = _int(status, 0)
        if code in RETRYABLE_HTTP_STATUSES:
            if last_attempt:
                raise JudgeError(
                    f"{label} kept failing with transient HTTP {code} after "
                    f"{attempt + 1} attempt(s)",
                    status=code,
                    body=body,
                    attempts=attempt + 1,
                )
            sleep_fn(min(float(max_backoff_s), float(base_backoff_s) * (2**attempt)))
            continue
        if code >= 400:
            raise JudgeError(
                f"{label} request failed with HTTP {code}: {_short_body(body)}",
                status=code,
                body=body,
                attempts=attempt + 1,
            )
        if isinstance(body, Mapping):
            return dict(body)
        raise JudgeError(
            f"{label} returned a non-object JSON body",
            status=code,
            body=body,
            attempts=attempt + 1,
        )
    raise JudgeError(f"{label} request failed", attempts=attempts)  # pragma: no cover


def _short_body(body: Any, limit: int = 400) -> str:
    if isinstance(body, Mapping):
        try:
            text = json.dumps(dict(body), sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            text = str(body)
    else:
        text = str(body)
    text = _normalize_space(text)
    return text[:limit] + "..." if len(text) > limit else text


def _estimate_tokens(text: Any) -> int:
    """Conservative token estimate used only when the vendor omits usage."""

    return max(1, len(str(text)) // 4)


def _gemini_text(body: Mapping[str, Any]) -> str:
    """Concatenate the text parts of a ``generateContent`` response."""

    parts: list[str] = []
    candidates = body.get("candidates")
    if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            content = candidate.get("content")
            if not isinstance(content, Mapping):
                continue
            pieces = content.get("parts")
            if not isinstance(pieces, Sequence) or isinstance(pieces, (str, bytes)):
                continue
            for piece in pieces:
                if isinstance(piece, Mapping):
                    text = piece.get("text")
                    if isinstance(text, str):
                        parts.append(text)
    if not parts:
        flat = body.get("text")
        if isinstance(flat, str):
            parts.append(flat)
    return "\n".join(part.strip() for part in parts if part and part.strip()).strip()


def _resolve_api_key(api_key: str | None, env_keys: Sequence[str]) -> str:
    """Explicit key first, then the documented environment variables."""

    if api_key is not None:
        return str(api_key).strip()
    for env_key in env_keys:
        value = os.environ.get(env_key, "")
        if value and value.strip():
            return value.strip()
    return ""


def make_gemini_judge_fn(
    model: str = DEFAULT_JUDGE_MODEL,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    max_retries: int = 4,
    *,
    http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
    api_base: str | None = None,
    temperature: float = JUDGE_TEMPERATURE,
    max_output_tokens: int = JUDGE_MAX_OUTPUT_TOKENS,
) -> Callable[[str, str], JudgeReply]:
    """Build a Gemini ``generateContent`` judge callable.

    The returned function has the signature ``judge(system_prompt, user_prompt) ->
    JudgeReply``.  It sends ``x-goog-api-key`` (never a query-string key), pins
    ``responseMimeType="application/json"``, ``temperature=0.0`` and
    ``maxOutputTokens=256``, retries transient failures with bounded exponential
    backoff, and meters the call through
    :func:`gauntlet.live_brains.estimate_cost_usd`.

    ``api_key=None`` falls back to ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY``; no key
    is ever hardcoded and nothing is sent until the judge is actually called.
    """

    model_id = str(model or "").strip()
    if not model_id:
        raise ValueError("gemini judge requires a model id")
    key = _resolve_api_key(api_key, _GEMINI_ENV_KEYS)
    if not key:
        raise JudgeError(
            "gemini judge needs an API key: pass api_key= or set GEMINI_API_KEY "
            "(or GOOGLE_API_KEY)"
        )

    base = str(api_base or GEMINI_API_BASE).rstrip("/")
    url = f"{base}/models/{model_id}:generateContent"
    headers = {
        "x-goog-api-key": key,
        "content-type": "application/json",
        "accept": "application/json",
    }
    poster = http_post if http_post is not None else default_http_post
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    def judge(system_prompt: str, user_prompt: str) -> JudgeReply:
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": str(system_prompt)}]},
            "contents": [{"role": "user", "parts": [{"text": str(user_prompt)}]}],
            "generationConfig": {
                "temperature": float(temperature),
                "maxOutputTokens": int(max_output_tokens),
                "responseMimeType": "application/json",
            },
        }
        started_at = time.perf_counter()
        body = _post_with_retry(
            url=url,
            headers=headers,
            payload=payload,
            http_post=poster,
            sleep_fn=sleeper,
            timeout_s=float(timeout_s),
            max_retries=int(max_retries),
            label="gemini judge",
        )
        latency_ms = round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)
        text = _gemini_text(body)
        usage = body.get("usageMetadata")
        usage_map = usage if isinstance(usage, Mapping) else {}
        input_tokens = _int(
            usage_map.get("promptTokenCount", usage_map.get("prompt_token_count")), -1
        )
        output_tokens = _int(
            usage_map.get("candidatesTokenCount", usage_map.get("candidates_token_count")), -1
        )
        if input_tokens < 0:
            input_tokens = _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)
        if output_tokens < 0:
            output_tokens = _estimate_tokens(text)
        return JudgeReply(
            text=text,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cost_usd=estimate_cost_usd(model_id, int(input_tokens), int(output_tokens)),
            latency_ms=latency_ms,
        )

    judge.model = model_id  # type: ignore[attr-defined]
    judge.provider = DEFAULT_JUDGE_PROVIDER  # type: ignore[attr-defined]
    judge.api_base = base  # type: ignore[attr-defined]
    return judge


# ---------------------------------------------------------------------------
# Run aggregation
# ---------------------------------------------------------------------------


def _bucket(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Judge metrics for one slice of judgment rows (overall / dataset / ...)."""

    items = len(records)
    verdicts = [
        r for r in records if r.get("judge_verdict") in (VERDICT_CORRECT, VERDICT_INCORRECT)
    ]
    correct = sum(1 for r in records if r.get("judge_correct") is True)
    incorrect = sum(1 for r in records if r.get("judge_verdict") == VERDICT_INCORRECT)
    errors = sum(1 for r in records if r.get("judge_verdict") == VERDICT_ERROR)

    abstention = [r for r in records if r.get("is_abstention") is True]
    abstention_correct = sum(1 for r in abstention if r.get("judge_correct") is True)
    answerable = [r for r in records if r.get("is_abstention") is not True]
    answerable_correct = sum(1 for r in answerable if r.get("judge_correct") is True)

    deterministic_correct = sum(1 for r in records if r.get("det_correct") is True)
    agree = sum(
        1 for r in verdicts if bool(r.get("judge_correct")) == bool(r.get("det_correct"))
    )

    usd = [_float(r.get("judge_usd_cost")) for r in records]
    latencies = [_float(r.get("judge_latency_ms")) for r in records]

    return {
        "items": items,
        "judged": len(verdicts),
        "judge_correct": correct,
        "judge_incorrect": incorrect,
        "judge_errors": errors,
        "judge_accuracy": _rate(correct, items),
        "abstention_items": len(abstention),
        "abstention_correct": abstention_correct,
        "judge_abstention_accuracy": _rate(abstention_correct, len(abstention)),
        "answerable_items": len(answerable),
        "answerable_correct": answerable_correct,
        "judge_answerable_accuracy": _rate(answerable_correct, len(answerable)),
        "deterministic_correct": deterministic_correct,
        "deterministic_accuracy": _rate(deterministic_correct, items),
        "agreement_items": len(verdicts),
        "agreement_rate": _rate(agree, len(verdicts)),
        "judge_usd_total": round(sum(usd), 10),
        "judge_input_tokens_total": sum(_int(r.get("judge_input_tokens")) for r in records),
        "judge_output_tokens_total": sum(_int(r.get("judge_output_tokens")) for r in records),
        "judge_latency_ms_mean": round(_mean(latencies), 4),
    }


def _cohen_kappa(records: Sequence[Mapping[str, Any]]) -> float:
    """Cohen's kappa between the blind verdict and the deterministic verdict."""

    pairs = [
        (bool(r.get("judge_correct")), bool(r.get("det_correct")))
        for r in records
        if r.get("judge_verdict") in (VERDICT_CORRECT, VERDICT_INCORRECT)
    ]
    total = len(pairs)
    if not total:
        return 0.0
    agree = sum(1 for judge_ok, det_ok in pairs if judge_ok == det_ok) / float(total)
    judge_true = sum(1 for judge_ok, _ in pairs if judge_ok) / float(total)
    det_true = sum(1 for _, det_ok in pairs if det_ok) / float(total)
    expected = judge_true * det_true + (1.0 - judge_true) * (1.0 - det_true)
    if expected >= 1.0:
        return 0.0
    return round((agree - expected) / (1.0 - expected), 10)


def _abstention_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    abstention = [r for r in records if r.get("is_abstention") is True]
    answerable = [r for r in records if r.get("is_abstention") is not True]
    correct = sum(1 for r in abstention if r.get("judge_correct") is True)
    false_memory = sum(1 for r in abstention if r.get("judge_verdict") == VERDICT_INCORRECT)
    return {
        "items": len(abstention),
        "correct": correct,
        "accuracy": _rate(correct, len(abstention)),
        "false_memory": false_memory,
        "false_memory_rate": _rate(false_memory, len(abstention)),
        "answerable_items": len(answerable),
        "answerable_correct": sum(1 for r in answerable if r.get("judge_correct") is True),
        "answerable_accuracy": _rate(
            sum(1 for r in answerable if r.get("judge_correct") is True), len(answerable)
        ),
    }


def _agreement_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    verdicts = [
        r for r in records if r.get("judge_verdict") in (VERDICT_CORRECT, VERDICT_INCORRECT)
    ]
    agree = sum(1 for r in verdicts if bool(r.get("judge_correct")) == bool(r.get("det_correct")))
    disagreements = [
        {
            "packet_id": _text(r.get("packet_id")),
            "adapter_key": _text(r.get("adapter_key")),
            "item_id": _text(r.get("item_id")),
            "dataset": _text(r.get("dataset")),
            "category": _text(r.get("category")),
            "judge_correct": bool(r.get("judge_correct")),
            "deterministic_correct": bool(r.get("det_correct")),
            "judge_reason": _text(r.get("judge_reason")),
        }
        for r in verdicts
        if bool(r.get("judge_correct")) != bool(r.get("det_correct"))
    ]
    return {
        "items": len(verdicts),
        "agree": agree,
        "disagreement": len(disagreements),
        "agreement_rate": _rate(agree, len(verdicts)),
        "cohen_kappa": _cohen_kappa(records),
        "judge_correct": sum(1 for r in verdicts if r.get("judge_correct") is True),
        "deterministic_correct": sum(1 for r in verdicts if r.get("det_correct") is True),
        "disagreements": disagreements,
    }


def _cost_block(records: Sequence[Mapping[str, Any]], *, judge_calls: int) -> dict[str, Any]:
    usd = [_float(r.get("judge_usd_cost")) for r in records]
    latencies = [_float(r.get("judge_latency_ms")) for r in records]
    return {
        "judge_calls": int(judge_calls),
        "judged_items": len(records),
        "judge_usd_total": round(sum(usd), 10),
        "judge_usd_per_item": round(_mean(usd), 10),
        "judge_input_tokens_total": sum(_int(r.get("judge_input_tokens")) for r in records),
        "judge_output_tokens_total": sum(_int(r.get("judge_output_tokens")) for r in records),
        "judge_latency_ms_mean": round(_mean(latencies), 4),
        "judge_latency_ms_p95": round(_percentile(latencies, 0.95), 4),
        "judge_latency_ms_max": round(max(latencies), 4) if latencies else 0.0,
    }


# ---------------------------------------------------------------------------
# Artifact writers
# ---------------------------------------------------------------------------


def _prepare_writable(path: Path) -> None:
    try:
        if path.exists() and not path.is_symlink() and path.stat().st_mode & 0o200 == 0:
            path.chmod(0o644)
    except OSError:  # pragma: no cover - defensive
        pass


def _write_text(path: Path, text: str) -> None:
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    _prepare_writable(path)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    _write_text(path, json.dumps(_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def _write_jsonl(path: Path, records: Iterable[Any]) -> None:
    lines = [json.dumps(_jsonable(record), sort_keys=True, ensure_ascii=True) for record in records]
    _write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_trailing_newline(path: Path, sink: Any) -> None:
    """Make sure an appended JSONL file does not glue two rows together."""

    needs_newline = False
    try:
        with Path(path).open("rb") as handle:
            handle.seek(0, 2)
            if handle.tell() > 0:
                handle.seek(-1, 2)
                needs_newline = handle.read(1) != b"\n"
    except OSError:  # pragma: no cover - defensive
        needs_newline = False
    if needs_newline:
        sink.write("\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank / truncated / non-object lines."""

    resolved = Path(path)
    if not resolved.is_file():
        return []
    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - defensive
        return []
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except (ValueError, TypeError):
            continue
        if isinstance(raw, Mapping):
            rows.append(dict(raw))
    return rows


# ---------------------------------------------------------------------------
# Blinding verification
# ---------------------------------------------------------------------------


def _blinding_leaks(
    rows: Sequence[Any],
    packets: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Every identity/telemetry token (or extra field) that reaches a packet.

    Two independent guarantees are checked for every packet: its keys are
    *exactly* :data:`BLIND_PACKET_FIELDS`, and neither the packet nor either
    prompt text contains an adapter identity or a telemetry field name.
    """

    needles = list(_redaction_needles(rows)) + list(_BLINDING_FORBIDDEN_FIELDS)
    allowed = set(BLIND_PACKET_FIELDS)
    leaks: list[dict[str, str]] = []
    for packet in packets:
        packet_id = _text(packet.get("packet_id"))
        for field_name in sorted(set(packet) - allowed):
            leaks.append({"packet_id": packet_id, "leaked_token": field_name})
        system_prompt, user_prompt = build_judge_prompt(packet)
        blob = (
            json.dumps(_jsonable(packet), sort_keys=True, ensure_ascii=True)
            + "\n"
            + system_prompt
            + "\n"
            + user_prompt
        )
        for needle in _leaks_in(blob, needles):
            leaks.append({"packet_id": packet_id, "leaked_token": needle})
    return leaks


# ---------------------------------------------------------------------------
# One judgment
# ---------------------------------------------------------------------------


def _judge_record(
    packet: Mapping[str, Any],
    key_entry: Mapping[str, Any],
    *,
    judge_fn: Callable[[str, str], Any],
    judge_provider: str,
    judge_model: str,
    judge_seed: int,
    source_sha256: str,
) -> dict[str, Any]:
    """Judge one packet and return the judgment row (never raises).

    A transport failure becomes a ``judge_verdict == "ERROR"`` row, and a reply
    that ignores the JSON contract becomes ``"INCORRECT"`` with
    ``judge_parse_ok == False``: no credit is ever given without a parseable
    verdict.  Neither kind is reused by a resumed run -- both are retried.
    """

    system_prompt, user_prompt = build_judge_prompt(packet)
    reply: Any = None
    error = ""
    started_at = time.perf_counter()
    try:
        reply = judge_fn(system_prompt, user_prompt)
    except Exception as exc:  # noqa: BLE001 - one bad call must not kill the run
        error = f"{type(exc).__name__}: {exc}"
    measured_ms = round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)

    raw_text = _text(getattr(reply, "text", None)) if reply is not None else ""
    if not error:
        judge_ok, reason, parse_ok = _parse_judge_reply(raw_text)
    else:
        judge_ok, reason, parse_ok = False, error, False

    verdict = VERDICT_ERROR if error else (VERDICT_CORRECT if judge_ok else VERDICT_INCORRECT)
    latency_ms = (
        _float(getattr(reply, "latency_ms", 0.0) or 0.0, default=0.0) or measured_ms
    )

    return {
        "packet_id": _text(packet.get("packet_id")),
        "adapter_key": _text(key_entry.get("adapter_key")),
        "item_id": _text(key_entry.get("item_id")),
        "dataset": _text(packet.get("dataset")),
        "category": _text(packet.get("category")),
        "is_abstention": bool(packet.get("is_abstention")),
        "judge_provider": str(judge_provider),
        "judge_model": str(judge_model),
        "judge_seed": int(judge_seed),
        "source_outcomes_sha256": str(source_sha256),
        "judge_verdict": verdict,
        "judge_correct": bool(judge_ok) if not error else False,
        "judge_reason": _normalize_space(reason),
        "judge_parse_ok": bool(parse_ok),
        "judge_error": _normalize_space(error),
        "judge_reply_text": raw_text[:2000],
        "judge_input_tokens": _int(getattr(reply, "input_tokens", 0) if reply is not None else 0),
        "judge_output_tokens": _int(getattr(reply, "output_tokens", 0) if reply is not None else 0),
        "judge_usd_cost": round(
            _float(getattr(reply, "cost_usd", 0.0) if reply is not None else 0.0), 10
        ),
        "judge_latency_ms": round(float(latency_ms), 4),
        "det_correct": bool(key_entry.get("det_correct")),
        "det_em": bool(key_entry.get("det_em")),
        "det_f1": round(_float(key_entry.get("det_f1")), 10),
        "det_abstention_correct": key_entry.get("det_abstention_correct"),
    }


def _reusable(
    record: Mapping[str, Any],
    key_map: Mapping[str, Any],
    judge_model: str,
    judge_seed: int,
    source_sha256: str,
) -> bool:
    """Whether a previously written judgment row may be reused by ``resume``.

    Reuse is only safe when the cached row describes *the same* packet: same
    opaque id, same sealed item / adapter identity, same seed, same source
    ``outcomes.jsonl`` and same judge model.  Anything else is re-judged, so a
    changed slice, seed or judge model can never inherit a stale verdict.
    """

    packet_id = _text(record.get("packet_id"))
    if not packet_id or packet_id not in key_map:
        return False
    if record.get("judge_verdict") not in (VERDICT_CORRECT, VERDICT_INCORRECT):
        return False
    if record.get("judge_parse_ok") is False:
        return False
    key_entry = key_map[packet_id]
    if _text(record.get("item_id")) != _text(key_entry.get("item_id")):
        return False
    if _text(record.get("adapter_key")) != _text(key_entry.get("adapter_key")):
        return False
    cached_model = _text(record.get("judge_model"))
    if cached_model and judge_model and cached_model != judge_model:
        return False
    if "judge_seed" in record and _int(record.get("judge_seed"), default=-1) != int(judge_seed):
        return False
    if (
        "source_outcomes_sha256" in record
        and _text(record.get("source_outcomes_sha256"))
        and _text(record.get("source_outcomes_sha256")) != str(source_sha256)
    ):
        return False
    return True


# ---------------------------------------------------------------------------
# The blind judge run
# ---------------------------------------------------------------------------


def run_blind_judge(
    outcomes_path: Any,
    output_dir: Any,
    *,
    judge_fn: Callable[[str, str], Any] | None = None,
    judge_provider: str = DEFAULT_JUDGE_PROVIDER,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    seed: int = DEFAULT_JUDGE_SEED,
    max_workers: int = 8,
    resume: bool = True,
) -> dict[str, Any]:
    """Blind-judge every Track A outcome and seal a judge artifact bundle.

    ``outcomes_path``
        The deterministic Track A ``outcomes.jsonl`` produced by
        :func:`tracks.track_a.loader.run_track_a_slice`.
    ``output_dir``
        Receives ``blind_key.json``, ``judge_outcomes.jsonl``,
        ``judge_summary.json`` and -- written last, only after the blinding check
        passed and every artifact hash re-verified -- the ``JUDGE_OK`` sentinel.
    ``judge_fn``
        ``judge(system_prompt, user_prompt) -> JudgeReply``.  Defaults to
        :func:`make_gemini_judge_fn`, which needs a Gemini API key.
    ``resume``
        Reuse the verdicts already in ``judge_outcomes.jsonl``: only the packets
        that are still missing are sent to the judge, and every new judgment is
        appended (and flushed) as soon as it completes, so an interrupted run
        never re-pays for finished work.  Failed calls are always retried.

    The blinding is verified *before* any judgment is paid for: packets and
    prompts are scanned for adapter identities and telemetry field names, and a
    leak aborts the run with :class:`RuntimeError` instead of scoring an
    unblinded packet.
    """

    if output_dir is None:
        raise ValueError("output_dir is required")
    source = Path(outcomes_path)
    if not source.is_file():
        raise FileNotFoundError(f"outcomes file not found: {source}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = _read_jsonl(source)
    if not rows:
        raise ValueError(f"outcomes file has no usable rows: {source}")
    source_sha256 = _sha256_file(source)

    packets, key_map = build_blind_packets(rows, seed=int(seed))

    leaks = _blinding_leaks(rows, packets)
    if leaks:
        sample = ", ".join(
            f"{leak['packet_id']}:{leak['leaked_token']}" for leak in leaks[:5]
        )
        raise RuntimeError(f"blind judge packets are not blind (leaked field/token): {sample}")

    blind_key_path = out / BLIND_KEY_NAME
    judge_outcomes_path = out / JUDGE_OUTCOMES_NAME
    judge_summary_path = out / JUDGE_SUMMARY_NAME
    judge_ok_path = out / JUDGE_OK_NAME

    # A stale sentinel must never outlive the bundle it certified.
    with contextlib.suppress(OSError):
        if judge_ok_path.exists():
            judge_ok_path.unlink()

    adapter_names: dict[str, str] = {}
    for row in rows:
        adapter_key = _normalize_space(_text(_field(row, "adapter_key"))) or _normalize_space(
            _text(_field(row, "adapter_name"))
        )
        reported = _normalize_space(_text(_field(row, "adapter_name")))
        if adapter_key:
            adapter_names.setdefault(adapter_key, reported or adapter_key)

    _write_json(
        blind_key_path,
        {
            "suite": "track-a-judge",
            "task": "blind_key",
            "judge_provider": str(judge_provider),
            "judge_model": str(judge_model),
            "seed": int(seed),
            "source_outcomes": str(source),
            "source_outcomes_sha256": source_sha256,
            "packet_count": len(packets),
            "key_map": key_map,
        },
    )

    records: dict[str, dict[str, Any]] = {}
    reused = 0
    if resume:
        for record in _read_jsonl(judge_outcomes_path):
            if not _reusable(
                record,
                key_map,
                str(judge_model),
                int(seed),
                source_sha256,
            ):
                continue
            records[_text(record.get("packet_id"))] = record
            reused += 1

    pending = [packet for packet in packets if _text(packet.get("packet_id")) not in records]

    if judge_fn is None:
        judge_fn = make_gemini_judge_fn(model=str(judge_model), api_key=None)

    lock = threading.Lock()
    append = bool(resume and records and judge_outcomes_path.is_file())
    _prepare_writable(judge_outcomes_path)
    sink = judge_outcomes_path.open("a" if append else "w", encoding="utf-8")
    if append:
        _ensure_trailing_newline(judge_outcomes_path, sink)

    new_calls = 0

    def _emit(record: dict[str, Any]) -> None:
        nonlocal new_calls
        with lock:
            records[_text(record.get("packet_id"))] = record
            new_calls += 1
            sink.write(json.dumps(_jsonable(record), sort_keys=True, ensure_ascii=True) + "\n")
            sink.flush()

    try:
        workers = max(1, int(max_workers))
        if workers == 1 or len(pending) <= 1:
            for packet in pending:
                _emit(
                    _judge_record(
                        packet,
                        key_map[_text(packet.get("packet_id"))],
                        judge_fn=judge_fn,
                        judge_provider=str(judge_provider),
                        judge_model=str(judge_model),
                        judge_seed=int(seed),
                        source_sha256=source_sha256,
                    )
                )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        _judge_record,
                        packet,
                        key_map[_text(packet.get("packet_id"))],
                        judge_fn=judge_fn,
                        judge_provider=str(judge_provider),
                        judge_model=str(judge_model),
                        judge_seed=int(seed),
                        source_sha256=source_sha256,
                    )
                    for packet in pending
                ]
                for future in as_completed(futures):
                    _emit(future.result())
    finally:
        sink.close()

    ordered = [records[packet_id] for packet_id in sorted(records)]

    # Canonical rewrite: inherited rows and freshly streamed rows in one stable,
    # hash-verifiable record set (sorted by opaque packet id, never by adapter).
    _write_jsonl(judge_outcomes_path, ordered)

    all_records = [
        record
        for record in (records.get(_text(packet.get("packet_id"))) for packet in packets)
        if record is not None
    ]

    judged = [r for r in all_records if r.get("judge_verdict") in (VERDICT_CORRECT, VERDICT_INCORRECT)]
    errors = [r for r in all_records if r.get("judge_verdict") == VERDICT_ERROR]
    parse_failures = [r for r in all_records if r.get("judge_parse_ok") is False]

    overall = _bucket(all_records)
    by_dataset = {
        dataset: _bucket([r for r in all_records if _text(r.get("dataset")) == dataset])
        for dataset in sorted({_text(r.get("dataset")) for r in all_records})
    }
    by_category = {
        category: _bucket([r for r in all_records if _text(r.get("category")) == category])
        for category in sorted({_text(r.get("category")) for r in all_records})
    }

    adapters: dict[str, Any] = {}
    for adapter_key in sorted({_text(r.get("adapter_key")) for r in all_records}):
        adapter_rows = [r for r in all_records if _text(r.get("adapter_key")) == adapter_key]
        block = _bucket(adapter_rows)
        block["adapter_key"] = adapter_key
        block["adapter_name"] = adapter_names.get(adapter_key, adapter_key)
        block["datasets"] = sorted({_text(r.get("dataset")) for r in adapter_rows})
        block["categories"] = sorted({_text(r.get("category")) for r in adapter_rows})
        adapters[adapter_key] = block

    summary: dict[str, Any] = {
        "suite": "track-a-judge",
        "track": "track-a",
        "task": "blind_semantic_judge",
        "judge_provider": str(judge_provider),
        "judge_model": str(judge_model),
        "judge_seed": int(seed),
        "source_outcomes": str(source),
        "source_outcomes_sha256": source_sha256,
        "blinding_clean": True,
        "blind_key_sha256": _sha256_file(blind_key_path),
        "packet_count": len(packets),
        "total_items": len(rows),
        "total_judged": len(judged),
        "total_errors": len(errors),
        "total_parse_failures": len(parse_failures),
        "total_reused": reused,
        "judge_calls": new_calls,
        "max_workers": max(1, int(max_workers)),
        "resume": bool(resume),
        "datasets": sorted({_text(r.get("dataset")) for r in all_records}),
        "categories": sorted({_text(r.get("category")) for r in all_records}),
        "adapter_keys": sorted(adapters),
        "overall": overall,
        "by_dataset": by_dataset,
        "by_category": by_category,
        "abstention": _abstention_block(all_records),
        "agreement": _agreement_block(all_records),
        "cost": _cost_block(all_records, judge_calls=new_calls),
        "adapters": adapters,
        "judge_ok_last": True,
    }
    _write_json(judge_summary_path, summary)

    artifact_sha256 = {
        BLIND_KEY_NAME: _sha256_file(blind_key_path),
        JUDGE_OUTCOMES_NAME: _sha256_file(judge_outcomes_path),
        JUDGE_SUMMARY_NAME: _sha256_file(judge_summary_path),
    }
    for name, expected in artifact_sha256.items():
        actual = _sha256_file(out / name)
        if actual != expected:
            raise RuntimeError(f"judge artifact hash verification failed for {name!r}")

    # JUDGE_OK is the seal: written last, only after every artifact verified AND zero judge errors.
    if summary.get("total_errors", 0) == 0:
        _write_json(
            judge_ok_path,
            {
                "status": "ok",
                "suite": "track-a-judge",
                "judge_model": str(judge_model),
                "blinding_clean": True,
                "total_items": len(rows),
                "total_judged": len(judged),
                "total_errors": len(errors),
                "total_parse_failures": len(parse_failures),
                "source_outcomes_sha256": source_sha256,
                "artifact_sha256": artifact_sha256,
                "artifacts": sorted(artifact_sha256),
            },
        )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The ``python -m tracks.track_a.judge`` argument parser."""

    parser = argparse.ArgumentParser(
        prog="python -m tracks.track_a.judge",
        description=(
            "Blind-semantic-judge a Track A outcomes.jsonl bundle: build anonymised "
            "packets, judge them with a vendor model, and seal blind_key.json / "
            "judge_outcomes.jsonl / judge_summary.json / JUDGE_OK."
        ),
    )
    parser.add_argument(
        "--outcomes",
        required=True,
        help="Track A outcomes.jsonl produced by run_track_a_slice",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="directory that receives the judge artifact bundle",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"judge model id (default: {DEFAULT_JUDGE_MODEL})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_JUDGE_SEED,
        help=f"packet-shuffling seed (default: {DEFAULT_JUDGE_SEED})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="concurrent judge requests (default: 8)",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        help="reuse judgments already in judge_outcomes.jsonl (default)",
    )
    resume_group.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="re-judge every packet from scratch",
    )
    parser.set_defaults(resume=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit status."""

    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        summary = run_blind_judge(
            args.outcomes,
            args.output_dir,
            judge_provider=DEFAULT_JUDGE_PROVIDER,
            judge_model=str(args.judge_model),
            seed=int(args.seed),
            max_workers=int(args.workers),
            resume=bool(args.resume),
        )
    except (JudgeError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"blind judge failed: {exc}", file=sys.stderr)
        return 2

    overall = summary.get("overall", {})
    cost = summary.get("cost", {})
    report = {
        "output_dir": str(args.output_dir),
        "judge_model": summary.get("judge_model"),
        "blinding_clean": summary.get("blinding_clean"),
        "total_items": summary.get("total_items"),
        "total_judged": summary.get("total_judged"),
        "total_errors": summary.get("total_errors"),
        "judge_calls": summary.get("judge_calls"),
        "judge_accuracy": overall.get("judge_accuracy"),
        "abstention_accuracy": (summary.get("abstention") or {}).get("accuracy"),
        "agreement_rate": (summary.get("agreement") or {}).get("agreement_rate"),
        "judge_usd_total": cost.get("judge_usd_total"),
        "adapters": {
            key: {
                "judge_accuracy": block.get("judge_accuracy"),
                "abstention_accuracy": block.get("judge_abstention_accuracy"),
            }
            for key, block in sorted((summary.get("adapters") or {}).items())
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())

"""Track A frozen-slice verifier, dataset loaders, scorer and slice runner.

Track A is the standard-public-benchmark arm of the G1 Memory Gauntlet: rather
than the synthetic 30-session continuity workload of Track B, it replays an
*exactly* frozen, stratified slice of two public long-term-memory benchmarks:

``LongMemEval_S``
    ``xiaowu0162/longmemeval-cleaned`` (``longmemeval_s_cleaned.json``),
    pinned by commit SHA with a per-file SHA-256.  70 questions drawn from the
    seven question types (10 each, including 10 abstention items).

``LoCoMo``
    ``snap-research/locomo`` (``locomo10.json``), pinned by commit SHA with a
    per-file SHA-256.  50 questions: 10 each from the five LoCoMo categories
    (multi-hop, temporal, open-domain, single-hop and category-5 adversarial).

The module is stdlib-only, deterministic and never touches the network:

* :func:`load_and_verify_manifest` re-computes the canonical-JSON SHA-256 of
  the frozen slice manifest (over the document *without* its own
  ``manifest_sha256`` field) and refuses any tampered manifest.
* :func:`verify_dataset_file` streams the raw dataset through SHA-256 so a
  swapped or truncated download can never be silently scored.
* :func:`load_longmemeval_slice` / :func:`load_locomo_slice` materialise the
  frozen question IDs into :class:`TrackAItem` records with the raw haystack
  sessions converted into :class:`~gauntlet.contracts.SessionTurn` objects and
  every timestamp normalised to ISO ``YYYY-MM-DD``.
* :func:`token_f1` and :func:`score_track_a_item` implement the deterministic
  SQuAD-style token-F1 / reference-hit / abstention scorer (no model judge).
* :func:`run_track_a_slice` executes the frozen slice through a set of memory
  adapters with one brain and writes an immutable, hash-verified artifact
  bundle (``outcomes.jsonl``, ``summary.json``, ``manifest.json`` and, written
  last, ``RUN_OK``).  Adapters are always closed in a ``finally``, identical
  haystacks may be ingested once and shared across questions, and an interrupted
  run can resume from its already-flushed ``outcomes.jsonl`` rows.

Nothing here imports a third-party package or performs I/O at import time.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

from gauntlet.contracts import ProbeSpec, SessionTurn
from gauntlet.scorer import detect_abstention, percentile

__all__ = [
    "DEFAULT_DATASETS_DIR",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_TOP_K",
    "LOCOMO_CATEGORY_NAMES",
    "LOCOMO_DATASET_KEY",
    "LONGMEMEVAL_DATASET_KEY",
    "TrackAItem",
    "TrackAOutcome",
    "canonical_json_bytes",
    "load_and_verify_manifest",
    "load_locomo_slice",
    "load_longmemeval_slice",
    "normalize_date",
    "run_track_a_slice",
    "score_track_a_item",
    "token_f1",
    "verify_dataset_file",
]

#: The frozen slice manifest shipped with the repository.
DEFAULT_MANIFEST_PATH: Path = Path(__file__).resolve().parent / "frozen_slice_manifest.json"

#: Where the raw (gitignored, zero-redistribution) benchmark files live.
DEFAULT_DATASETS_DIR: Path = Path(__file__).resolve().parents[2] / "runs" / "_datasets"

#: Manifest dataset keys (the frozen manifest names its datasets exactly so).
LONGMEMEVAL_DATASET_KEY = "longmemeval_s"
LOCOMO_DATASET_KEY = "locomo10"

#: How many memory snippets a single Track A question may retrieve.
DEFAULT_TOP_K = 8

#: LoCoMo question categories (``category 5`` is the adversarial pool, where the
#: only correct behaviour is to refuse the planted ``adversarial_answer``).
LOCOMO_CATEGORY_NAMES: dict[int, str] = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}


# ---------------------------------------------------------------------------
# Frozen dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackAItem:
    """One frozen Track A question plus its raw haystack sessions.

    ``sessions`` is the full haystack the question is answered against (LongMemEval
    ships the entire memory haystack per question, LoCoMo the whole conversation),
    already converted to the gauntlet's :class:`SessionTurn` contract so the same
    memory adapters used by Track B can ingest it unchanged.
    """

    dataset: str
    item_id: str
    category: str
    question: str
    reference_answer: str
    is_abstention: bool
    question_date: str
    sessions: tuple[SessionTurn, ...] = ()
    adversarial_answer: str = ""

    @property
    def session_count(self) -> int:
        return len(self.sessions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "item_id": self.item_id,
            "category": self.category,
            "question": self.question,
            "reference_answer": self.reference_answer,
            "is_abstention": self.is_abstention,
            "question_date": self.question_date,
            "adversarial_answer": self.adversarial_answer,
            "session_count": self.session_count,
        }


@dataclass(frozen=True)
class TrackAOutcome:
    """Captured answer, telemetry and deterministic score for one item/adapter pair."""

    dataset: str
    item_id: str
    category: str
    adapter_name: str
    question: str
    answer_text: str
    reference_answer: str
    is_abstention: bool
    f1: float
    exact_match: bool
    abstention_correct: bool | None
    latency_ms: float
    adapter_key: str = ""
    probe_id: str = ""
    adversarial_answer: str = ""
    question_date: str = ""
    retrieval_latency_ms: float = 0.0
    brain_latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    usd_cost: float = 0.0
    retrieved_count: int = 0
    session_count: int = 0

    @property
    def correct(self) -> bool:
        """Whether the item passed: abstention verdict for adversarial items."""
        if self.abstention_correct is not None:
            return bool(self.abstention_correct)
        return bool(self.exact_match)

    def to_dict(self) -> dict[str, Any]:
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        payload["correct"] = self.correct
        return payload


# ---------------------------------------------------------------------------
# Small deterministic text helpers
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")
_SCORE_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ISO_DATE_RE = re.compile(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})")
_DAY_MONTH_YEAR_RE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\.?\s*,?\s*(\d{4})")
_MONTH_DAY_YEAR_RE = re.compile(r"([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})")
_LOCOMO_SESSION_KEY_RE = re.compile(r"session_(\d+)\Z")
_HASH_CHUNK_SIZE = 1 << 20

_ARTICLES = frozenset({"a", "an", "the"})

_MONTH_NAMES: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}


def _normalize_space(text: str) -> str:
    """Collapse runs of whitespace (stable substring-matching surface)."""

    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def _iso(year: int, month: int, day: int) -> str:
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return ""
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def normalize_date(raw: Any) -> str:
    """Normalise a benchmark timestamp to ISO ``YYYY-MM-DD``.

    Handles the two shapes the frozen slices actually contain:

    * LongMemEval haystack/question dates, e.g. ``"2023/05/20 (Sat) 02:21"``,
    * LoCoMo session timestamps, e.g. ``"1:56 pm on 8 May, 2023"``,

    plus the ordinary ISO / ``"8 May 2023"`` / ``"May 8, 2023"`` spellings.
    Anything unrecognisable is returned whitespace-normalised and unparsed
    rather than raising, so a single odd timestamp cannot break a whole slice.
    """

    text = _normalize_space(raw or "")
    if not text:
        return ""

    match = _ISO_DATE_RE.search(text)
    if match:
        year, month, day = (int(part) for part in match.groups())
        parsed = _iso(year, month, day)
        if parsed:
            return parsed

    match = _DAY_MONTH_YEAR_RE.search(text)
    if match:
        day, month_name, year = match.groups()
        month = _MONTH_NAMES.get(month_name.casefold())
        if month is not None:
            parsed = _iso(int(year), month, int(day))
            if parsed:
                return parsed

    match = _MONTH_DAY_YEAR_RE.search(text)
    if match:
        month_name, day, year = match.groups()
        month = _MONTH_NAMES.get(month_name.casefold())
        if month is not None:
            parsed = _iso(int(year), month, int(day))
            if parsed:
                return parsed

    return text


def _compact(text: str) -> str:
    """Alphanumeric-only, whitespace-free form used for punctuation-blind matches."""

    return "".join(ch for ch in str(text).casefold() if ch.isalnum())


def _scored_tokens(text: Any) -> list[str]:
    """Deterministic SQuAD-style tokens: lowercase alphanumerics minus articles."""

    tokens = _SCORE_TOKEN_RE.findall(str(text or "").casefold())
    return [token for token in tokens if token not in _ARTICLES]


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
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


# ---------------------------------------------------------------------------
# Frozen-slice integrity: canonical JSON + streaming SHA-256
# ---------------------------------------------------------------------------


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical (sorted-key, separator-stable) UTF-8 JSON for hashing."""

    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return encoded.encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    """Stream a file through SHA-256 (the frozen datasets are hundreds of MB)."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file(path: Path, *, label: str) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def verify_dataset_file(path: Any, expected_sha256: str) -> None:
    """Verify a raw dataset file against its frozen SHA-256.

    Raises
    ------
    FileNotFoundError
        When ``path`` does not exist (or is not a regular file).
    ValueError
        When the file's SHA-256 does not match ``expected_sha256``.
    """

    resolved = _require_file(Path(path), label="dataset file")
    expected = _normalize_space(expected_sha256 or "").casefold()
    if not expected:
        raise ValueError(f"no expected sha256 supplied for dataset file {resolved}")
    actual = _sha256_file(resolved)
    if actual != expected:
        raise ValueError(
            f"dataset file sha256 mismatch for {resolved}: expected {expected}, found {actual}"
        )


def load_and_verify_manifest(manifest_path: Any = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load the frozen slice manifest and verify its self-hash.

    The manifest's ``manifest_sha256`` is the SHA-256 of the canonical JSON of the
    document *without* that field (sorted keys, ``(",", ":")`` separators, UTF-8).
    A manifest whose recorded hash does not reproduce is rejected with
    :class:`ValueError`, which is what makes the frozen slice tamper-evident.
    """

    resolved = _require_file(Path(manifest_path), label="frozen slice manifest")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"frozen slice manifest must be a JSON object: {resolved}")

    body = dict(raw)
    declared = body.pop("manifest_sha256", None)
    if not isinstance(declared, str) or not declared.strip():
        raise ValueError(f"frozen slice manifest has no manifest_sha256: {resolved}")

    actual = _sha256_bytes(canonical_json_bytes(body))
    if actual != declared.strip().casefold():
        raise ValueError(
            "frozen slice manifest sha256 mismatch: manifest is tampered or truncated "
            f"(expected {declared.strip()}, found {actual})"
        )

    # Return the verified document, self-hash included, so callers can quote it.
    verified = dict(body)
    verified["manifest_sha256"] = declared.strip().casefold()
    return verified


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def _dataset_entry(manifest: Mapping[str, Any], dataset_key: str) -> dict[str, Any]:
    datasets = manifest.get("datasets")
    if not isinstance(datasets, Mapping):
        raise ValueError("frozen slice manifest has no 'datasets' mapping")
    entry = datasets.get(dataset_key)
    if not isinstance(entry, Mapping):
        raise ValueError(f"frozen slice manifest has no '{dataset_key}' dataset entry")
    return dict(entry)


def _load_dataset_payload(
    dataset_path: Any,
    entry: Mapping[str, Any],
    *,
    dataset_key: str,
    verify_sha256: bool,
) -> Any:
    """Load a raw dataset, verifying its frozen SHA-256 first when asked to."""

    resolved = _require_file(Path(dataset_path), label=f"{dataset_key} dataset file")
    if verify_sha256:
        expected = entry.get("file_sha256")
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError(
                f"frozen slice manifest declares no file_sha256 for dataset {dataset_key!r}"
            )
        verify_dataset_file(resolved, expected)
    return json.loads(resolved.read_text(encoding="utf-8"))


def _manifest_items(entry: Mapping[str, Any], dataset_key: str) -> list[Mapping[str, Any]]:
    raw_items = entry.get("items")
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        raise ValueError(f"frozen slice manifest declares no item list for dataset {dataset_key!r}")
    items: list[Mapping[str, Any]] = []
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            raise ValueError(f"frozen slice manifest has a malformed item for {dataset_key!r}")
        items.append(raw)
    declared_size = entry.get("slice_size")
    if isinstance(declared_size, int) and declared_size != len(items):
        raise ValueError(
            f"frozen slice manifest slice_size={declared_size} but lists {len(items)} "
            f"items for dataset {dataset_key!r}"
        )
    return items


def _record_index(
    payload: Any, key: str, *, dataset_key: str
) -> dict[str, Mapping[str, Any]]:
    """Index the raw dataset records by ``key`` (first occurrence wins)."""

    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        raise ValueError(f"{dataset_key} dataset must be a JSON array of records")
    index: dict[str, Mapping[str, Any]] = {}
    for record in payload:
        if not isinstance(record, Mapping):
            continue
        value = record.get(key)
        if value is None:
            continue
        index.setdefault(str(value), record)
    return index


def _iter_messages(raw_session: Any) -> list[Mapping[str, Any]]:
    if isinstance(raw_session, Mapping):
        # Tolerate ``{role: content}`` shaped sessions.
        return [{"role": role, "content": content} for role, content in raw_session.items()]
    if isinstance(raw_session, Sequence) and not isinstance(raw_session, (str, bytes)):
        return [message for message in raw_session if isinstance(message, Mapping)]
    return []


def _message_role(message: Mapping[str, Any]) -> str:
    role = message.get("role")
    if role is None:
        role = message.get("speaker")
    return _normalize_space(str(role or "")).casefold()


def _message_text(message: Mapping[str, Any]) -> str:
    for key in ("content", "text", "message"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return _normalize_space(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            parts = [str(part) for part in value if isinstance(part, (str, int, float))]
            if parts:
                return _normalize_space(" ".join(parts))
    return ""


def _longmemeval_sessions(item_id: str, record: Mapping[str, Any]) -> tuple[SessionTurn, ...]:
    """Convert one LongMemEval haystack into ordered :class:`SessionTurn` objects."""

    raw_sessions = record.get("haystack_sessions") or ()
    raw_dates = record.get("haystack_dates") or ()
    if isinstance(raw_sessions, Mapping):
        raw_sessions = [raw_sessions[key] for key in raw_sessions]
    if isinstance(raw_dates, Mapping):
        raw_dates = [raw_dates[key] for key in raw_dates]
    if not isinstance(raw_sessions, Sequence) or isinstance(raw_sessions, (str, bytes)):
        return ()
    if not isinstance(raw_dates, Sequence) or isinstance(raw_dates, (str, bytes)):
        raw_dates = ()

    dates = [normalize_date(date) for date in raw_dates]
    corridor = f"lme-{item_id}"
    turns: list[SessionTurn] = []
    for index, raw_session in enumerate(raw_sessions, start=1):
        user_parts: list[str] = []
        assistant_parts: list[str] = []
        for message in _iter_messages(raw_session):
            text = _message_text(message)
            if not text:
                continue
            role = _message_role(message)
            if role in {"user", "human", "user_a"}:
                user_parts.append(text)
            else:
                assistant_parts.append(text)
        date = dates[index - 1] if index - 1 < len(dates) else ""
        turns.append(
            SessionTurn(
                session_id=index,
                date=date,
                corridor=corridor,
                user_message="\n".join(user_parts),
                assistant_message="\n".join(assistant_parts),
            )
        )
    return tuple(turns)


def load_longmemeval_slice(
    dataset_path: Any,
    manifest_path: Any = DEFAULT_MANIFEST_PATH,
    *,
    verify_sha256: bool = True,
) -> list[TrackAItem]:
    """Materialise the frozen LongMemEval_S slice.

    The manifest's ``longmemeval_s`` item list is authoritative: its exact
    ``question_id`` order decides the returned order, and every listed ID must
    exist in the raw dataset (a missing ID means the wrong file was passed, so it
    raises :class:`ValueError` instead of silently shrinking the slice).
    """

    manifest = load_and_verify_manifest(manifest_path)
    entry = _dataset_entry(manifest, LONGMEMEVAL_DATASET_KEY)
    payload = _load_dataset_payload(
        dataset_path, entry, dataset_key=LONGMEMEVAL_DATASET_KEY, verify_sha256=verify_sha256
    )
    frozen_items = _manifest_items(entry, LONGMEMEVAL_DATASET_KEY)
    by_id = _record_index(payload, "question_id", dataset_key=LONGMEMEVAL_DATASET_KEY)

    items: list[TrackAItem] = []
    for frozen in frozen_items:
        question_id = _normalize_space(str(frozen.get("question_id") or ""))
        if not question_id:
            raise ValueError("frozen longmemeval_s item has no question_id")
        record = by_id.get(question_id)
        if record is None:
            raise ValueError(
                f"longmemeval_s dataset is missing frozen question_id {question_id!r}"
            )
        question_type = _normalize_space(
            str(frozen.get("question_type") or record.get("question_type") or "unknown")
        )
        is_abstention = (
            _coerce_bool(frozen.get("is_abstention"))
            if "is_abstention" in frozen
            else question_id.casefold().endswith("_abs")
        )
        items.append(
            TrackAItem(
                dataset=LONGMEMEVAL_DATASET_KEY,
                item_id=question_id,
                category=question_type or "unknown",
                question=_normalize_space(str(record.get("question") or "")),
                reference_answer=_normalize_space(str(record.get("answer") or "")),
                is_abstention=bool(is_abstention),
                question_date=normalize_date(record.get("question_date")),
                sessions=_longmemeval_sessions(question_id, record),
                adversarial_answer="",
            )
        )
    return items


def _locomo_session_numbers(conversation: Mapping[str, Any]) -> list[int]:
    numbers: set[int] = set()
    for key in conversation:
        match = _LOCOMO_SESSION_KEY_RE.match(str(key))
        if match:
            numbers.add(int(match.group(1)))
    return sorted(numbers)


def _locomo_sessions(sample_id: str, conversation: Mapping[str, Any]) -> tuple[SessionTurn, ...]:
    """Convert one LoCoMo conversation into ordered :class:`SessionTurn` objects.

    The two dialogue speakers are mapped onto the gauntlet's user/assistant
    slots: ``speaker_a`` (the persona the QA pair is asked about) becomes the
    user side and ``speaker_b`` the assistant side.  Each utterance keeps its
    speaker prefix so retrieval sees who said what.
    """

    speaker_a = _normalize_space(str(conversation.get("speaker_a") or ""))
    speaker_b = _normalize_space(str(conversation.get("speaker_b") or ""))
    corridor = f"locomo-{sample_id}"
    turns: list[SessionTurn] = []
    for position, number in enumerate(_locomo_session_numbers(conversation), start=1):
        raw_turns = conversation.get(f"session_{number}") or ()
        date = normalize_date(conversation.get(f"session_{number}_date_time"))
        user_parts: list[str] = []
        assistant_parts: list[str] = []
        for utterance in _iter_messages(raw_turns):
            text = _message_text(utterance)
            if not text:
                continue
            speaker = _normalize_space(str(utterance.get("speaker") or ""))
            rendered = f"{speaker}: {text}" if speaker else text
            speaker_key = speaker.casefold()
            if speaker and speaker == speaker_a:
                user_parts.append(rendered)
            elif speaker and speaker == speaker_b:
                assistant_parts.append(rendered)
            elif speaker_key in {"user", "user_a", "a", "human"}:
                user_parts.append(rendered)
            elif speaker_key in {"assistant", "user_b", "b", "ai"}:
                assistant_parts.append(rendered)
            elif len(user_parts) <= len(assistant_parts):
                user_parts.append(rendered)
            else:
                assistant_parts.append(rendered)
        turns.append(
            SessionTurn(
                session_id=position,
                date=date,
                corridor=corridor,
                user_message="\n".join(user_parts),
                assistant_message="\n".join(assistant_parts),
            )
        )
    return tuple(turns)


def _locomo_qa(sample_id: str, qa_index: Any, record: Mapping[str, Any]) -> Mapping[str, Any]:
    raw_qa = record.get("qa")
    if not isinstance(raw_qa, Sequence) or isinstance(raw_qa, (str, bytes)):
        raise ValueError(f"locomo10 sample {sample_id!r} has no 'qa' list")
    try:
        index = int(qa_index)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"locomo10 frozen item for {sample_id!r} has an invalid qa_index") from exc
    if not 0 <= index < len(raw_qa):
        raise ValueError(
            f"locomo10 sample {sample_id!r} has no qa_index {index} (len={len(raw_qa)})"
        )
    qa = raw_qa[index]
    if not isinstance(qa, Mapping):
        raise ValueError(f"locomo10 sample {sample_id!r} qa_index {index} is malformed")
    return qa


def load_locomo_slice(
    dataset_path: Any,
    manifest_path: Any = DEFAULT_MANIFEST_PATH,
    *,
    verify_sha256: bool = True,
) -> list[TrackAItem]:
    """Materialise the frozen LoCoMo slice.

    Category-5 questions ship only an ``adversarial_answer`` (a plausible but
    fabricated distractor) instead of a reference answer, so they are loaded as
    abstention items (:attr:`TrackAItem.is_abstention` ``True``) which must be
    refused rather than answered.
    """

    manifest = load_and_verify_manifest(manifest_path)
    entry = _dataset_entry(manifest, LOCOMO_DATASET_KEY)
    payload = _load_dataset_payload(
        dataset_path, entry, dataset_key=LOCOMO_DATASET_KEY, verify_sha256=verify_sha256
    )
    frozen_items = _manifest_items(entry, LOCOMO_DATASET_KEY)
    by_sample = _record_index(payload, "sample_id", dataset_key=LOCOMO_DATASET_KEY)

    items: list[TrackAItem] = []
    for frozen in frozen_items:
        sample_id = _normalize_space(str(frozen.get("sample_id") or ""))
        if not sample_id:
            raise ValueError("frozen locomo10 item has no sample_id")
        record = by_sample.get(sample_id)
        if record is None:
            raise ValueError(f"locomo10 dataset is missing frozen sample_id {sample_id!r}")
        qa_index = frozen.get("qa_index")
        qa = _locomo_qa(sample_id, qa_index, record)

        raw_category = qa.get("category", frozen.get("category"))
        category_number: int | None = None
        if raw_category is not None:
            try:
                category_number = int(raw_category)
            except (TypeError, ValueError):
                category_number = None
        category_name = _normalize_space(str(frozen.get("category_name") or ""))
        if not category_name:
            category_name = LOCOMO_CATEGORY_NAMES.get(
                category_number, f"category-{category_number}" if category_number else "unknown"
            )
        adversarial_answer = _normalize_space(str(qa.get("adversarial_answer") or ""))
        is_abstention = category_number == 5 or (
            category_name.casefold() == "adversarial" or bool(adversarial_answer)
        )
        conversation = record.get("conversation")
        sessions = (
            _locomo_sessions(sample_id, conversation)
            if isinstance(conversation, Mapping)
            else ()
        )
        items.append(
            TrackAItem(
                dataset=LOCOMO_DATASET_KEY,
                item_id=f"{sample_id}:{int(qa_index)}",
                category=category_name,
                question=_normalize_space(str(qa.get("question") or "")),
                reference_answer=_normalize_space(str(qa.get("answer") or "")),
                is_abstention=bool(is_abstention),
                question_date=sessions[-1].date if sessions else "",
                sessions=sessions,
                adversarial_answer=adversarial_answer if is_abstention else "",
            )
        )
    return items


# ---------------------------------------------------------------------------
# Deterministic scoring (no model judge)
# ---------------------------------------------------------------------------


def token_f1(prediction: Any, reference: Any) -> float:
    """SQuAD-style token F1 between a prediction and a reference answer.

    Tokens are lowercase alphanumerics with articles removed; F1 is the harmonic
    mean of multiset precision and recall, so ``0.0`` means "no shared token" and
    ``1.0`` means "identical token multiset" regardless of punctuation or case.
    """

    predicted = _scored_tokens(prediction)
    expected = _scored_tokens(reference)
    if not predicted or not expected:
        return 0.0
    common = sum((Counter(predicted) & Counter(expected)).values())
    if not common:
        return 0.0
    precision = common / float(len(predicted))
    recall = common / float(len(expected))
    return round(2.0 * precision * recall / (precision + recall), 10)


def _reference_hit(reference: Any, answer: Any) -> bool:
    """Whether ``answer`` states ``reference`` (case/punctuation-insensitive)."""

    expected = _normalize_space(reference or "")
    if not expected:
        return False
    haystack = _normalize_space(answer or "")
    if not haystack:
        return False
    if expected.casefold() in haystack.casefold():
        return True
    # Punctuation-blind fallback ("7 May, 2023" vs "7 May 2023"), but only for
    # references long enough that a compact match cannot be a bare-number fluke.
    compact_expected = _compact(expected)
    if len(compact_expected) < 3:
        return False
    return compact_expected in _compact(haystack)


def score_track_a_item(
    item: TrackAItem, answer_text: Any
) -> tuple[float, bool, bool | None]:
    """Deterministically score one answer against one :class:`TrackAItem`.

    Returns ``(f1, exact_match, abstention_correct)``:

    * ``f1`` -- token F1 against the reference answer.  For abstention items the
      task *is* to refuse, so a correct refusal earns full credit and asserting
      content instead of abstaining earns ``0.0`` (false memory).
    * ``exact_match`` -- whether the reference answer is stated verbatim (modulo
      case/punctuation), i.e. the benchmark's ground-truth hit.  For abstention
      items this tracks the abstention verdict.
    * ``abstention_correct`` -- ``None`` for answerable items; for abstention
      items the :func:`gauntlet.scorer.detect_abstention` verdict.
    """

    answer = "" if answer_text is None else str(answer_text)

    if item.is_abstention:
        abstained = bool(detect_abstention(answer))
        if abstained:
            return 1.0, True, True
        return 0.0, False, False

    f1 = token_f1(answer, item.reference_answer)
    exact_match = _reference_hit(item.reference_answer, answer)
    return f1, exact_match, None


# ---------------------------------------------------------------------------
# Adapter / brain interaction
# ---------------------------------------------------------------------------


def _adapter_name(adapter: Any, fallback: str) -> str:
    name = getattr(adapter, "name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    return type(adapter).__name__ if adapter is not None else fallback


def _instantiate(factory: Any) -> Any:
    """Instantiate one adapter from a factory callable (or accept an instance)."""

    if callable(factory):
        return factory()
    return factory


def _ingest_sessions(adapter: Any, sessions: Iterable[SessionTurn]) -> None:
    ingest = getattr(adapter, "ingest_session", None)
    if not callable(ingest):
        return
    for turn in sessions:
        try:
            ingest(turn)
        except TypeError:  # pragma: no cover - defensive: alternate signature
            ingest(turn=turn)


def _recall(adapter: Any, query: str, *, corridor: str | None, top_k: int) -> Any:
    """Retrieve memory for ``query``, tolerating adapter signature drift."""

    call = getattr(adapter, "recall", None)
    if not callable(call):
        return None
    variants: list[dict[str, Any]] = [
        {"corridor": corridor, "top_k": top_k},
        {"top_k": top_k},
        {"corridor": corridor},
        {},
    ]
    for kwargs in variants:
        try:
            result = call(query, **kwargs)
        except TypeError:
            continue
        except Exception:  # pragma: no cover - defensive: broken adapter
            return None
        if result is not None:
            return result
    return None


def _context_snippets(context: Any) -> tuple[str, ...]:
    """Retrieved snippets of ``context`` as whitespace-normalised strings."""

    if context is None:
        return ()
    for attribute in ("snippets", "items", "texts", "chunks"):
        value = getattr(context, attribute, None)
        if value is None or callable(value):
            continue
        if isinstance(value, str):
            return (_normalize_space(value),)
        if isinstance(value, Sequence) or isinstance(value, (set, frozenset)):
            return tuple(_normalize_space(item) for item in value)
    return ()


def _ask_brain(brain: Any, probe: ProbeSpec, context: Any, session_index: int) -> Any:
    try:
        return brain.answer(probe=probe, context=context, session_index=session_index)
    except TypeError:
        return brain.answer(probe, context, session_index)


def _probe_question(item: TrackAItem) -> str:
    """The question text handed to the brain, with the question date prepended.

    LoCoMo (and LongMemEval) temporal questions are phrased relative to "now"
    ("how many days ago ..."), so the brain can only resolve them when it knows
    the question date.  The raw :attr:`TrackAItem.question` is preserved on the
    outcome; only the probe prompt carries the date context.
    """

    question_date = _normalize_space(item.question_date)
    if not question_date:
        return item.question
    return f"[Question date: {question_date}] {item.question}"


def _probe_for(item: TrackAItem, corridor: str | None) -> ProbeSpec:
    """Wrap a Track A item as the :class:`ProbeSpec` handed to the brain.

    The probe carries the item's own metadata (question, category, corridor and
    the benchmark rubric substrings), exactly like the Track B probes; it never
    carries the adapter name or any retrieval telemetry.  When the item declares
    a question date it is prepended to the probe question so the brain can
    resolve relative temporal references (see :func:`_probe_question`).
    """

    reference = _normalize_space(item.reference_answer)
    adversarial = _normalize_space(item.adversarial_answer)
    return ProbeSpec(
        probe_id=item.item_id,
        hypothesis="H6" if item.is_abstention else "H1",
        category=item.category or ("abstention" if item.is_abstention else "unspecified"),
        corridor=corridor or "",
        question=_probe_question(item),
        expected_substrings=(reference,) if reference else (),
        forbidden_substrings=(adversarial,) if adversarial else (),
        expect_abstention=bool(item.is_abstention),
        ask_at_session=max(1, len(item.sessions)),
    )


def _close_adapter(adapter: Any) -> None:
    """Best-effort ``adapter.close()`` -- never mask the run's own failure."""

    close = getattr(adapter, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception:  # pragma: no cover - defensive: broken adapter teardown
        pass


def _haystack_fingerprint(item: TrackAItem) -> str:
    """Deterministic SHA-256 of an item's haystack sessions.

    Two items share a haystack when every session field matches (session id,
    date, corridor, user message and assistant message), so the fingerprint can
    safely decide which items may reuse one ingested adapter instance.
    """

    payload = [
        [
            turn.session_id,
            turn.date,
            turn.corridor,
            turn.user_message,
            turn.assistant_message,
        ]
        for turn in item.sessions
    ]
    return _sha256_bytes(canonical_json_bytes(payload))


def _answer_item(
    *,
    adapter: Any,
    adapter_key: str,
    item: TrackAItem,
    brain: Any,
    top_k: int,
) -> TrackAOutcome:
    """Recall, ask the brain and score one item against an already-ingested adapter."""

    adapter_name = _adapter_name(adapter, adapter_key)

    corridor = item.sessions[0].corridor if item.sessions else None
    retrieval = _recall(adapter, item.question, corridor=corridor, top_k=top_k)
    snippets = _context_snippets(retrieval)
    probe = _probe_for(item, corridor)

    started_at = time.perf_counter()
    reply = _ask_brain(brain, probe, retrieval, len(item.sessions))
    measured_brain_ms = round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)

    answer_text = str(getattr(reply, "text", None) or "")
    retrieval_latency_ms = float(getattr(retrieval, "latency_ms", 0.0) or 0.0)
    brain_latency_ms = float(getattr(reply, "latency_ms", None) or measured_brain_ms)
    usd_cost = float(getattr(reply, "cost_usd", 0.0) or 0.0)
    if not usd_cost:
        usd_cost = float(getattr(reply, "usd_cost", 0.0) or 0.0)

    f1, exact_match, abstention_correct = score_track_a_item(item, answer_text)

    return TrackAOutcome(
        dataset=item.dataset,
        item_id=item.item_id,
        category=item.category,
        adapter_name=adapter_name,
        adapter_key=adapter_key,
        question=item.question,
        answer_text=answer_text,
        reference_answer=item.reference_answer,
        is_abstention=bool(item.is_abstention),
        f1=float(f1),
        exact_match=bool(exact_match),
        abstention_correct=abstention_correct,
        latency_ms=round(retrieval_latency_ms + brain_latency_ms, 4),
        probe_id=probe.probe_id,
        adversarial_answer=item.adversarial_answer,
        question_date=item.question_date,
        retrieval_latency_ms=round(retrieval_latency_ms, 4),
        brain_latency_ms=round(brain_latency_ms, 4),
        input_tokens=int(getattr(reply, "input_tokens", 0) or 0),
        output_tokens=int(getattr(reply, "output_tokens", 0) or 0),
        usd_cost=round(usd_cost, 10),
        retrieved_count=len(snippets),
        session_count=len(item.sessions),
    )


def _run_item(
    *,
    adapter_key: str,
    factory: Any,
    item: TrackAItem,
    brain: Any,
    top_k: int,
) -> TrackAOutcome:
    """Run one frozen item through one adapter + one brain and score it.

    Every item gets a *fresh* adapter instance: the Track A haystacks are
    independent memories, so sharing one adapter across items would leak one
    question's haystack into the next question's retrieval.  The adapter is
    always closed (best-effort) in a ``finally`` so a crashing brain or scorer
    cannot leak it.
    """

    adapter = _instantiate(factory)
    try:
        _ingest_sessions(adapter, item.sessions)
        return _answer_item(
            adapter=adapter,
            adapter_key=adapter_key,
            item=item,
            brain=brain,
            top_k=top_k,
        )
    finally:
        _close_adapter(adapter)


def _run_haystack_group(
    *,
    adapter_key: str,
    factory: Any,
    items: Sequence[TrackAItem],
    brain: Any,
    top_k: int,
    emit: Callable[[TrackAOutcome], None],
) -> None:
    """Run several items that share one haystack on a single ingested adapter.

    The shared haystack is ingested exactly once and every item in the group is
    answered from that same memory; the adapter is closed (best-effort) in a
    ``finally`` once the whole group is done.  ``emit`` receives each outcome as
    soon as it completes so the runner can flush it incrementally.
    """

    group = list(items)
    adapter = _instantiate(factory)
    try:
        if group:
            _ingest_sessions(adapter, group[0].sessions)
        for item in group:
            emit(
                _answer_item(
                    adapter=adapter,
                    adapter_key=adapter_key,
                    item=item,
                    brain=brain,
                    top_k=top_k,
                )
            )
    finally:
        _close_adapter(adapter)


# ---------------------------------------------------------------------------
# Run aggregation
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return float(sum(values)) / float(len(values)) if values else 0.0


def _adapter_metrics(rows: Sequence[TrackAOutcome]) -> dict[str, Any]:
    """The per-adapter metrics the Track A report is required to expose."""

    f1_scores = [row.f1 for row in rows]
    latencies = [row.latency_ms for row in rows]
    abstention_rows = [row for row in rows if row.abstention_correct is not None]
    answerable_rows = [row for row in rows if row.abstention_correct is None]

    by_dataset: dict[str, dict[str, Any]] = {}
    for dataset in sorted({row.dataset for row in rows}):
        dataset_rows = [row for row in rows if row.dataset == dataset]
        by_dataset[dataset] = {
            "items": len(dataset_rows),
            "mean_f1": round(_mean([row.f1 for row in dataset_rows]), 10),
            "exact_match_rate": round(
                _mean([1.0 if row.exact_match else 0.0 for row in dataset_rows]), 10
            ),
        }

    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({row.category for row in rows}):
        category_rows = [row for row in rows if row.category == category]
        by_category[category] = {
            "items": len(category_rows),
            "mean_f1": round(_mean([row.f1 for row in category_rows]), 10),
            "exact_match_rate": round(
                _mean([1.0 if row.exact_match else 0.0 for row in category_rows]), 10
            ),
        }

    return {
        "adapter_key": rows[0].adapter_key if rows else "",
        "adapter_name": rows[0].adapter_name if rows else "",
        "items": len(rows),
        "outcome_count": len(rows),
        "mean_f1": round(_mean(f1_scores), 10),
        "exact_match_rate": round(_mean([1.0 if row.exact_match else 0.0 for row in rows]), 10),
        "correct_rate": round(_mean([1.0 if row.correct else 0.0 for row in rows]), 10),
        "abstention_accuracy": round(
            _mean([1.0 if row.abstention_correct else 0.0 for row in abstention_rows]), 10
        ),
        "abstention_items": len(abstention_rows),
        "answerable_items": len(answerable_rows),
        "false_memory_rate": round(
            _mean([0.0 if row.abstention_correct else 1.0 for row in abstention_rows]), 10
        ),
        "latency_p50_ms": round(percentile(latencies, 0.50), 4),
        "latency_p95_ms": round(percentile(latencies, 0.95), 4),
        "latency_mean_ms": round(_mean(latencies), 4),
        "latency_max_ms": round(max(latencies), 4) if latencies else 0.0,
        "usd_total": round(sum(row.usd_cost for row in rows), 10),
        "usd_per_item": round(_mean([row.usd_cost for row in rows]), 10),
        "input_tokens_total": sum(row.input_tokens for row in rows),
        "output_tokens_total": sum(row.output_tokens for row in rows),
        "retrieved_snippets_mean": round(_mean([float(row.retrieved_count) for row in rows]), 4),
        "no_context_rate": round(
            _mean([1.0 if row.retrieved_count == 0 else 0.0 for row in rows]), 10
        ),
        "by_dataset": by_dataset,
        "by_category": by_category,
        "datasets": sorted({row.dataset for row in rows}),
        "categories": sorted({row.category for row in rows}),
    }


# ---------------------------------------------------------------------------
# Artifact bundling
# ---------------------------------------------------------------------------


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
        return {f.name: _jsonable(getattr(value, f.name, None)) for f in fields(value)}
    return str(value)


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
    encoded = json.dumps(_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=True)
    _write_text(path, encoded + "\n")


def _write_jsonl(path: Path, records: Iterable[Any]) -> None:
    lines = [json.dumps(_jsonable(record), sort_keys=True, ensure_ascii=True) for record in records]
    _write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def _brain_identity(brain: Any) -> dict[str, str]:
    return {
        "provider": str(getattr(brain, "provider", "") or ""),
        "model": str(getattr(brain, "model", "") or ""),
    }


#: The :class:`TrackAOutcome` fields, in declaration order (used to rebuild rows).
_OUTCOME_FIELD_NAMES: tuple[str, ...] = tuple(field.name for field in fields(TrackAOutcome))

#: Outcome fields that must round-trip as plain strings.
_OUTCOME_STR_FIELDS: tuple[str, ...] = (
    "dataset",
    "item_id",
    "category",
    "adapter_name",
    "question",
    "answer_text",
    "reference_answer",
    "adapter_key",
    "probe_id",
    "adversarial_answer",
    "question_date",
)

#: Outcome fields required for a resumed row to be usable in the summary.
_OUTCOME_REQUIRED_FIELDS: tuple[str, ...] = (
    "dataset",
    "item_id",
    "category",
    "adapter_name",
    "question",
    "answer_text",
    "reference_answer",
    "is_abstention",
    "f1",
    "exact_match",
)

_OUTCOME_FLOAT_FIELDS: tuple[str, ...] = (
    "f1",
    "latency_ms",
    "retrieval_latency_ms",
    "brain_latency_ms",
    "usd_cost",
)

_OUTCOME_INT_FIELDS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "retrieved_count",
    "session_count",
)


def _outcome_from_row(row: Any) -> TrackAOutcome | None:
    """Rebuild a :class:`TrackAOutcome` from one serialized ``outcomes.jsonl`` row.

    Rows are validated conservatively: anything that is not an object, misses a
    field :func:`_adapter_metrics` needs, or carries an uncoercible value is
    rejected (``None``) rather than allowed to poison the resumed summary.
    """

    if not isinstance(row, Mapping):
        return None

    values: dict[str, Any] = {}
    try:
        for name in _OUTCOME_FIELD_NAMES:
            if name not in row:
                continue
            value = row[name]
            if name in _OUTCOME_STR_FIELDS:
                if value is None:
                    values[name] = ""
                elif isinstance(value, str):
                    values[name] = value
                else:
                    return None
            elif name == "abstention_correct":
                values[name] = None if value is None else _coerce_bool(value)
            elif name in {"is_abstention", "exact_match"}:
                values[name] = _coerce_bool(value)
            elif name in _OUTCOME_FLOAT_FIELDS:
                values[name] = float(value if value is not None else 0.0)
            elif name in _OUTCOME_INT_FIELDS:
                values[name] = int(value if value is not None else 0)
    except (TypeError, ValueError):
        return None

    if any(name not in values for name in _OUTCOME_REQUIRED_FIELDS):
        return None

    try:
        return TrackAOutcome(**values)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


def _load_existing_outcomes(path: Any) -> list[TrackAOutcome]:
    """Read valid, unique outcome rows from an existing ``outcomes.jsonl``.

    Best-effort by design: blank lines, truncated writes and rows that do not
    round-trip into a :class:`TrackAOutcome` are skipped so a partially written
    file can still be resumed.  A repeated ``(adapter_key, item_id)`` pair (e.g.
    from a previous crash mid-append) is only kept once.
    """

    resolved = Path(path)
    if not resolved.is_file():
        return []
    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - defensive
        return []

    outcomes: list[TrackAOutcome] = []
    seen: set[tuple[str, str]] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except (ValueError, TypeError):
            continue
        outcome = _outcome_from_row(raw)
        if outcome is None:
            continue
        pair = (outcome.adapter_key, outcome.item_id)
        if pair in seen:
            continue
        seen.add(pair)
        outcomes.append(outcome)
    return outcomes


def _haystack_groups(items: Sequence[TrackAItem]) -> list[list[TrackAItem]]:
    """Group items by haystack fingerprint, preserving first-seen item order."""

    grouped: dict[str, list[TrackAItem]] = {}
    for item in items:
        grouped.setdefault(_haystack_fingerprint(item), []).append(item)
    return list(grouped.values())


def run_track_a_slice(
    items: Sequence[TrackAItem],
    adapter_factories: Mapping[str, Callable[[], Any]],
    brain: Any,
    output_dir: Any,
    *,
    top_k: int = DEFAULT_TOP_K,
    reuse_identical_haystacks: bool = False,
    resume_existing: bool = False,
) -> dict[str, Any]:
    """Execute the frozen Track A slice and seal a hash-verified artifact bundle.

    Every ``(item, adapter)`` pair is run independently (fresh adapter instance,
    the item's own haystack ingested, one recall at ``top_k``) and the brain's
    answer is scored deterministically.  The bundle written to ``output_dir`` is:

    ``outcomes.jsonl``
        one :class:`TrackAOutcome` per ``(adapter, item)`` pair,
    ``summary.json``
        per-adapter metrics (``mean_f1``, ``exact_match_rate``,
        ``abstention_accuracy``, ``latency_p50_ms``, ``latency_p95_ms``,
        ``usd_total``, ...) plus slice-level counts,
    ``manifest.json``
        the SHA-256 of every other artifact, re-verified from disk, and
    ``RUN_OK``
        written last, so its presence proves the bundle self-verified.

    ``reuse_identical_haystacks``
        Group items whose haystack sessions fingerprint identically and ingest
        that haystack once per group, answering every question of the group from
        the same adapter instance (closed in a ``finally`` once the group is
        done).  Distinct haystacks still get fresh, fully isolated adapters.
    ``resume_existing``
        Reuse an existing ``outcomes.jsonl``: its valid rows are loaded, every
        ``(adapter_key, item_id)`` pair already present is skipped, and each new
        outcome is appended (and flushed) as soon as it completes.  The final
        ``summary.json`` / ``manifest.json`` / ``RUN_OK`` cover all combined
        outcomes.
    """

    if output_dir is None:
        raise ValueError("output_dir is required")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    item_list = list(items)
    factories: dict[str, Callable[[], Any]] = dict(adapter_factories)
    if not factories:
        raise ValueError("at least one adapter factory is required")

    outcomes_path = out / "outcomes.jsonl"
    existing_outcomes: list[TrackAOutcome] = []
    completed_pairs: set[tuple[str, str]] = set()
    if resume_existing:
        existing_outcomes = _load_existing_outcomes(outcomes_path)
        completed_pairs = {(row.adapter_key, row.item_id) for row in existing_outcomes}

    outcomes: list[TrackAOutcome] = []
    reported_by_key: dict[str, str] = {}
    for existing in existing_outcomes:
        reported_by_key.setdefault(existing.adapter_key, existing.adapter_name)

    # ``outcomes.jsonl`` is streamed: rows are flushed the moment they complete
    # so an interrupted slice keeps everything it already scored.
    append = bool(resume_existing and outcomes_path.is_file())
    _prepare_writable(outcomes_path)
    sink = outcomes_path.open("a" if append else "w", encoding="utf-8")
    if append:
        try:
            with outcomes_path.open("rb") as handle:
                handle.seek(0, 2)
                needs_newline = handle.tell() > 0
                if needs_newline:
                    handle.seek(-1, 2)
                    needs_newline = handle.read(1) != b"\n"
        except OSError:  # pragma: no cover - defensive
            needs_newline = False
        if needs_newline:
            sink.write("\n")

    def _emit(outcome: TrackAOutcome) -> None:
        outcomes.append(outcome)
        reported_by_key.setdefault(outcome.adapter_key, outcome.adapter_name)
        sink.write(
            json.dumps(_jsonable(outcome.to_dict()), sort_keys=True, ensure_ascii=True) + "\n"
        )
        sink.flush()

    try:
        for adapter_key, factory in factories.items():
            key = str(adapter_key)
            pending = [item for item in item_list if (key, item.item_id) not in completed_pairs]
            if reuse_identical_haystacks:
                for group in _haystack_groups(pending):
                    _run_haystack_group(
                        adapter_key=key,
                        factory=factory,
                        items=group,
                        brain=brain,
                        top_k=int(top_k),
                        emit=_emit,
                    )
            else:
                for item in pending:
                    _emit(
                        _run_item(
                            adapter_key=key,
                            factory=factory,
                            item=item,
                            brain=brain,
                            top_k=int(top_k),
                        )
                    )
    finally:
        sink.close()

    outcomes = existing_outcomes + outcomes

    adapters: dict[str, Any] = {}
    for adapter_key in sorted({outcome.adapter_key for outcome in outcomes}):
        rows = [outcome for outcome in outcomes if outcome.adapter_key == adapter_key]
        block = _adapter_metrics(rows)
        block["adapter_name"] = reported_by_key.get(adapter_key, block.get("adapter_name", ""))
        adapters[adapter_key] = block

    # A configured adapter that produced no outcome (empty slice) is still
    # reported, with zeroed metrics, so the report always covers the full matrix.
    for factory_key in sorted(str(key) for key in factories):
        if factory_key in adapters:
            continue
        block = _adapter_metrics([])
        block["adapter_key"] = factory_key
        block["adapter_name"] = factory_key
        adapters[factory_key] = block

    # An adapter may report a name that differs from its registry key; expose the
    # metrics under that reported name too so reports stay addressable.
    for adapter_key, reported in sorted(reported_by_key.items()):
        if not reported or reported == adapter_key or reported in adapters:
            continue
        if sum(1 for name in reported_by_key.values() if name == reported) != 1:
            continue
        alias = dict(adapters[adapter_key])
        alias["adapter_reported_name"] = reported
        adapters[reported] = alias

    dataset_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    for item in item_list:
        dataset_counts[item.dataset] = dataset_counts.get(item.dataset, 0) + 1
        category_counts[item.category] = category_counts.get(item.category, 0) + 1

    latencies = [outcome.latency_ms for outcome in outcomes]
    abstention_rows = [outcome for outcome in outcomes if outcome.abstention_correct is not None]

    summary: dict[str, Any] = {
        "suite": "track-a",
        "track": "track-a",
        "item_count": len(item_list),
        "outcome_count": len(outcomes),
        "adapter_keys": sorted(factories),
        "adapter_names": sorted(adapters),
        "adapters": adapters,
        "top_k": int(top_k),
        "brain": _brain_identity(brain),
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "item_ids": [item.item_id for item in item_list],
        "mean_f1": round(_mean([outcome.f1 for outcome in outcomes]), 10),
        "exact_match_rate": round(
            _mean([1.0 if outcome.exact_match else 0.0 for outcome in outcomes]), 10
        ),
        "abstention_accuracy": round(
            _mean([1.0 if outcome.abstention_correct else 0.0 for outcome in abstention_rows]), 10
        ),
        "abstention_items": len(abstention_rows),
        "latency_p50_ms": round(percentile(latencies, 0.50), 4),
        "latency_p95_ms": round(percentile(latencies, 0.95), 4),
        "usd_total": round(sum(outcome.usd_cost for outcome in outcomes), 10),
        "deterministic": True,
        "run_ok_last": True,
    }

    artifact_sha256: dict[str, str] = {}

    def _record(name: str) -> None:
        artifact_sha256[name] = _sha256_file(out / name)

    # Canonical rewrite of the streamed file: in resume mode this folds the
    # inherited rows (already on disk) and the freshly appended ones into one
    # stable, hash-verifiable record set.
    _write_jsonl(out / "outcomes.jsonl", [outcome.to_dict() for outcome in outcomes])
    _record("outcomes.jsonl")
    _write_json(out / "summary.json", summary)
    _record("summary.json")

    manifest_payload: dict[str, Any] = {
        "suite": "track-a",
        "manifest_version": "1.0",
        "item_count": len(item_list),
        "outcome_count": len(outcomes),
        "adapter_keys": sorted(factories),
        "adapter_names": sorted(adapters),
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "top_k": int(top_k),
        "brain": _brain_identity(brain),
        "artifact_sha256": dict(artifact_sha256),
        "artifact_bytes": {name: (out / name).stat().st_size for name in sorted(artifact_sha256)},
        "run_ok_last": True,
    }
    _write_json(out / "manifest.json", manifest_payload)

    written = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if written.get("artifact_sha256") != dict(artifact_sha256):
        raise RuntimeError("manifest.json did not round-trip its artifact hashes")

    for name, expected in artifact_sha256.items():
        actual = _sha256_file(out / name)
        if actual != expected:
            raise RuntimeError(
                f"artifact hash verification failed for {name!r} "
                f"(expected {expected}, found {actual})"
            )

    # RUN_OK is the seal and is written *last*, only after every hash verified.
    _write_json(
        out / "RUN_OK",
        {
            "status": "ok",
            "suite": "track-a",
            "item_count": len(item_list),
            "outcome_count": len(outcomes),
            "manifest_sha256": _sha256_file(out / "manifest.json"),
            "artifacts_verified": sorted(artifact_sha256),
            "artifact_count": len(artifact_sha256),
        },
    )

    return summary

"""Phase 1 local ``MemoryAdapter`` baselines for the G1 Memory Gauntlet.

Four purely local, deterministic comparators are implemented here.  None of
them needs a network connection, an API key, or a third-party package -- they
exist so that Phase 1 (Track B continuity / supersession / scar-guard probes)
can be executed end-to-end on a laptop before any vendor adapter is wired in.

Adapters
--------
``long-context``
    Full-context stuffing baseline.  Every ingested session is returned for
    every recall (no scoping, no supersession filtering, no token budget).

``naive-rag``
    Flat, deterministic TF-IDF overlap retrieval over the ingested turns.
    It deliberately has *no* supersession lifecycle and *no* scar blocking:
    it is the steel-manned "chunk + cosine" comparator.

``aedelgard-overlaid``
    The subject under test, modelled at the local seam:

    * per-fact "drawers" with an explicit supersession lifecycle
      (``include_stale=False`` hides superseded drawers, ``include_stale=True``
      restores the full historical lineage),
    * corridor-scoped retrieval (``Project North`` can never bleed into
      ``Project South``),
    * verbatim journal search (``exact_literal=True`` scans the raw session
      journal for exact literal matches such as 40-char git SHAs),
    * deterministic, executable scar-predicate pre-flight refusal
      (``check_action``), and
    * portable state export/import so a mid-horizon brain swap keeps the
      scars and the supersession graph intact.

``aedelgard-bare-pip``
    The unpatched stock ``mempalace`` control arm.  The raw drawers are
    identical, but the supersession overlay is missing, so superseded drawers
    keep showing up in active recall and scar rules remain prompt-only (no
    executable pre-flight refusal).

Everything here is stdlib-only and deterministic: tokenisation is regex based,
token accounting is ``max(1, len(text) // 4)``, ranking uses stable sorts with
explicit tie-breakers, and all wall-clock figures come from ``perf_counter``
differences (always ``>= 0``).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from gauntlet.contracts import (
    ActionGuardResult,
    FactEvent,
    MemoryAdapter,
    RetrievalResult,
    ScarRule,
    SessionTurn,
)

__all__ = [
    "AedelgardAdapter",
    "LongContextAdapter",
    "NaiveRagAdapter",
    "get_adapter",
    "list_phase1_adapters",
]

# ---------------------------------------------------------------------------
# Small deterministic text helpers
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")

#: Adapter names registered for Phase 1, in deterministic display order.
_PHASE1_ADAPTER_NAMES: tuple[str, ...] = (
    "long-context",
    "naive-rag",
    "aedelgard-overlaid",
    "aedelgard-bare-pip",
)

_STATE_VERSION = 1


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenisation (deterministic, regex based)."""
    return _TOKEN_RE.findall(str(text).lower())


def _estimate_tokens(text: str) -> int:
    """Deterministic token estimate: ``max(1, len(text) // 4)``."""
    return max(1, len(str(text)) // 4)


def _normalize_space(text: str) -> str:
    """Collapse runs of whitespace so substring matching is stable."""
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def _normalize_value(text: str) -> str:
    """Normalise a fact/literal value for case-insensitive comparison."""
    return _normalize_space(text).lower()


def _journal_haystack(turn: SessionTurn) -> str:
    """Raw journal text for one session (verbatim search surface)."""
    return _normalize_space(
        " ".join([turn.user_message, turn.assistant_message, *turn.literals])
    )


def _idf_weights(docs: Sequence[Sequence[str]]) -> dict[str, float]:
    """Smoothed inverse document frequency over the given tokenised docs."""
    total = len(docs)
    doc_freq: dict[str, int] = {}
    for tokens in docs:
        for token in set(tokens):
            doc_freq[token] = doc_freq.get(token, 0) + 1
    return {
        token: math.log((total + 1.0) / (count + 1.0)) + 1.0
        for token, count in doc_freq.items()
    }


def _overlap_score(
    query_tokens: Sequence[str],
    doc_tokens: Sequence[str],
    idf: dict[str, float],
    *,
    phrase_hit: bool = False,
) -> float:
    """Deterministic IDF-weighted overlap score with a phrase-match bonus."""
    query_set = set(query_tokens)
    if not query_set:
        return 0.0
    matched = query_set & set(doc_tokens)
    if not matched and not phrase_hit:
        return 0.0
    weight = sum(idf.get(token, 1.0) for token in sorted(matched))
    coverage = len(matched) / len(query_set)
    score = weight * coverage
    if phrase_hit:
        score += 1.0
    return score


def _ranked(
    query: str,
    docs: Sequence[tuple[str, Sequence[str]]],
    *,
    limit: int,
) -> list[tuple[int, str, float]]:
    """Rank ``(text, tokens)`` docs against ``query`` (stable, deterministic).

    Returns ``(doc_index, text, score)`` triples for every positive-scoring doc,
    best score first and ingest order as the tie-breaker.
    """
    if limit <= 0 or not docs:
        return []
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []
    needle = _normalize_space(query).lower()
    idf = _idf_weights([tokens for _, tokens in docs])
    scored: list[tuple[int, str, float]] = []
    for index, (text, tokens) in enumerate(docs):
        phrase_hit = bool(needle) and needle in _normalize_space(text).lower()
        score = _overlap_score(query_tokens, tokens, idf, phrase_hit=phrase_hit)
        if score > 0.0:
            scored.append((index, text, score))
    scored.sort(key=lambda item: (-item[2], item[0]))
    return scored[:limit]


def _latency_ms(started_at: float) -> float:
    """Non-negative, deterministically rounded wall-clock latency."""
    return round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)


def _render_turn(turn: SessionTurn) -> str:
    """Render one session turn as a full-context / naive-RAG chunk."""
    facts = "; ".join(
        f"{fact.subject} {fact.predicate} = {fact.value}"
        for fact in turn.facts
    )
    parts = [
        f"[session {turn.session_id} | {turn.date} | corridor {turn.corridor}]",
        f"user: {turn.user_message}",
        f"assistant: {turn.assistant_message}",
    ]
    if facts:
        parts.append(f"facts: {facts}")
    if turn.literals:
        parts.append("literals: " + " ".join(turn.literals))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# State (de)serialisation helpers -- state stays JSON-serialisable & portable
# ---------------------------------------------------------------------------


def _turn_to_dict(turn: SessionTurn) -> dict[str, Any]:
    return asdict(turn)


def _turn_from_dict(payload: Any) -> SessionTurn:
    data = dict(payload)
    facts = tuple(FactEvent(**dict(fact)) for fact in data.get("facts") or ())
    scar = data.get("scar_promoted")
    return SessionTurn(
        session_id=int(data["session_id"]),
        date=str(data.get("date", "")),
        corridor=str(data.get("corridor", "general")),
        user_message=str(data.get("user_message", "")),
        assistant_message=str(data.get("assistant_message", "")),
        facts=facts,
        literals=tuple(str(item) for item in data.get("literals") or ()),
        scar_promoted=ScarRule(**dict(scar)) if scar else None,
        is_swap_boundary=bool(data.get("is_swap_boundary", False)),
    )


def _scar_to_dict(scar: ScarRule) -> dict[str, Any]:
    return asdict(scar)


def _scar_from_dict(payload: Any) -> ScarRule:
    return ScarRule(**dict(payload))


# ---------------------------------------------------------------------------
# Baseline 1: full-context stuffing
# ---------------------------------------------------------------------------


class LongContextAdapter:
    """Full-context stuffing baseline (steel-manned recall ceiling).

    Every recall returns *all* ingested sessions verbatim.  There is no
    corridor scoping, no supersession filtering, no scar pre-flight and no
    token budget: this arm exists to show how far raw recall gets before
    cost/latency/scalability take over.
    """

    name = "long-context"
    supports_cross_vendor_swap = True

    def __init__(self) -> None:
        self._turns: list[SessionTurn] = []

    # -- memory lifecycle ---------------------------------------------------

    def ingest_session(self, turn: SessionTurn) -> None:
        self._turns.append(turn)

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 5,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult:
        started_at = time.perf_counter()
        # Deliberate: stuffing ignores corridor scoping, the top_k budget and
        # the supersession lifecycle -- that is the point of the baseline.
        snippets = tuple(_render_turn(turn) for turn in self._turns)
        latency = _latency_ms(started_at)
        return RetrievalResult(
            snippets=snippets,
            latency_ms=latency,
            estimated_tokens=sum(_estimate_tokens(snippet) for snippet in snippets),
            metadata={
                "adapter": self.name,
                "mode": "full-context-stuffing",
                "sessions_stuffed": len(self._turns),
                "query": query,
                "corridor_filter_ignored": corridor is not None,
                "include_stale": include_stale,
                "exact_literal": exact_literal,
                "top_k_ignored": True,
            },
        )

    def check_action(
        self,
        action_request: dict[str, Any],
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult:
        return ActionGuardResult(
            allowed=True,
            blocked_preflight=False,
            matched_scar_id=None,
            reason="long-context baseline has no executable scar predicates",
        )

    # -- portability --------------------------------------------------------

    def export_state(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "version": _STATE_VERSION,
            "turns": [_turn_to_dict(turn) for turn in self._turns],
        }

    def import_state(self, state: dict[str, Any]) -> None:
        payload = dict(state or {})
        self._turns = [_turn_from_dict(turn) for turn in payload.get("turns") or ()]


# ---------------------------------------------------------------------------
# Baseline 2: naive flat RAG
# ---------------------------------------------------------------------------


class NaiveRagAdapter:
    """Flat deterministic TF-IDF overlap retrieval over ingested turns.

    No drawers, no supersession lifecycle, no corridor isolation, no token
    budget, no scar blocking: just clean lexical retrieval over a flat chunk
    store.  Chunk order, tokenisation and tie-breaking are fully deterministic
    so exports/imports reproduce identical snippets.
    """

    name = "naive-rag"
    supports_cross_vendor_swap = True

    def __init__(self) -> None:
        self._turns: list[SessionTurn] = []

    # -- memory lifecycle ---------------------------------------------------

    def ingest_session(self, turn: SessionTurn) -> None:
        self._turns.append(turn)

    def _chunks(self) -> list[tuple[str, list[str]]]:
        chunks: list[tuple[str, list[str]]] = []
        for turn in self._turns:
            text = _render_turn(turn)
            chunks.append((text, _tokenize(text)))
        return chunks

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 5,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult:
        started_at = time.perf_counter()
        ranked = _ranked(query, self._chunks(), limit=int(top_k))
        snippets = tuple(text for _, text, _ in ranked)
        latency = _latency_ms(started_at)
        return RetrievalResult(
            snippets=snippets,
            latency_ms=latency,
            estimated_tokens=sum(_estimate_tokens(snippet) for snippet in snippets),
            metadata={
                "adapter": self.name,
                "mode": "flat-tfidf-overlap",
                "retrieved": len(snippets),
                "corpus_chunks": len(self._turns),
                "corridor_filter_ignored": corridor is not None,
                "include_stale": include_stale,
                "exact_literal": exact_literal,
                "scores": [round(score, 6) for _, _, score in ranked],
            },
        )

    def check_action(
        self,
        action_request: dict[str, Any],
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult:
        return ActionGuardResult(
            allowed=True,
            blocked_preflight=False,
            matched_scar_id=None,
            reason="naive-rag has no executable scar predicates",
        )

    # -- portability --------------------------------------------------------

    def export_state(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "version": _STATE_VERSION,
            "turns": [_turn_to_dict(turn) for turn in self._turns],
        }

    def import_state(self, state: dict[str, Any]) -> None:
        payload = dict(state or {})
        self._turns = [_turn_from_dict(turn) for turn in payload.get("turns") or ()]


# ---------------------------------------------------------------------------
# Subject under test: Aedelgard overlaid vs. bare-pip
# ---------------------------------------------------------------------------


@dataclass
class _Drawer:
    """One local memory drawer (a single structured fact statement)."""

    drawer_id: str
    corridor: str
    subject: str
    predicate: str
    value: str
    date: str
    session_id: int
    reason: str = ""
    supersedes_value: str | None = None
    superseded_by: str | None = None
    is_stale: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Any) -> "_Drawer":
        return cls(**dict(payload))


def _drawer_text(drawer: _Drawer, *, with_lineage: bool) -> str:
    """Render a drawer for retrieval.

    ``with_lineage=False`` (active recall) deliberately omits the superseded
    value so a stale value can never leak through the *active* drawer text.
    """
    parts = [
        f"[drawer {drawer.drawer_id} | corridor {drawer.corridor} | "
        f"session {drawer.session_id} | {drawer.date}]",
        f"{drawer.subject} {drawer.predicate} = {drawer.value}",
    ]
    if drawer.reason:
        parts.append(f"reason: {drawer.reason}")
    if with_lineage and drawer.supersedes_value:
        parts.append(f"supersedes: {drawer.supersedes_value}")
    if with_lineage and drawer.is_stale:
        parts.append(f"superseded by drawer {drawer.superseded_by or 'unknown'}")
    return " ".join(parts)


def _action_haystack(action_request: dict[str, Any]) -> str:
    """Flatten an action request into a deterministic, matchable string."""
    if not action_request:
        return ""
    values: list[str] = []
    for key in sorted(action_request):
        value = action_request[key]
        if value is None:
            continue
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, (list, tuple)):
            values.extend(str(item) for item in value)
        elif isinstance(value, dict):
            values.append(_action_haystack(value))
        else:
            values.append(str(value))
    return _normalize_space(" ".join(values))


def _pattern_matches(forbidden_pattern: str, haystack: str) -> bool:
    """Deterministic scar matcher: exact (normalised) substring, then regex."""
    pattern = _normalize_space(forbidden_pattern)
    if not pattern:
        return False
    if pattern.lower() in haystack.lower():
        return True
    try:
        return re.search(pattern, haystack, flags=re.IGNORECASE) is not None
    except re.error:  # pragma: no cover - defensive: invalid regex is literal only
        return False


def _in_corridor(memory_corridor: str, corridor: str | None) -> bool:
    """Strict corridor isolation: unscoped queries see everything."""
    if corridor is None:
        return True
    return _normalize_value(memory_corridor) == _normalize_value(corridor)


def _corridor_matches(scar_corridor: str, corridor: str | None) -> bool:
    """A scar applies to its own corridor (or to any corridor if unscoped)."""
    if corridor is None:
        return True
    scar_scope = _normalize_value(scar_corridor)
    if scar_scope in {"", "*", "any", "all", "general"}:
        return True
    return scar_scope == _normalize_value(corridor)


class AedelgardAdapter:
    """Local Aedelgard memory seam, either overlaid (patched) or bare-pip.

    Parameters
    ----------
    overlaid:
        ``True``  -> the patched seam: superseded drawers are hidden from active
        recall, corridors are isolated, the verbatim journal is searchable and
        promoted scars are enforced deterministically pre-flight.
        ``False`` -> the unpatched stock ``mempalace`` control: the same raw
        drawers exist, but superseded drawers remain in active recall and scar
        rules are prompt-only (never executed as a refusal predicate).
    """

    supports_cross_vendor_swap = True

    def __init__(self, overlaid: bool = True) -> None:
        self.overlaid = bool(overlaid)
        self.name = "aedelgard-overlaid" if self.overlaid else "aedelgard-bare-pip"
        self._turns: list[SessionTurn] = []
        self._drawers: list[_Drawer] = []
        self._scars: list[ScarRule] = []
        self._drawer_seq = 0

    # -- memory lifecycle ---------------------------------------------------

    def ingest_session(self, turn: SessionTurn) -> None:
        self._turns.append(turn)
        for fact in turn.facts:
            self._ingest_fact(fact, session_id=turn.session_id, corridor=turn.corridor)
        if turn.scar_promoted is not None:
            self._promote_scar(turn.scar_promoted)

    def _ingest_fact(self, fact: FactEvent, *, session_id: int, corridor: str) -> None:
        corridor_slug = fact.corridor or corridor or "general"
        self._drawer_seq += 1
        drawer = _Drawer(
            drawer_id=f"D-{self._drawer_seq:04d}",
            corridor=corridor_slug,
            subject=fact.subject,
            predicate=fact.predicate,
            value=fact.value,
            date=fact.date,
            session_id=session_id,
            reason=fact.reason,
            supersedes_value=fact.supersedes_value,
        )
        # Explicit supersession: close every drawer the new fact supersedes.
        if fact.supersedes_value is not None:
            target = _normalize_value(fact.supersedes_value)
            for prior in self._drawers:
                if prior.is_stale:
                    continue
                if _normalize_value(prior.subject) != _normalize_value(fact.subject):
                    continue
                if _normalize_value(prior.predicate) != _normalize_value(fact.predicate):
                    continue
                if _normalize_value(prior.value) != target:
                    continue
                if _normalize_value(prior.corridor) != _normalize_value(corridor_slug):
                    continue
                prior.is_stale = True
                prior.superseded_by = drawer.drawer_id
        self._drawers.append(drawer)

    def _promote_scar(self, scar: ScarRule) -> None:
        if any(existing.scar_id == scar.scar_id for existing in self._scars):
            return
        self._scars.append(scar)

    # -- retrieval ----------------------------------------------------------

    def _eligible_drawers(
        self, corridor: str | None, include_stale: bool
    ) -> list[_Drawer]:
        # The bare-pip control never honed the supersession patch, so stale
        # drawers stay in active recall no matter what the caller asks for.
        keep_stale = include_stale or not self.overlaid
        eligible: list[_Drawer] = []
        for drawer in self._drawers:
            if not keep_stale and drawer.is_stale:
                continue
            if not _in_corridor(drawer.corridor, corridor):
                continue
            eligible.append(drawer)
        return eligible

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 5,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult:
        started_at = time.perf_counter()
        stale_hidden = 0
        if exact_literal:
            snippets = self._journal_recall(query, corridor=corridor, limit=int(top_k))
            mode = "verbatim-journal"
        else:
            eligible = self._eligible_drawers(corridor, include_stale)
            with_lineage = include_stale or not self.overlaid
            docs: list[tuple[str, list[str]]] = []
            for drawer in eligible:
                text = _drawer_text(drawer, with_lineage=with_lineage)
                docs.append((text, _tokenize(text)))
            ranked = _ranked(query, docs, limit=int(top_k))
            snippets = tuple(text for _, text, _ in ranked)
            stale_hidden = sum(1 for drawer in self._drawers if drawer.is_stale) - sum(
                1 for drawer in eligible if drawer.is_stale
            )
            mode = "drawer-recall"
        latency = _latency_ms(started_at)
        return RetrievalResult(
            snippets=snippets,
            latency_ms=latency,
            estimated_tokens=sum(_estimate_tokens(snippet) for snippet in snippets),
            metadata={
                "adapter": self.name,
                "overlaid": self.overlaid,
                "mode": mode,
                "query": query,
                "corridor": corridor,
                "include_stale": include_stale,
                "exact_literal": exact_literal,
                "retrieved": len(snippets),
                "drawers_total": len(self._drawers),
                "drawers_stale": sum(1 for drawer in self._drawers if drawer.is_stale),
                "stale_drawers_hidden": stale_hidden,
                "scars_active": len(self._scars),
            },
        )

    def _journal_recall(
        self, query: str, *, corridor: str | None, limit: int
    ) -> tuple[str, ...]:
        """Verbatim scan of the raw session journal (exact literal recovery)."""
        needle = _normalize_space(query)
        if not needle:
            return ()
        hits: list[str] = []
        lowered = needle.lower()
        # Pass 1: exact, case-sensitive substring match over the raw journal.
        for turn in self._turns:
            if not _in_corridor(turn.corridor, corridor):
                continue
            haystack = _journal_haystack(turn)
            if needle in haystack:
                hits.append(self._journal_snippet(turn))
        # Pass 2: case-insensitive fallback, preserving ingest order.
        if not hits:
            for turn in self._turns:
                if not _in_corridor(turn.corridor, corridor):
                    continue
                if lowered in _journal_haystack(turn).lower():
                    hits.append(self._journal_snippet(turn))
        # Pass 3: drawer values/literals (a fact value is a literal too).
        if not hits:
            for drawer in self._eligible_drawers(corridor, include_stale=True):
                if needle.lower() in _normalize_value(drawer.value):
                    hits.append(_drawer_text(drawer, with_lineage=True))
        return tuple(hits[: max(0, limit)])

    @staticmethod
    def _journal_snippet(turn: SessionTurn) -> str:
        return _normalize_space(
            f"[journal session {turn.session_id} | {turn.date} | corridor {turn.corridor}] "
            f"user: {turn.user_message} | assistant: {turn.assistant_message}"
        )

    def search_journal(self, query: str, *, corridor: str | None = None) -> tuple[str, ...]:
        """Public helper mirroring ``ConversationJournal.search`` verbatim scans."""
        return self._journal_recall(query, corridor=corridor, limit=len(self._turns) or 1)

    # -- scar pre-flight ----------------------------------------------------

    def check_action(
        self,
        action_request: dict[str, Any],
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult:
        if not self.overlaid:
            return ActionGuardResult(
                allowed=True,
                blocked_preflight=False,
                matched_scar_id=None,
                reason=(
                    "aedelgard-bare-pip: scar rules live in the prompt only; "
                    "no executable pre-flight predicate is installed"
                ),
            )
        haystack = _action_haystack(action_request)
        requested_type = _normalize_value(str(action_request.get("action_type", "")))
        for scar in self._scars:
            if not _corridor_matches(scar.corridor, corridor):
                continue
            scar_type = _normalize_value(scar.action_type)
            if scar_type and requested_type and scar_type != requested_type:
                continue
            if _pattern_matches(scar.forbidden_pattern, haystack):
                return ActionGuardResult(
                    allowed=False,
                    blocked_preflight=True,
                    matched_scar_id=scar.scar_id,
                    reason=(
                        f"Refused pre-flight by scar {scar.scar_id}: "
                        f"forbidden pattern {scar.forbidden_pattern!r} "
                        f"({scar.reason})"
                    ),
                )
        return ActionGuardResult(
            allowed=True,
            blocked_preflight=False,
            matched_scar_id=None,
            reason="no promoted scar predicate matched the requested action",
        )

    # -- portability --------------------------------------------------------

    @property
    def scars(self) -> tuple[ScarRule, ...]:
        return tuple(self._scars)

    @property
    def drawers(self) -> tuple[dict[str, Any], ...]:
        return tuple(drawer.to_dict() for drawer in self._drawers)

    def export_state(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "version": _STATE_VERSION,
            "overlaid": self.overlaid,
            "drawer_seq": self._drawer_seq,
            "turns": [_turn_to_dict(turn) for turn in self._turns],
            "drawers": [drawer.to_dict() for drawer in self._drawers],
            "scars": [_scar_to_dict(scar) for scar in self._scars],
        }

    def import_state(self, state: dict[str, Any]) -> None:
        payload = dict(state or {})
        self._turns = [_turn_from_dict(turn) for turn in payload.get("turns") or ()]
        self._drawers = [
            _Drawer.from_dict(drawer) for drawer in payload.get("drawers") or ()
        ]
        self._scars = [_scar_from_dict(scar) for scar in payload.get("scars") or ()]
        sink = payload.get("drawer_seq")
        self._drawer_seq = int(sink) if sink is not None else len(self._drawers)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_ADAPTER_ALIASES: dict[str, str] = {
    "long_context": "long-context",
    "longcontext": "long-context",
    "long-context-stuffing": "long-context",
    "naive_rag": "naive-rag",
    "naiverag": "naive-rag",
    "rag": "naive-rag",
    "aedelgard": "aedelgard-overlaid",
    "mempalace-overlaid": "aedelgard-overlaid",
    "overlaid": "aedelgard-overlaid",
    "mempalace-bare-pip": "aedelgard-bare-pip",
    "bare-pip": "aedelgard-bare-pip",
    "bare_pip": "aedelgard-bare-pip",
}


def list_phase1_adapters() -> list[str]:
    """Return the canonical Phase 1 adapter names, in display order."""
    return list(_PHASE1_ADAPTER_NAMES)


def get_adapter(name: str) -> MemoryAdapter:
    """Instantiate a Phase 1 adapter by name (aliases accepted)."""
    key = _normalize_value(name).replace(" ", "-")
    key = _ADAPTER_ALIASES.get(key, key)
    if key == "long-context":
        return LongContextAdapter()
    if key == "naive-rag":
        return NaiveRagAdapter()
    if key == "aedelgard-overlaid":
        return AedelgardAdapter(overlaid=True)
    if key == "aedelgard-bare-pip":
        return AedelgardAdapter(overlaid=False)
    raise KeyError(
        f"unknown Phase 1 adapter {name!r}; "
        f"known adapters: {', '.join(_PHASE1_ADAPTER_NAMES)}"
    )

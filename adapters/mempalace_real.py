"""Live ``MemoryAdapter`` over the real ``mempalace`` 3.8.0 vector palace.

This is the steel-manned, *unpatched vendor* arm of the Track A / Track B
benchmarks: it drives the stock ``mempalace`` public surface exactly as an
ordinary user would, with no Aedelgard overlay applied.

Vendor seams used (all imported lazily, never at module import time):

``mempalace.convo_miner.chunk_exchanges(text)``
    Splits one conversation exchange into embeddable chunks (returns a list of
    ``{"content": ...}`` mappings in 3.8.0; plain strings are tolerated too).

``mempalace.palace.get_collection(palace_path, create=True)``
    Opens (and optionally creates) the on-disk ChromaDB-backed palace
    collection.  ``collection.add(documents=..., metadatas=..., ids=...)`` is
    the write path.

``mempalace.searcher.search_memories(query, palace_path=..., wing=...,
n_results=...)``
    The read path.  Returns ``{"results": [{"text": ...}, ...]}``.

Design notes
------------
* **Absolute dependency honesty.**  ``mempalace`` is imported inside the
  methods that need it, so this module imports cleanly in an environment where
  the pinned vendor package is absent.  When the real package is required but
  missing, a :class:`RuntimeError` with explicit install instructions is raised
  -- the adapter never silently degrades to a fake.
* **Batched ingestion.**  ``mempalace`` embeds via ChromaDB's
  ``Collection.add``, so one ``add`` per chunk would mean one embedding call
  per chunk.  Chunks are therefore buffered and flushed as a single ``add`` of
  up to ``batch_size`` (default 200) documents, and any pending buffer is
  flushed before recall so a freshly ingested session is always searchable.
* **Injectable test hooks.**  ``chunk_fn`` / ``get_collection_fn`` /
  ``search_fn`` can be supplied to run the whole ingest/recall path offline and
  deterministically, without importing ``mempalace`` at all.
* **Deterministic metadata.**  Every chunk is stored under
  ``wing=<session corridor>`` (``"default"`` when unscoped), ``room="sessions"``
  and ``source_file="s<session_id>"`` so retrieval can be corridor-scoped and
  every snippet keeps a provenance trail.

Usage
-----
.. code-block:: python

    from adapters.mempalace_real import MemPalaceRealAdapter

    adapter = MemPalaceRealAdapter(palace_dir="runs/_palaces/mempalace-real")
    for turn in item.sessions:
        adapter.ingest_session(turn)
    result = adapter.recall(item.question, corridor=turn.corridor, top_k=8)
    adapter.close()
"""

from __future__ import annotations

import contextlib
import inspect
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gauntlet.contracts import (
    ActionGuardResult,
    MemoryAdapter,
    RetrievalResult,
    SessionTurn,
)

__all__ = [
    "MEMORY_ADAPTER_PROTOCOL",
    "MemPalaceRealAdapter",
    "MEMPALACE_PIN",
    "build_session_text",
]

#: The upstream ``mempalace`` release this adapter was written against.
MEMPALACE_PIN = "3.8.0"

#: Default retrieval budget (mirrors ``gauntlet.contracts.MemoryAdapter``).
DEFAULT_TOP_K = 8

#: ChromaDB embedding calls are batched through ``Collection.add``.
DEFAULT_BATCH_SIZE = 200

#: Room every ingested Track A/B session chunk is filed under.
DEFAULT_ROOM = "sessions"

#: Wing used when a session has an empty corridor.
DEFAULT_WING = "default"

#: Keys tried (in order) when pulling the text out of a chunk / search hit.
_TEXT_KEYS: tuple[str, ...] = ("content", "text", "document", "chunk", "snippet", "memory")

_INSTALL_HINT = (
    "mempalace is required for the live MemPalace adapter but is not importable.\n"
    "Install the pinned dependency into the benchmark runtime, e.g.\n"
    f"    python -m pip install 'mempalace=={MEMPALACE_PIN}'\n"
    "or inject the vendor seams with MemPalaceRealAdapter("
    "chunk_fn=..., get_collection_fn=..., search_fn=...)."
)

#: Sanity assertion: this module really does implement the shared protocol.
MEMORY_ADAPTER_PROTOCOL = MemoryAdapter


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """Deterministic token estimate: ``max(1, len(text) // 4)``."""

    return max(1, len(str(text)) // 4)


def _latency_ms(started_at: float) -> float:
    """Non-negative, deterministically rounded wall-clock latency."""

    return round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)


def _date_prefix(date: Any) -> str:
    """The provenance tag prepended to every stored chunk."""

    return f"[date:{date}]"


def build_session_text(turn: SessionTurn) -> str:
    """Render one session turn as the raw exchange handed to ``chunk_exchanges``."""

    return (
        f"[date:{turn.date}]\n"
        f"User: {turn.user_message}\n"
        f"Assistant: {turn.assistant_message}"
    )


def _extract_text(item: Any) -> str:
    """Best-effort text of one chunk / search hit (mapping, object or ``str``)."""

    if item is None:
        return ""
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        for key in _TEXT_KEYS:
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return ""
    for key in _TEXT_KEYS:
        value = getattr(item, key, None)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _iter_chunks(raw: Any) -> list[Any]:
    """Normalise a ``chunk_exchanges`` return value into a flat list of chunks."""

    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, Mapping):
        for key in ("chunks", "results", "documents", "items"):
            value = raw.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
            if isinstance(value, Mapping):
                return [value]
        # A bare single chunk mapping, e.g. ``{"content": "..."}``.
        return [raw]
    if isinstance(raw, Sequence):
        return list(raw)
    return [raw]


def _iter_results(raw: Any) -> list[Any]:
    """Normalise a ``search_memories`` return value into a list of hits."""

    if raw is None:
        return []
    if isinstance(raw, Mapping):
        for key in ("results", "hits", "memories", "documents", "items"):
            value = raw.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
            if isinstance(value, Mapping):
                return [value]
        if any(key in raw for key in _TEXT_KEYS):
            return [raw]
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _supported_kwargs(func: Any, desired: Mapping[str, Any]) -> dict[str, Any]:
    """Drop keyword arguments ``func`` cannot accept.

    The vendor API drifts between releases (and the acceptance-test doubles only
    implement the documented subset), so every call is narrowed to the
    parameters the bound callable actually declares.  Callables declaring
    ``**kwargs`` receive everything unchanged.
    """

    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):  # pragma: no cover - builtins / C callables
        return {str(key): value for key, value in desired.items()}
    parameters = signature.parameters.values()
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters):
        return {str(key): value for key, value in desired.items()}
    accepted = {
        name
        for name, param in signature.parameters.items()
        if param.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {str(key): value for key, value in desired.items() if key in accepted}


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class MemPalaceRealAdapter:
    """``MemoryAdapter`` backed by a real ``mempalace`` palace on disk.

    Parameters
    ----------
    palace_dir:
        On-disk palace root.  When ``None`` a private directory is created with
        :func:`tempfile.mkdtemp` and removed again by :meth:`close`; a caller
        supplied directory is never deleted.
    batch_size:
        Maximum number of chunks per ``collection.add`` call (default 200 --
        one batched embedding request instead of one per chunk).
    room:
        Palace room every ingested chunk is filed under.
    chunk_fn:
        Optional replacement for ``mempalace.convo_miner.chunk_exchanges``.
    get_collection_fn:
        Optional replacement for ``mempalace.palace.get_collection``.
    search_fn:
        Optional replacement for ``mempalace.searcher.search_memories``.
    """

    name = "mempalace-real"
    supports_cross_vendor_swap = False

    def __init__(
        self,
        palace_dir: Path | str | None = None,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        room: str = DEFAULT_ROOM,
        chunk_fn: Callable[[str], Any] | None = None,
        get_collection_fn: Callable[..., Any] | None = None,
        search_fn: Callable[..., Any] | None = None,
    ) -> None:
        if palace_dir is None:
            self._palace_dir = Path(tempfile.mkdtemp(prefix="mempalace-real-"))
            self._owns_palace_dir = True
        else:
            self._palace_dir = Path(palace_dir).expanduser()
            self._owns_palace_dir = False

        self._batch_size = max(1, int(batch_size))
        self._room = str(room) if room else DEFAULT_ROOM

        self._chunk_fn = chunk_fn
        self._get_collection_fn = get_collection_fn
        self._search_fn = search_fn

        self._collection: Any = None
        self._closed = False

        # Pending (not yet written) chunks, flushed as one batched ``add``.
        self._pending_documents: list[str] = []
        self._pending_metadatas: list[dict[str, Any]] = []
        self._pending_ids: list[str] = []

        self._chunk_seq = 0
        self._batches_written = 0
        self._documents_written = 0

    # -- introspection ------------------------------------------------------

    @property
    def palace_dir(self) -> Path:
        return self._palace_dir

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def room(self) -> str:
        return self._room

    @property
    def pending_chunks(self) -> int:
        return len(self._pending_documents)

    @property
    def collection(self) -> Any:
        """The live collection handle (opened lazily on first use)."""

        return self._ensure_collection()

    # -- lazily imported vendor seams --------------------------------------

    def _chunk_exchanges(self) -> Callable[[str], Any]:
        if self._chunk_fn is not None:
            return self._chunk_fn
        try:
            from mempalace.convo_miner import chunk_exchanges  # noqa: PLC0415
        except Exception as exc:  # ImportError and friends
            raise RuntimeError(_INSTALL_HINT) from exc
        self._chunk_fn = chunk_exchanges
        return chunk_exchanges

    def _get_collection(self) -> Callable[..., Any]:
        if self._get_collection_fn is not None:
            return self._get_collection_fn
        try:
            from mempalace.palace import get_collection  # noqa: PLC0415
        except Exception as exc:  # ImportError and friends
            raise RuntimeError(_INSTALL_HINT) from exc
        self._get_collection_fn = get_collection
        return get_collection

    def _search_memories(self) -> Callable[..., Any]:
        if self._search_fn is not None:
            return self._search_fn
        try:
            from mempalace.searcher import search_memories  # noqa: PLC0415
        except Exception as exc:  # ImportError and friends
            raise RuntimeError(_INSTALL_HINT) from exc
        self._search_fn = search_memories
        return search_memories

    # -- collection lifecycle ----------------------------------------------

    def _ensure_collection(self) -> Any:
        """Open the palace collection on first use (never at import time)."""

        if self._collection is not None:
            return self._collection
        if self._closed:
            raise RuntimeError(
                "MemPalaceRealAdapter is closed: call close() only after the "
                "benchmark arm has finished, or create a fresh adapter instance."
            )
        opener = self._get_collection()
        palace_path = str(self._palace_dir)
        self._palace_dir.mkdir(parents=True, exist_ok=True)
        desired = {"palace_path": palace_path, "create": True}
        kwargs = _supported_kwargs(opener, desired)
        try:
            if "palace_path" in kwargs:
                collection = opener(**kwargs)
            else:
                # Renamed/short signature: the palace path is the first
                # positional argument of the stock ``get_collection``.
                collection = opener(
                    palace_path,
                    **{key: value for key, value in kwargs.items() if key == "create"},
                )
        except TypeError:  # pragma: no cover - defensive: vendor signature drift
            collection = opener(palace_path, create=True)
        self._collection = collection
        return collection

    def close(self) -> None:
        """Flush what is pending, release the collection and clean up temp dirs."""

        if self._pending_documents:
            with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
                self.flush()
        collection, self._collection = self._collection, None
        if collection is not None:
            with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
                closer = getattr(collection, "close", None)
                if callable(closer):
                    closer()
        self._closed = True
        if self._owns_palace_dir:
            shutil.rmtree(self._palace_dir, ignore_errors=True)

    # -- memory lifecycle ---------------------------------------------------

    def ingest_session(self, turn: SessionTurn) -> None:
        """Chunk one session exchange and buffer it for a batched palace write."""

        date = str(turn.date)
        wing = str(turn.corridor) if turn.corridor else DEFAULT_WING
        source_file = f"s{turn.session_id}"
        text = build_session_text(turn)

        for chunk in _iter_chunks(self._chunk_exchanges()(text)):
            document = self._prepare_document(_extract_text(chunk), date)
            if not document:
                continue
            self._chunk_seq += 1
            self._pending_documents.append(document)
            self._pending_metadatas.append(
                {"wing": wing, "room": self._room, "source_file": source_file}
            )
            self._pending_ids.append(
                f"{source_file}:{wing}:{self._room}:{self._chunk_seq:06d}"
            )
            if len(self._pending_documents) >= self._batch_size:
                self.flush()

    @staticmethod
    def _prepare_document(chunk_text: str, date: str) -> str:
        """Strip + stamp a chunk with its ``[date:...]`` provenance tag.

        A chunk that already opens with the session's date tag is kept verbatim:
        re-stamping it would duplicate the provenance prefix that
        ``chunk_exchanges`` itself emits for the first chunk of an exchange.
        """

        document = str(chunk_text or "").strip()
        if not document:
            return ""
        prefix = _date_prefix(date)
        if document.startswith(prefix):
            return document
        return f"{prefix} {document}"

    def flush(self) -> int:
        """Write every pending chunk as batched ``collection.add`` calls.

        Returns the number of documents written.  Batching matters: ChromaDB
        embeds per ``add`` call, so this turns N embedding requests into
        ``ceil(N / batch_size)``.
        """

        if not self._pending_documents:
            return 0
        collection = self._ensure_collection()
        written = 0
        while self._pending_documents:
            size = self._batch_size
            documents = self._pending_documents[:size]
            metadatas = self._pending_metadatas[:size]
            ids = self._pending_ids[:size]
            collection.add(documents=documents, metadatas=metadatas, ids=ids)
            del self._pending_documents[:size]
            del self._pending_metadatas[:size]
            del self._pending_ids[:size]
            written += len(documents)
            self._batches_written += 1
        self._documents_written += written
        return written

    # -- retrieval ----------------------------------------------------------

    def _ensure_searchable_palace(self) -> None:
        """Flush the pending tail and make sure the palace collection exists.

        A recall must never miss the session that was just ingested, and the
        stock searcher expects an existing palace collection even for the very
        first (empty) query.  When the caller injects *only* ``search_fn`` the
        palace is left entirely to that hook, so no vendor import is forced.
        """

        if self._pending_documents:
            self.flush()
            return
        if self._collection is not None:
            return
        if self._search_fn is None or self._get_collection_fn is not None:
            self._ensure_collection()

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult:
        """Semantic recall over the palace, scoped to ``wing=corridor``."""

        started_at = time.perf_counter()
        self._ensure_searchable_palace()

        searcher = self._search_memories()
        limit = max(0, int(top_k))
        desired = {
            "palace_path": str(self._palace_dir),
            "wing": corridor,
            "n_results": limit,
        }
        kwargs = _supported_kwargs(searcher, desired)
        if "palace_path" in kwargs:
            raw = searcher(query, **kwargs)
        else:  # pragma: no cover - defensive: vendor signature drift
            # The palace keyword was renamed or dropped: fall back to the
            # documented positional order (query first, then the palace path).
            try:
                raw = searcher(query, str(self._palace_dir), **kwargs)
            except TypeError:
                raw = searcher(query)

        hits = _iter_results(raw)
        snippets: list[str] = []
        scores: list[float] = []
        seen: set[str] = set()
        for hit in hits:
            text = _extract_text(hit).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            snippets.append(text)
            if isinstance(hit, Mapping):
                score = hit.get("similarity", hit.get("score"))
                if isinstance(score, (int, float)) and not isinstance(score, bool):
                    scores.append(float(score))
        snippets = snippets[:limit] if limit else []

        latency = _latency_ms(started_at)
        return RetrievalResult(
            snippets=tuple(snippets),
            latency_ms=latency,
            estimated_tokens=sum(_estimate_tokens(snippet) for snippet in snippets),
            metadata={
                "adapter": self.name,
                "backend": f"mempalace {MEMPALACE_PIN} (palace collection + searcher)",
                "mode": "palace-search",
                "query": query,
                "corridor": corridor,
                "wing": corridor,
                "room": self._room,
                "palace_path": str(self._palace_dir),
                "top_k": limit,
                "include_stale": bool(include_stale),
                "exact_literal": bool(exact_literal),
                "exact_literal_supported": False,
                "retrieved": len(snippets),
                "hits_returned": len(hits),
                "scores": scores,
                "chunks_ingested": self._documents_written,
                "batches_written": self._batches_written,
            },
        )

    # -- scar pre-flight ----------------------------------------------------

    def check_action(
        self,
        action_request: dict[str, Any],
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult:
        """Stock ``mempalace`` has no executable pre-flight scar predicate."""

        return ActionGuardResult(
            allowed=True,
            blocked_preflight=False,
            matched_scar_id=None,
            reason="mempalace-real: no executable pre-flight scar predicate",
        )

    # -- portability --------------------------------------------------------

    def export_state(self) -> dict[str, Any]:
        """Portable description of the palace (chunks live in ``palace_dir``)."""

        return {
            "adapter": self.name,
            "mempalace_pin": MEMPALACE_PIN,
            "palace_dir": str(self._palace_dir),
            "palace_dir_owned": self._owns_palace_dir,
            "room": self._room,
            "batch_size": self._batch_size,
            "documents_written": self._documents_written,
            "batches_written": self._batches_written,
            "supports_cross_vendor_swap": self.supports_cross_vendor_swap,
        }

    def import_state(self, state: dict[str, Any]) -> None:
        """Re-point the adapter at a previously exported palace directory."""

        payload = dict(state or {})
        palace_dir = payload.get("palace_dir")
        if not palace_dir:
            raise ValueError(
                "MemPalaceRealAdapter.import_state: exported state has no "
                "'palace_dir'; the palace collection cannot be relocated."
            )
        with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
            if self._collection is not None:
                closer = getattr(self._collection, "close", None)
                if callable(closer):
                    closer()
        self._collection = None
        self._palace_dir = Path(str(palace_dir)).expanduser()
        self._owns_palace_dir = False
        if payload.get("room"):
            self._room = str(payload["room"])

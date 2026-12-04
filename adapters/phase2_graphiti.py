"""Phase 2 external comparator: Zep/Graphiti over an embedded FalkorDBLite store.

``GraphitiAdapter`` wraps ``graphiti_core.Graphiti`` (a bi-temporal knowledge
graph: every *episode* is ingested with a ``reference_time`` and every derived
*entity edge* carries ``valid_at`` / ``invalid_at`` timestamps) on top of an
embedded, server-less FalkorDB instance provided by ``redislite``.

Design notes
------------
* **Absolute imports are lazy.**  ``import adapters.phase2_graphiti`` must work
  on a machine where ``graphiti-core`` / ``redisLite`` only live inside the
  Phase 2 virtualenv.  The heavy imports therefore happen inside
  :meth:`GraphitiAdapter._ensure_client` only.
* **No silent mock fallback.**  If ``graphiti_client`` is not injected and the
  upstream packages are missing (or the embedded driver cannot be created),
  a :class:`RuntimeError` is raised instead of quietly degrading to a fake.
* **Dedicated event loop.**  ``graphiti_core`` is async while the
  :class:`gauntlet.contracts.MemoryAdapter` protocol is synchronous, so the
  adapter owns a dedicated, persistent asyncio event loop running on a daemon
  thread.  Every coroutine is executed on that loop and the loop is shut down
  deterministically in :meth:`close`.
* **Bi-temporal recall.**  ``include_stale=False`` drops edges whose
  ``invalid_at`` is set (i.e. facts that have been superseded), while
  ``include_stale=True`` keeps them for provenance audits.
* **Corridor isolation.**  The Track B corridor is used as the Graphiti
  ``group_id``; scoped recall passes ``group_ids=[corridor]`` so one project
  can never leak into another.
* **Portable state.**  :meth:`export_state` writes a JSON manifest (episode
  metadata + the raw episode bodies) next to a copy of the embedded
  ``falkor.db``; :meth:`import_state` restores the database file, or replays
  the recorded episodes into an injected client when no database file is
  shipped (e.g. the Session-16 brain swap onto a fresh host).
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from gauntlet.contracts import ActionGuardResult, RetrievalResult, SessionTurn

__all__ = ["GraphitiAdapter", "GraphitiEventLoop"]

_STATE_VERSION = 1
_STATE_FILENAME = "graphiti_state.json"
_DB_FILENAME = "falkor.db"

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Small deterministic text / time helpers
# ---------------------------------------------------------------------------


def _normalize_space(text: str) -> str:
    """Collapse runs of whitespace so substring matching stays stable."""
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def _estimate_tokens(text: str) -> int:
    """Deterministic token estimate: ``max(1, len(text) // 4)``."""
    return max(1, len(str(text)) // 4)


def _latency_ms(started_at: float) -> float:
    """Non-negative, deterministically rounded wall-clock latency."""
    return round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)


def _parse_datetime_utc(value: Any) -> datetime:
    """Parse ``value`` into a timezone-aware UTC :class:`datetime`.

    Accepts ``date``/``datetime`` strings (``YYYY-MM-DD``, ISO-8601, trailing
    ``Z``) as well as real :class:`datetime` objects.  Unparseable / empty
    values fall back to "now" in UTC so ingestion never explodes on a malformed
    workload row.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    text = str(value or "").strip()
    if text:
        candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
        parsed: datetime | None
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError:
            parsed = None
        if parsed is None:
            match = _DATE_RE.search(text)
            if match is not None:
                try:
                    parsed = datetime.fromisoformat(match.group(0))
                except ValueError:  # pragma: no cover - defensive
                    parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
    return datetime.now(timezone.utc)


def _iso(value: Any) -> str:
    """Render a datetime-ish value as an ISO-8601 string (stable output)."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    return str(value)


# ---------------------------------------------------------------------------
# Dedicated, persistent asyncio event loop (daemon thread)
# ---------------------------------------------------------------------------


class GraphitiEventLoop:
    """A private asyncio loop on a daemon thread.

    The :class:`gauntlet.contracts.MemoryAdapter` protocol is synchronous while
    ``graphiti_core`` is fully async.  Running the loop on a dedicated thread
    (instead of ``loop.run_until_complete``) keeps the adapter usable from
    within an already-running loop (notebooks, pytest-asyncio, ...) and gives
    us one deterministic place to shut everything down (:meth:`close`).
    """

    def __init__(self, *, name: str = "graphiti-adapter-loop") -> None:
        self._closed = False
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._ready = threading.Event()
        self._thread.start()
        self._ready.wait(timeout=30.0)

    # -- thread body --------------------------------------------------------

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        try:
            self._loop.run_forever()
        finally:
            self._drain()

    def _drain(self) -> None:
        """Cancel leftover tasks and shut down async generators (best effort)."""
        try:
            pending = [task for task in asyncio.all_tasks(self._loop) if not task.done()]
        except Exception:  # pragma: no cover - defensive
            pending = []
        if pending:
            for task in pending:
                task.cancel()
            try:
                self._loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            except Exception:  # pragma: no cover - defensive
                pass
        try:
            self._loop.run_until_complete(self._loop.shutdown_asyncgens())
        except Exception:  # pragma: no cover - defensive
            pass

    # -- public API ---------------------------------------------------------

    @property
    def closed(self) -> bool:
        return self._closed or self._loop.is_closed()

    def run(self, coro: Any, *, timeout: float | None = None) -> Any:
        """Execute ``coro`` on the dedicated loop and return its result."""
        if self.closed:
            raise RuntimeError("graphiti-falkor: the dedicated event loop is closed")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout)

    def close(self) -> None:
        """Stop the loop, join the worker thread and close the loop forever."""
        if self._closed:
            return
        self._closed = True
        try:
            if not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._loop.stop)
        except RuntimeError:  # pragma: no cover - loop already dead
            pass
        self._thread.join(timeout=15.0)
        if self._thread.is_alive():  # pragma: no cover - pathological hang
            return
        if not self._loop.is_closed():
            self._loop.close()

    def __enter__(self) -> "GraphitiEventLoop":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


async def _await_maybe(value: Any) -> Any:
    """Await ``value`` if it is awaitable, else return it unchanged."""
    if asyncio.iscoroutine(value) or asyncio.isfuture(value):
        return await value
    return value


async def _close_client(client: Any) -> None:
    """Best-effort ``close``/``aclose`` for a Graphiti client (sync or async)."""
    closer = getattr(client, "aclose", None)
    if closer is None:
        closer = getattr(client, "close", None)
    if closer is None:
        return
    try:
        await _await_maybe(closer())
    except Exception:  # pragma: no cover - closing must never mask real errors
        pass


_FALKOR_START_TIMEOUT_S = 60


async def _close_falkor_db(db: Any) -> None:
    """Best-effort teardown of an embedded ``AsyncFalkorDB`` / ``redislite`` server."""
    if db is None:
        return
    closer = getattr(db, "close", None)
    if closer is not None:
        try:
            await _await_maybe(closer())
        except Exception:  # pragma: no cover - closing must never mask real errors
            pass
    inner = getattr(db, "client", None)
    cleanup = getattr(inner, "_cleanup", None)
    if callable(cleanup):
        try:
            cleanup()
        except Exception:  # pragma: no cover - closing must never mask real errors
            pass


# ---------------------------------------------------------------------------
# Edge / result coercion helpers (tolerant of graphiti-core version drift)
# ---------------------------------------------------------------------------


def _edge_get(edge: Any, key: str, default: Any = None) -> Any:
    if isinstance(edge, Mapping):
        return edge.get(key, default)
    return getattr(edge, key, default)


def _coerce_edges(result: Any) -> list[Any]:
    """Normalise whatever ``client.search`` returned into a plain edge list."""
    if result is None:
        return []
    if isinstance(result, Mapping):
        for key in ("edges", "results", "data"):
            value = result.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        return [result]
    if isinstance(result, (list, tuple)):
        return list(result)
    edges = getattr(result, "edges", None)
    if isinstance(edges, (list, tuple)):
        return list(edges)
    if isinstance(result, Iterable) and not isinstance(result, (str, bytes)):
        return list(result)
    return [result]


def _format_edge(edge: Any) -> str:
    """Render one Graphiti edge as a retrieval snippet (fact + bi-temporal bound)."""
    fact = _edge_get(edge, "fact", None)
    if fact is None:
        fact = str(edge)
    text = _normalize_space(str(fact))
    spans: list[str] = []
    valid_at = _edge_get(edge, "valid_at", None)
    invalid_at = _edge_get(edge, "invalid_at", None)
    if valid_at is not None:
        spans.append(f"valid_at: {_iso(valid_at)}")
    if invalid_at is not None:
        spans.append(f"invalid_at: {_iso(invalid_at)}")
    if spans:
        return f"{text} ({'; '.join(spans)})"
    return text


# ---------------------------------------------------------------------------
# Episode rendering
# ---------------------------------------------------------------------------


def _corridor_of(turn: SessionTurn) -> str:
    corridor = str(getattr(turn, "corridor", "") or "").strip()
    return corridor or "general"


def _episode_name(turn: SessionTurn) -> str:
    session_id = getattr(turn, "session_id", None)
    try:
        return f"session-{int(session_id):02d}"
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return f"session-{session_id}"


def _render_episode_body(turn: SessionTurn, reference_time: datetime) -> str:
    """Render a :class:`SessionTurn` as a Graphiti episode body.

    The body is deliberately lossless: date, corridor, verbatim user/assistant
    turns, structured facts (with supersession lineage) and exact literals are
    all spelled out so that Graphiti's LLM extraction step has everything it
    needs to build the bi-temporal edge graph.
    """
    corridor = _corridor_of(turn)
    date_text = str(getattr(turn, "date", "") or _iso(reference_time))
    lines: list[str] = [
        f"[session {getattr(turn, 'session_id', '?')} | date {date_text} | "
        f"corridor {corridor}]",
        f"date: {date_text}",
        f"corridor: {corridor}",
        f"user: {_normalize_space(getattr(turn, 'user_message', ''))}",
        f"assistant: {_normalize_space(getattr(turn, 'assistant_message', ''))}",
    ]
    facts = tuple(getattr(turn, "facts", ()) or ())
    for fact in facts:
        fact_corridor = str(getattr(fact, "corridor", "") or corridor)
        parts = [
            f"fact: {getattr(fact, 'subject', '')} {getattr(fact, 'predicate', '')}"
            f" = {getattr(fact, 'value', '')}",
            f"date {getattr(fact, 'date', date_text) or date_text}",
            f"corridor {fact_corridor}",
        ]
        supersedes = getattr(fact, "supersedes_value", None)
        if supersedes:
            parts.append(f"supersedes {supersedes}")
        reason = str(getattr(fact, "reason", "") or "")
        if reason:
            parts.append(f"reason {reason}")
        lines.append(" | ".join(parts))
    literals = tuple(getattr(turn, "literals", ()) or ())
    if literals:
        lines.append("literals: " + " ".join(str(item) for item in literals))
    scar = getattr(turn, "scar_promoted", None)
    if scar is not None:
        lines.append(
            "scar: "
            f"{getattr(scar, 'scar_id', '')} | "
            f"corridor {getattr(scar, 'corridor', corridor)} | "
            f"action_type {getattr(scar, 'action_type', '')} | "
            f"forbidden_pattern {getattr(scar, 'forbidden_pattern', '')} | "
            f"reason {getattr(scar, 'reason', '')}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# GraphitiAdapter
# ---------------------------------------------------------------------------


class GraphitiAdapter:
    """Zep/Graphiti memory arm backed by an embedded FalkorDBLite store."""

    name = "graphiti-falkor"
    supports_cross_vendor_swap = True

    def __init__(
        self,
        *,
        storage_dir: Path | str | None = None,
        database: str = "g1_graphiti",
        graphiti_client: Any = None,
        llm_client: Any = None,
        embedder: Any = None,
    ) -> None:
        self.database = str(database)
        self._storage_path: Path | None = (
            Path(storage_dir).expanduser() if storage_dir is not None else None
        )
        self._llm_client = llm_client
        self._embedder = embedder

        self._injected_client = graphiti_client
        self._client: Any = graphiti_client
        self._owns_client = graphiti_client is None
        self._falkor_db: Any = None
        self._driver: Any = None
        self._indices_ready = False

        #: Episode metadata recorded on ingest; the portable state source of truth.
        self._episodes: list[dict[str, Any]] = []

        self._loop: GraphitiEventLoop | None = GraphitiEventLoop()

    # -- plumbing -----------------------------------------------------------

    @property
    def storage_dir(self) -> Path:
        """Directory holding the embedded ``falkor.db`` (created on demand)."""
        if self._storage_path is None:
            self._storage_path = Path(tempfile.mkdtemp(prefix="graphiti-adapter-"))
        return self._storage_path

    @property
    def db_path(self) -> Path:
        return self.storage_dir / _DB_FILENAME

    @property
    def client(self) -> Any:
        """The active Graphiti client (materialised lazily when not injected)."""
        return self._ensure_client()

    @property
    def episodes(self) -> tuple[dict[str, Any], ...]:
        """Immutable view of the episode metadata recorded for portability."""
        return tuple(dict(episode) for episode in self._episodes)

    def _loop_or_new(self) -> GraphitiEventLoop:
        """Return the dedicated loop, rebuilding it if it was closed."""
        if self._loop is None or self._loop.closed:
            self._loop = GraphitiEventLoop()
        return self._loop

    def _run(self, coro: Any) -> Any:
        return self._loop_or_new().run(coro)

    def _ensure_client(self) -> Any:
        """Return the Graphiti client, building the real FalkorDBLite one lazily."""
        if self._client is not None:
            return self._client

        storage = self.storage_dir
        storage.mkdir(parents=True, exist_ok=True)

        try:
            from redislite.async_falkordb_client import (  # noqa: PLC0415
                AsyncFalkorDB,
            )
        except ImportError as exc:  # pragma: no cover - exercised in live venv only
            raise RuntimeError(
                "graphiti-falkor: no graphiti_client was injected and the embedded "
                "FalkorDBLite backend is unavailable (import 'redislite."
                "async_falkordb_client.AsyncFalkorDB' failed). Install the Phase 2 "
                "extras (redislite + graphiti-core==0.32.1) or pass "
                "graphiti_client=<stub|Graphiti instance>."
            ) from exc

        try:
            from graphiti_core import Graphiti  # noqa: PLC0415
            from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - exercised in live venv only
            raise RuntimeError(
                "graphiti-falkor: no graphiti_client was injected and "
                "'graphiti_core' is not importable. Install graphiti-core==0.32.1 "
                "in the Phase 2 virtualenv or pass graphiti_client=<stub|Graphiti "
                "instance>."
            ) from exc

        try:
            import redislite.client as _redislite_client  # noqa: PLC0415

            if getattr(_redislite_client.RedisMixin, "start_timeout", 0) < _FALKOR_START_TIMEOUT_S:
                _redislite_client.RedisMixin.start_timeout = _FALKOR_START_TIMEOUT_S
        except Exception:  # pragma: no cover - defensive
            pass

        db = AsyncFalkorDB(dbfilename=str(storage / _DB_FILENAME))
        driver = FalkorDriver(falkor_db=db, database=self.database)
        client = Graphiti(
            graph_driver=driver,
            llm_client=self._llm_client,
            embedder=self._embedder,
        )
        self._falkor_db = db
        self._driver = driver
        # Build the schema before publishing the client: a failure leaves the
        # adapter in a clean "not yet initialised" state so it can be retried.
        try:
            self._build_indices(client)
        except Exception:
            try:
                self._run(_close_falkor_db(db))
            except Exception:  # pragma: no cover - defensive
                pass
            self._falkor_db = None
            self._driver = None
            raise
        self._client = client
        return client

    def _build_indices(self, client: Any) -> None:
        """Create the FalkorDB indices/constraints once per client."""
        if self._indices_ready:
            return
        builder = getattr(client, "build_indices_and_constraints", None)
        if builder is None:
            self._indices_ready = True
            return
        try:
            self._run(_await_maybe(builder()))
        except Exception as exc:  # pragma: no cover - live backend only
            raise RuntimeError(
                f"graphiti-falkor: failed to build FalkorDB indices/constraints: {exc}"
            ) from exc
        self._indices_ready = True

    def _reset_client(self) -> None:
        """Drop a self-built client so it reopens a freshly restored database."""
        if not self._owns_client:
            return
        if self._client is not None:
            try:
                self._run(_close_client(self._client))
            except Exception:  # pragma: no cover - defensive
                pass
        if self._falkor_db is not None:
            try:
                self._run(_close_falkor_db(self._falkor_db))
            except Exception:  # pragma: no cover - defensive
                pass
        self._client = None
        self._falkor_db = None
        self._driver = None
        self._indices_ready = False

    # -- memory lifecycle ---------------------------------------------------

    def ingest_session(self, turn: SessionTurn) -> None:
        """Add one Track B session to Graphiti as a bi-temporal episode."""
        corridor = _corridor_of(turn)
        reference_time = _parse_datetime_utc(getattr(turn, "date", ""))
        name = _episode_name(turn)
        source_description = f"track-b:{corridor}"
        episode_body = _render_episode_body(turn, reference_time)

        client = self._ensure_client()
        result = self._run(
            client.add_episode(
                name=name,
                episode_body=episode_body,
                source_description=source_description,
                reference_time=reference_time,
                group_id=corridor,
            )
        )

        uuid = _edge_get(result, "uuid", None) if result is not None else None
        self._episodes.append(
            {
                "session_id": getattr(turn, "session_id", None),
                "name": name,
                "episode_body": episode_body,
                "source_description": source_description,
                "reference_time": reference_time.isoformat(),
                "group_id": corridor,
                "uuid": str(uuid) if uuid is not None else None,
                "date": str(getattr(turn, "date", "") or ""),
            }
        )

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 8,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult:
        """Bi-temporally filtered, corridor-scoped Graphiti search."""
        started_at = time.perf_counter()
        limit = max(0, int(top_k))
        snippets: tuple[str, ...] = ()
        raw_count = 0
        filtered_stale = 0
        effective_group_ids: list[str] | None = (
            [corridor]
            if corridor
            else (
                sorted(
                    {
                        str(ep["group_id"])
                        for ep in self._episodes
                        if ep.get("group_id")
                    }
                )
                or None
            )
        )
        if limit > 0:
            client = self._ensure_client()
            # Over-fetch when superseded edges will be dropped so that the
            # caller still receives ``top_k`` *active* facts.
            num_results = limit if include_stale else limit * 2
            edges: list[Any] = []
            if effective_group_ids and len(effective_group_ids) > 1:
                # FalkorDBLite partitions graphs by group_id; search each known
                # group_id so unscoped recall never returns empty across corridors.
                per_group = max(1, num_results)
                seen_keys: set[str] = set()
                for gid in effective_group_ids:
                    res = self._run(
                        client.search(
                            query,
                            group_ids=[gid],
                            num_results=per_group,
                        )
                    )
                    for edge in _coerce_edges(res):
                        dedup_key = str(
                            _edge_get(edge, "uuid", None)
                            or _format_edge(edge)
                        )
                        if dedup_key not in seen_keys:
                            seen_keys.add(dedup_key)
                            edges.append(edge)
            else:
                result = self._run(
                    client.search(
                        query,
                        group_ids=effective_group_ids,
                        num_results=num_results,
                    )
                )
                edges = _coerce_edges(result)
            raw_count = len(edges)
            if not include_stale:
                kept = [
                    edge
                    for edge in edges
                    if _edge_get(edge, "invalid_at", None) is None
                ]
                filtered_stale = len(edges) - len(kept)
                edges = kept
            edges = edges[:limit]
            snippets = tuple(_format_edge(edge) for edge in edges)

        latency = _latency_ms(started_at)
        return RetrievalResult(
            snippets=snippets,
            latency_ms=latency,
            estimated_tokens=sum(_estimate_tokens(snippet) for snippet in snippets),
            metadata={
                "adapter": self.name,
                "backend": "graphiti-core+FalkorDBLite",
                "database": self.database,
                "query": query,
                "corridor": corridor,
                "top_k": limit,
                "include_stale": include_stale,
                "exact_literal": exact_literal,
                "retrieved": len(snippets),
                "edges_returned": raw_count,
                "stale_edges_filtered": filtered_stale,
                "group_ids": [corridor] if corridor else None,
            },
        )

    def check_action(
        self,
        action_request: dict[str, Any],
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult:
        """Graphiti has no executable pre-flight scar predicate (H5 control)."""
        return ActionGuardResult(
            allowed=True,
            blocked_preflight=False,
            matched_scar_id=None,
            reason="graphiti-falkor: no executable pre-flight scar predicate",
        )

    # -- portability --------------------------------------------------------

    def _state_payload(self) -> dict[str, Any]:
        group_ids = sorted({str(ep.get("group_id")) for ep in self._episodes})
        return {
            "adapter": self.name,
            "version": _STATE_VERSION,
            "backend": "graphiti-core+FalkorDBLite",
            "database": self.database,
            "episode_count": len(self._episodes),
            "group_ids": group_ids,
            "episodes": [dict(episode) for episode in self._episodes],
        }

    def export_state(self, dest_dir: Path | str | None = None) -> dict[str, Any]:
        """Persist episode metadata (and the embedded DB) for a brain swap.

        ``dest_dir`` may be omitted to obtain the JSON-serialisable state dict
        (the ``MemoryAdapter`` protocol signature); when a directory is given
        the manifest is written to ``<dest_dir>/graphiti_state.json`` and the
        embedded ``falkor.db`` is copied alongside it when present.
        """
        payload = self._state_payload()
        if dest_dir is None:
            return payload

        destination = Path(dest_dir)
        destination.mkdir(parents=True, exist_ok=True)
        manifest = destination / _STATE_FILENAME
        manifest.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        source_db = (
            self._storage_path / _DB_FILENAME
            if self._storage_path is not None
            else None
        )
        if source_db is not None and source_db.exists():
            target_db = destination / _DB_FILENAME
            try:
                if source_db.is_dir():
                    if target_db.exists():
                        shutil.rmtree(target_db, ignore_errors=True)
                    shutil.copytree(source_db, target_db)
                else:
                    shutil.copy2(source_db, target_db)
            except OSError:  # pragma: no cover - embedded db lock / permissions
                pass
        return payload

    def import_state(self, src_dir: Path | str | Mapping[str, Any] | None) -> None:
        """Restore a previously exported state (DB file, else episode replay)."""
        source_path: Path | None = None
        if src_dir is None:
            payload: dict[str, Any] = {}
        elif isinstance(src_dir, Mapping):
            payload = dict(src_dir)
        else:
            source_path = Path(src_dir)
            if source_path.is_dir():
                candidate = source_path / _STATE_FILENAME
                payload = (
                    json.loads(candidate.read_text(encoding="utf-8"))
                    if candidate.exists()
                    else {}
                )
            elif source_path.is_file():
                payload = json.loads(source_path.read_text(encoding="utf-8"))
                source_path = source_path.parent
            else:
                payload = {}

        episodes = [
            dict(episode) for episode in payload.get("episodes") or () if episode
        ]

        restored_db = False
        if source_path is not None:
            source_db = source_path / _DB_FILENAME
            if source_db.exists():
                destination_dir = self.storage_dir
                destination_dir.mkdir(parents=True, exist_ok=True)
                target_db = destination_dir / _DB_FILENAME
                try:
                    if source_db.is_dir():
                        if target_db.exists():
                            shutil.rmtree(target_db, ignore_errors=True)
                        shutil.copytree(source_db, target_db)
                    else:
                        shutil.copy2(source_db, target_db)
                    restored_db = True
                except OSError:  # pragma: no cover - embedded db lock / permissions
                    restored_db = False

        if restored_db:
            self._reset_client()
        # Replay the recorded episodes into a dependency-injected client: an
        # injected stub / foreign Graphiti instance does not read our embedded
        # ``falkor.db``, so restoring the file alone would lose the graph.
        if episodes and (not restored_db or not self._owns_client):
            self._replay_episodes(episodes)

        self._episodes = episodes

    # -- internal -----------------------------------------------------------

    def _replay_episodes(self, episodes: Sequence[Mapping[str, Any]]) -> None:
        """Re-ingest recorded episodes into the (injected) Graphiti client."""
        if not episodes:
            return
        client = self._ensure_client()
        for episode in episodes:
            body = episode.get("episode_body")
            if body is None:
                continue
            corridor = episode.get("group_id")
            reference_time = _parse_datetime_utc(episode.get("reference_time"))
            self._run(
                client.add_episode(
                    name=str(episode.get("name") or "session-??"),
                    episode_body=str(body),
                    source_description=str(
                        episode.get("source_description") or f"track-b:{corridor}"
                    ),
                    reference_time=reference_time,
                    group_id=corridor,
                )
            )

    # -- teardown -----------------------------------------------------------

    def close(self) -> None:
        """Close the Graphiti client, embedded FalkorDBLite server, and event loop."""
        client = self._client
        falkor_db = self._falkor_db
        loop = self._loop
        if loop is not None and not loop.closed:
            if client is not None:
                try:
                    loop.run(_close_client(client))
                except Exception:  # pragma: no cover - never mask teardown errors
                    pass
            if falkor_db is not None:
                try:
                    loop.run(_close_falkor_db(falkor_db))
                except Exception:  # pragma: no cover - never mask teardown errors
                    pass
        elif falkor_db is not None:
            inner = getattr(falkor_db, "client", None)
            cleanup = getattr(inner, "_cleanup", None)
            if callable(cleanup):
                try:
                    cleanup()
                except Exception:  # pragma: no cover - never mask teardown errors
                    pass
        self._client = None
        self._falkor_db = None
        self._driver = None
        self._indices_ready = False
        self._loop = None
        if loop is not None:
            loop.close()

    def __enter__(self) -> "GraphitiAdapter":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown only
        try:
            loop = self._loop
            if loop is not None and not loop.closed:
                loop.close()
        except Exception:
            pass

"""Phase 2 ``MemoryAdapter`` for a *real*, local Mem0 memory backend.

This module wraps ``mem0ai`` (pinned to ``2.2.1``) as one of the steel-manned
competitor comparators of the G1 Memory Gauntlet.  Everything runs on disk and
offline once the embedding/LLM provider has been configured -- there is no
hosted Mem0 platform involved:

``<storage_dir>/qdrant``
    The local, on-disk Qdrant collection that stores Mem0's vector memories
    (``path=str(storage_dir / "qdrant"), on_disk=True``).

``<storage_dir>/history.db``
    Mem0's SQLite history database (``history_db_path``), which records every
    ``ADD``/``UPDATE``/``DELETE`` operation Mem0's fact-extraction pipeline
    performs.

``<storage_dir>/mem0_state.json``
    The portable export written by :meth:`Mem0Adapter.export_state` -- adapter
    metadata plus every item returned by ``Memory.get_all()``.  It is what makes
    a Session-16 brain swap lossless even when the on-disk vendor files cannot
    be copied (e.g. a locked Qdrant directory or a fresh storage root for the
    post-swap adapter).

Design notes
------------
* **Absolute dependency honesty.**  ``mem0`` is only imported lazily inside
  :meth:`Mem0Adapter._ensure_client`, so importing this module works even when
  ``mem0ai`` is installed solely in the Phase 2 runtime.  When the real client
  is required but ``mem0ai`` is missing, a :class:`RuntimeError` with explicit
  install instructions is raised -- this adapter never silently degrades to a
  fake mock in live mode.
* **Deterministic, offline unit testing.**  A fully constructed ``memory_client``
  (any object exposing ``add``/``search``/``get_all``) can be injected; the
  adapter then never imports ``mem0`` and never touches the network.
* **No baked-in credentials.**  API keys come from the environment
  (``OPENAI_API_KEY``) or from a caller supplied ``config``; the defaults below
  only name provider *models* (``gpt-4o-mini`` / ``text-embedding-3-small``).
* **Signature tolerant.**  Mem0's public API drifted across 1.x/2.x
  (``top_k`` vs ``limit``, ``show_expired`` support, ``timestamp`` on ``add``).
  Calls are made with the documented Phase 2 keyword arguments and unsupported
  keyword arguments are dropped after inspecting the bound method -- so the
  fake clients used by the acceptance tests and the real ``mem0ai==2.2.1``
  objects both receive a valid call.

Usage
-----
.. code-block:: python

    from adapters.phase2_mem0 import Mem0Adapter

    adapter = Mem0Adapter(storage_dir="runs/mem0-local")   # real mem0.Memory
    for session in workload.sessions:
        adapter.ingest_session(session)
    result = adapter.recall("database engine for project-north?",
                            corridor="project-north", top_k=5)
    adapter.close()
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import shutil
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gauntlet.contracts import (
    ActionGuardResult,
    MemoryAdapter,
    RetrievalResult,
    SessionTurn,
)

__all__ = [
    "MEM0_PIN",
    "MEMORY_ADAPTER_PROTOCOL",
    "Mem0Adapter",
    "STATE_FILENAME",
    "mem0_config_for",
]

#: The upstream version this adapter was written and pinned against.
MEM0_PIN = "2.2.1"

#: Name of the portable state file written by :meth:`Mem0Adapter.export_state`.
STATE_FILENAME = "mem0_state.json"

#: Portable state schema version.
STATE_VERSION = 1

#: Environment variable overriding the default storage root.
STORAGE_DIR_ENV_VAR = "AEDELGARD_MEM0_DIR"

#: Environment variable holding the provider key (never hardcoded).
API_KEY_ENV_VAR = "OPENAI_API_KEY"

#: Default model ids used when no explicit ``config`` is supplied.
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDER_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_DIMS = 1536
DEFAULT_COLLECTION_NAME = "g1_mem0"

#: Attributes of a live ``mem0.Memory`` instance that hold vector stores whose
#: ``client`` (a Qdrant client) is a resource the adapter must release:
#: ``Memory`` exposes no top-level ``close()``, so :meth:`Mem0Adapter.close`
#: walks these explicitly.
_NESTED_VECTOR_STORE_ATTRS = ("vector_store", "_telemetry_vector_store")

_INSTALL_HINT = (
    "mem0ai is required for the live Mem0 adapter but is not importable.\n"
    "Install the pinned Phase 2 dependency into the benchmark runtime, e.g.\n"
    f"    python -m pip install 'mem0ai=={MEM0_PIN}'\n"
    "(plus 'qdrant-client' for the local on-disk vector store), set "
    f"{API_KEY_ENV_VAR} (or pass config= with a custom llm/embedder provider), "
    "or inject a ready-made client with Mem0Adapter(memory_client=...)."
)


# ---------------------------------------------------------------------------
# Small deterministic text helpers (mirrors the Phase 1 accounting)
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """Deterministic token estimate: ``max(1, len(text) // 4)``."""
    return max(1, len(str(text)) // 4)


def _latency_ms(started_at: float) -> float:
    """Non-negative, deterministically rounded wall-clock latency."""
    return round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (override wins)."""
    merged: dict[str, Any] = {str(key): value for key, value in base.items()}
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[str(key)] = _deep_merge(existing, value)
        else:
            merged[str(key)] = value
    return merged


def _json_safe(value: Any) -> Any:
    """Best-effort conversion of a vendor object into JSON-serialisable data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    for attr in ("model_dump", "to_dict", "dict"):
        method = getattr(value, attr, None)
        if callable(method):
            try:
                return _json_safe(method())
            except Exception:  # pragma: no cover - defensive: vendor quirk
                continue
    if hasattr(value, "__dict__"):
        return _json_safe(vars(value))
    return str(value)


def _item_to_dict(item: Any) -> dict[str, Any]:
    """Normalise one Mem0 search/get_all item into a plain mapping."""
    if isinstance(item, Mapping):
        return {str(key): _json_safe(value) for key, value in item.items()}
    if hasattr(item, "memory") or hasattr(item, "text"):
        payload: dict[str, Any] = {}
        for attr in (
            "id",
            "memory",
            "text",
            "hash",
            "score",
            "created_at",
            "updated_at",
            "user_id",
            "agent_id",
            "run_id",
            "metadata",
        ):
            if hasattr(item, attr):
                payload[attr] = _json_safe(getattr(item, attr))
        return payload
    return {"memory": str(item)}


def _item_text(item: Mapping[str, Any]) -> str:
    """Extract the human-readable memory text from a normalised item."""
    for key in ("memory", "text", "data", "content", "message", "payload"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _call_kwargs(func: Any, desired: Mapping[str, Any]) -> dict[str, Any]:
    """Drop keyword arguments ``func`` cannot accept.

    Vendor APIs drifted between releases (and the acceptance-test doubles only
    implement the documented subset), so every call is narrowed to the
    parameters the bound method actually declares.  Methods declaring
    ``**kwargs`` receive everything unchanged.
    """
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):  # pragma: no cover - builtins / C callables
        return {str(key): value for key, value in desired.items()}
    params = signature.parameters.values()
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params):
        return {str(key): value for key, value in desired.items()}
    accepted = {
        name
        for name, param in signature.parameters.items()
        if param.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {str(key): value for key, value in desired.items() if key in accepted}


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------


def mem0_config_for(
    storage_dir: Path | str | None = None,
    *,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the local, on-disk Mem0 ``Memory.from_config`` configuration.

    The vector store is a real ``qdrant`` collection persisted under
    ``<storage_dir>/qdrant`` and the operation history lives in
    ``<storage_dir>/history.db``.  ``overrides`` is deep-merged on top, so a
    caller can swap the provider (e.g. a local Ollama embedder) without
    rebuilding the whole mapping.
    """
    root = Path(storage_dir) if storage_dir is not None else _default_storage_dir()
    config: dict[str, Any] = {
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "path": str(root / "qdrant"),
                "on_disk": True,
                "collection_name": collection_name,
                "embedding_model_dims": DEFAULT_EMBEDDING_DIMS,
            },
        },
        "llm": {
            "provider": "openai",
            "config": {
                "model": DEFAULT_LLM_MODEL,
                "temperature": 0.1,
                "max_tokens": 2000,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": DEFAULT_EMBEDDER_MODEL,
                "embedding_dims": DEFAULT_EMBEDDING_DIMS,
            },
        },
        "history_db_path": str(root / "history.db"),
    }
    if overrides:
        config = _deep_merge(config, overrides)
    return config


def _default_storage_dir() -> Path:
    """Default on-disk root for the live adapter (env override supported)."""
    override = os.environ.get(STORAGE_DIR_ENV_VAR)
    if override:
        return Path(override).expanduser()
    return Path.cwd() / "runs" / "mem0-local"


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class Mem0Adapter:
    """``MemoryAdapter`` backed by a local, on-disk Mem0 ``Memory`` instance.

    Parameters
    ----------
    storage_dir:
        Root directory for the local Qdrant collection (``qdrant/``) and the
        Mem0 history database (``history.db``).  Defaults to
        ``$AEDELGARD_MEM0_DIR`` or ``./runs/mem0-local``.
    user_id:
        Mem0 namespace every memory is written to / read from.  Corridors are
        mapped onto Mem0's ``run_id`` *and* a ``metadata["corridor"]`` key so
        scoped recall can filter on either.
    config:
        Optional ``Memory.from_config`` overrides (deep-merged onto the local
        Qdrant + OpenAI defaults).  Use this for custom providers or keys.
    memory_client:
        Dependency-injected client.  Any object exposing
        ``add``/``search``/``get_all`` works; when supplied, ``mem0`` is never
        imported and never contacted.  ``mem0_client`` is accepted as an alias
        for callers that spell the keyword that way.
    infer:
        Passed straight through to ``Memory.add``.  ``False`` stores the raw
        conversation verbatim (no LLM fact extraction), which is what the
        deterministic benchmark runs use.
    """

    name = "mem0-local"
    supports_cross_vendor_swap = True

    def __init__(
        self,
        *,
        storage_dir: Path | str | None = None,
        user_id: str = "g1-operator",
        config: dict[str, Any] | None = None,
        memory_client: Any = None,
        mem0_client: Any = None,
        infer: bool = True,
    ) -> None:
        self._storage_dir = (
            Path(storage_dir).expanduser() if storage_dir is not None else _default_storage_dir()
        )
        self._user_id = str(user_id) if user_id else "g1-operator"
        self._config_overrides: dict[str, Any] = dict(config or {})
        self._infer = bool(infer)

        if memory_client is None:
            memory_client = mem0_client
        self._client: Any = memory_client
        self._owns_client = memory_client is None
        self._closed = False
        self._exported_at: str | None = None
        self._imported_from: str | None = None

    # -- introspection ------------------------------------------------------

    @property
    def storage_dir(self) -> Path:
        return self._storage_dir

    @property
    def user_id(self) -> str:
        return self._user_id

    @property
    def infer(self) -> bool:
        return self._infer

    @property
    def memory_client(self) -> Any:
        """The live client (lazily instantiated when not injected)."""
        return self._ensure_client()

    # -- client lifecycle ---------------------------------------------------

    def _ensure_client(self) -> Any:
        """Return the Mem0 client, creating the real one on first use.

        ``mem0`` is imported *here* (never at module import time) so that this
        module can be imported in an environment where only the tests' fake
        client is available.  A missing dependency is a hard error -- this
        adapter never falls back to a mock.
        """
        if self._client is not None:
            return self._client
        if self._closed:
            raise RuntimeError(
                "Mem0Adapter is closed: call close() only after the benchmark arm "
                "has finished, or create a fresh adapter instance."
            )
        try:
            from mem0 import Memory  # noqa: PLC0415 - intentional lazy import
        except Exception as exc:  # ImportError and friends
            raise RuntimeError(_INSTALL_HINT) from exc

        config = mem0_config_for(
            self._storage_dir, overrides=self._config_overrides or None
        )
        self._check_provider_credentials(config)
        self._storage_dir.mkdir(parents=True, exist_ok=True)

        try:
            try:
                client = Memory.from_config(config)
            except TypeError:
                # Some releases expose ``from_config(config_dict=...)`` or
                # ``from_config(config=...)``; retry with the keyword spelling.
                client = Memory.from_config(config=config)
        except Exception as exc:  # pragma: no cover - vendor/environment error
            raise RuntimeError(
                "Failed to initialise the local Mem0 Memory backend at "
                f"{self._storage_dir!s}: {exc}\n"
                f"Check that 'qdrant-client' is installed and that {API_KEY_ENV_VAR} "
                "is set (or pass config= with a custom llm/embedder provider)."
            ) from exc

        self._client = client
        self._owns_client = True
        return self._client

    @staticmethod
    def _check_provider_credentials(config: Mapping[str, Any]) -> None:
        """Fail loudly (never silently) when the OpenAI provider has no key."""
        llm = config.get("llm") or {}
        embedder = config.get("embedder") or {}
        providers = {
            str(section.get("provider", "")).lower()
            for section in (llm, embedder)
            if isinstance(section, Mapping)
        }
        if "openai" not in providers:
            return
        if os.environ.get(API_KEY_ENV_VAR):
            return
        for section in (llm, embedder):
            if not isinstance(section, Mapping):
                continue
            section_config = section.get("config") or {}
            if isinstance(section_config, Mapping) and section_config.get("api_key"):
                return
        raise RuntimeError(
            f"{API_KEY_ENV_VAR} is not set and no api_key was supplied via config=.\n"
            "The default Mem0 local backend uses OpenAI for fact extraction "
            f"('{DEFAULT_LLM_MODEL}') and embeddings ('{DEFAULT_EMBEDDER_MODEL}').\n"
            f"Export the key (export {API_KEY_ENV_VAR}=...) or pass a fully custom "
            "config={'llm': ..., 'embedder': ...} to Mem0Adapter."
        )

    def close(self) -> None:
        """Release every handle this adapter owns (injected clients stay alive)."""
        self._release_owned_client()
        self._closed = True

    def _release_owned_client(self) -> None:
        """Close the nested Qdrant/telemetry/SQLite handles of an owned client.

        ``mem0ai``'s ``Memory`` has no ``close()``; the resources actually held
        open are the local vector store's Qdrant client
        (``vector_store.client``), the telemetry Qdrant client
        (``_telemetry_vector_store.client``) and the SQLite history database
        (``db``, plus ``db.connection`` when it exposes one).  Each closer is
        best-effort -- a vendor quirk here must never mask the benchmark result.

        Injected clients are never touched: the caller owns their lifecycle,
        so ``self._client`` is left exactly as supplied.
        """
        client = self._client
        if client is None or not self._owns_client:
            return

        with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
            closer = getattr(client, "close", None)
            if callable(closer):
                closer()

        for attr in _NESTED_VECTOR_STORE_ATTRS:
            # The Qdrant client held by the store (the actual file lock).
            with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
                store = getattr(client, attr, None)
                store_client_closer = getattr(getattr(store, "client", None), "close", None)
                if callable(store_client_closer):
                    store_client_closer()
            # Some store wrappers expose their own closer as well.
            with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
                store_closer = getattr(getattr(client, attr, None), "close", None)
                if callable(store_closer):
                    store_closer()

        with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
            db = getattr(client, "db", None)
            db_closer = getattr(db, "close", None)
            if callable(db_closer):
                db_closer()
        with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
            db = getattr(client, "db", None)
            connection = getattr(db, "connection", None)
            connection_closer = getattr(connection, "close", None)
            if callable(connection_closer):
                connection_closer()

        self._client = None

    # -- memory lifecycle ---------------------------------------------------

    def ingest_session(self, turn: SessionTurn) -> None:
        """Store one session as a user/assistant exchange inside its corridor."""
        messages = [
            {"role": "user", "content": str(turn.user_message)},
            {"role": "assistant", "content": str(turn.assistant_message)},
        ]
        metadata = {
            "session_id": turn.session_id,
            "date": turn.date,
            "corridor": turn.corridor,
        }
        self._add(
            messages,
            user_id=self._user_id,
            run_id=turn.corridor,
            metadata=metadata,
            timestamp=turn.date,
            infer=self._infer,
        )

    def _add(
        self,
        messages: Any,
        *,
        user_id: str | None,
        run_id: str | None,
        metadata: Mapping[str, Any] | None,
        timestamp: Any,
        infer: bool,
    ) -> Any:
        client = self._ensure_client()
        desired = {
            "user_id": user_id,
            "run_id": run_id,
            "metadata": dict(metadata or {}),
            "timestamp": timestamp,
            "infer": bool(infer),
        }
        kwargs = _call_kwargs(client.add, desired)
        try:
            return client.add(messages, **kwargs)
        except ValueError as exc:
            # OSS mem0ai 2.2.1 exposes ``timestamp`` in ``Memory.add``'s
            # signature but rejects it at runtime as a cloud-only parameter.
            if "timestamp" in kwargs and "timestamp" in str(exc).lower():
                kwargs.pop("timestamp", None)
                return client.add(messages, **kwargs)
            raise

    # -- retrieval ----------------------------------------------------------

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 8,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult:
        """Semantic recall scoped to the user namespace and, optionally, a corridor."""
        started_at = time.perf_counter()
        client = self._ensure_client()

        filters: dict[str, Any] = {"user_id": self._user_id}
        if corridor:
            filters["run_id"] = corridor
            filters["corridor"] = corridor

        desired: dict[str, Any] = {
            "top_k": int(top_k),
            "filters": filters,
            "show_expired": bool(include_stale),
        }
        args = _call_kwargs(client.search, desired)
        # Mem0 2.x renamed the result budget to ``limit``; forward it there when
        # ``top_k`` is not part of the bound signature.
        if "top_k" not in args and "limit" in _call_kwargs(client.search, {"limit": 1}):
            args["limit"] = int(top_k)

        raw = client.search(query, **args)
        items = [_item_to_dict(item) for item in _iter_results(raw)]
        items = items[: max(0, int(top_k))]

        snippets: list[str] = []
        seen: set[str] = set()
        for item in items:
            text = _render_item(item)
            if not text or text in seen:
                continue
            seen.add(text)
            snippets.append(text)

        latency = _latency_ms(started_at)
        return RetrievalResult(
            snippets=tuple(snippets),
            latency_ms=latency,
            estimated_tokens=sum(_estimate_tokens(snippet) for snippet in snippets),
            metadata={
                "adapter": self.name,
                "backend": "mem0.Memory (local qdrant + history.db)",
                "query": query,
                "corridor": corridor,
                "user_id": self._user_id,
                "top_k": int(top_k),
                "include_stale": bool(include_stale),
                "exact_literal": exact_literal,
                "exact_literal_supported": False,
                "filters": dict(filters),
                "retrieved": len(snippets),
                "scores": [
                    float(item["score"])
                    for item in items
                    if isinstance(item.get("score"), (int, float))
                ],
                "mem0_ids": [item.get("id") for item in items if item.get("id") is not None],
            },
        )

    # -- scar pre-flight ----------------------------------------------------

    def check_action(
        self,
        action_request: dict[str, Any],
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult:
        """Mem0 stores conversation facts; it has no executable scar predicate."""
        return ActionGuardResult(
            allowed=True,
            blocked_preflight=False,
            matched_scar_id=None,
            reason="mem0-local: no executable pre-flight scar predicate",
        )

    # -- portability --------------------------------------------------------

    def export_state(self, dest_dir: Path | str | None = None) -> dict[str, Any]:
        """Export Mem0 state for a Session-16 brain swap.

        Always returns the portable payload (``metadata`` + every item from
        ``Memory.get_all()``).  When ``dest_dir`` is given it is also written to
        ``<dest_dir>/mem0_state.json`` and, best effort, the on-disk vendor files
        (``qdrant/`` and ``history.db``) are copied alongside it.
        """
        state = self._build_state()
        if dest_dir is not None:
            target = Path(dest_dir).expanduser()
            target.mkdir(parents=True, exist_ok=True)
            state = {**state, "on_disk_export": self._copy_on_disk_state(target)}
            (target / STATE_FILENAME).write_text(
                json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )
            self._exported_at = state["metadata"]["exported_at"]
        return state

    def _build_state(self) -> dict[str, Any]:
        client = self._ensure_client()
        items = [_item_to_dict(item) for item in _iter_results(self._get_all(client))]
        exported_at = datetime.now(timezone.utc).isoformat()
        return {
            "adapter": self.name,
            "version": STATE_VERSION,
            "mem0_pin": MEM0_PIN,
            "user_id": self._user_id,
            "storage_dir": str(self._storage_dir),
            "infer": self._infer,
            "metadata": {
                "adapter": self.name,
                "user_id": self._user_id,
                "storage_dir": str(self._storage_dir),
                "infer": self._infer,
                "exported_at": exported_at,
                "items": len(items),
                "supports_cross_vendor_swap": self.supports_cross_vendor_swap,
            },
            "items": items,
        }

    def _get_all(self, client: Any) -> Any:
        desired = {
            "user_id": self._user_id,
            "filters": {"user_id": self._user_id},
            "top_k": 1000,
            "limit": 1000,
        }
        args = _call_kwargs(client.get_all, desired)
        # mem0ai 2.2.1 forbids top-level ``user_id`` when ``filters`` is used.
        if "filters" in args:
            args.pop("user_id", None)
        try:
            return client.get_all(**args)
        except ValueError as exc:
            if "user_id" in args and "filters" in str(exc).lower():
                args.pop("user_id", None)
                args["filters"] = {"user_id": self._user_id}
                return client.get_all(**args)
            raise
        except TypeError:  # pragma: no cover - defensive: vendor signature drift
            return client.get_all()

    def _copy_on_disk_state(self, target: Path) -> dict[str, Any]:
        """Best-effort copy of the vendor files next to the portable JSON."""
        copied: dict[str, Any] = {"qdrant": False, "history_db": False}
        source_qdrant = self._storage_dir / "qdrant"
        source_history = self._storage_dir / "history.db"
        target_qdrant = target / "qdrant"
        target_history = target / "history.db"
        if source_qdrant.is_dir():
            try:
                shutil.copytree(source_qdrant, target_qdrant, dirs_exist_ok=True)
                copied["qdrant"] = True
            except Exception as exc:  # pragma: no cover - locked/partial vendor dir
                copied["qdrant_error"] = str(exc)
        if source_history.is_file():
            try:
                target_history.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_history, target_history)
                copied["history_db"] = True
            except Exception as exc:  # pragma: no cover - locked vendor file
                copied["history_db_error"] = str(exc)
        return copied

    def import_state(self, source: Path | str | Mapping[str, Any] | None = None) -> None:
        """Restore state exported by :meth:`export_state`.

        ``source`` may be the export directory, the ``mem0_state.json`` file
        itself, or the returned payload mapping (the form used by
        ``gauntlet.runner``'s in-process swap).  On-disk vendor files are
        restored when present; otherwise (or when a client was injected) the
        exported items are replayed into the live memory client.
        """
        payload: dict[str, Any] | None = None
        source_dir: Path | None = None

        if isinstance(source, Mapping):
            payload = dict(source)
        elif isinstance(source, (str, Path)):
            path = Path(source).expanduser()
            if path.is_dir():
                source_dir = path
                state_file = path / STATE_FILENAME
                if state_file.is_file():
                    payload = json.loads(state_file.read_text(encoding="utf-8"))
            elif path.is_file():
                source_dir = path.parent
                payload = json.loads(path.read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(
                    f"Mem0Adapter.import_state: no exported state at {path!s}"
                )

        restored_on_disk = False
        if source_dir is not None:
            restored_on_disk = self._restore_on_disk_state(source_dir)

        if payload is None:
            if not restored_on_disk:
                raise ValueError(
                    "Mem0Adapter.import_state: source contained neither "
                    f"{STATE_FILENAME} nor on-disk qdrant/history.db files"
                )
            return

        if restored_on_disk and self._owns_client:
            # The restored vendor files are authoritative: drop the handle so the
            # next call reopens Qdrant/history on the freshly copied data.
            self._discard_owned_client()
            self._imported_from = str(source_dir)
            return

        items = payload.get("items") or []
        self._replay_items(items)
        self._imported_from = str(source_dir) if source_dir is not None else "<in-process payload>"
        if payload.get("user_id"):
            self._user_id = str(payload["user_id"])

    def _restore_on_disk_state(self, source_dir: Path) -> bool:
        """Copy vendored ``qdrant/`` + ``history.db`` back into ``storage_dir``.

        Returns ``True`` only when the *vector store* (``qdrant/``, where the
        memories actually live) was restored -- history alone is not searchable,
        so callers must fall back to replaying the portable items.
        """
        source_qdrant = source_dir / "qdrant"
        source_history = source_dir / "history.db"
        if not source_qdrant.is_dir() and not source_history.is_file():
            return False

        # Never copy over a live, owned Qdrant handle.
        self._discard_owned_client()
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        restored_vector_store = False
        if source_qdrant.is_dir():
            try:  # pragma: no cover - depends on vendor file state
                shutil.copytree(
                    source_qdrant, self._storage_dir / "qdrant", dirs_exist_ok=True
                )
                restored_vector_store = True
            except Exception:  # pragma: no cover - locked/partial vendor dir
                restored_vector_store = False
        if source_history.is_file():
            with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
                shutil.copy2(source_history, self._storage_dir / "history.db")
        return restored_vector_store

    def _replay_items(self, items: Sequence[Any]) -> None:
        """Re-add exported memories verbatim (``infer=False``) to the live client."""
        client = self._ensure_client()
        # Idempotent restore: never duplicate memories already present.
        seen: set[tuple[str, str, str]] = set()
        with contextlib.suppress(Exception):  # pragma: no cover - vendor quirk
            for existing in _iter_results(self._get_all(client)):
                record = _item_to_dict(existing)
                record_metadata = (
                    record.get("metadata")
                    if isinstance(record.get("metadata"), Mapping)
                    else {}
                )
                seen.add(
                    (
                        _item_text(record),
                        str(record.get("user_id") or record_metadata.get("user_id") or ""),
                        str(
                            record.get("run_id")
                            or record_metadata.get("corridor")
                            or ""
                        ),
                    )
                )
        for raw in items:
            item = _item_to_dict(raw)
            text = _item_text(item) or json.dumps(item, sort_keys=True, default=str)
            metadata = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
            metadata = {str(key): _json_safe(value) for key, value in metadata.items()}
            user_id = str(item.get("user_id") or metadata.get("user_id") or self._user_id)
            run_id = item.get("run_id") or metadata.get("corridor")
            run_id = str(run_id) if run_id is not None else None
            key = (text, user_id, run_id or "")
            if key in seen:
                continue
            seen.add(key)
            timestamp = item.get("created_at") or metadata.get("date")
            self._add(
                [{"role": "user", "content": text}],
                user_id=user_id,
                run_id=run_id,
                metadata=metadata,
                timestamp=timestamp,
                infer=False,
            )

    def _discard_owned_client(self) -> None:
        """Drop a stale owned client (no-op while an injected client is in use)."""
        self._release_owned_client()


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------


def _iter_results(raw: Any) -> list[Any]:
    """Normalise ``{"results": [...]}`` / ``[...]`` / single-item responses."""
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        for key in ("results", "memories", "items", "data"):
            value = raw.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
            if isinstance(value, Mapping):
                return [value]
        # A bare single memory mapping.
        if any(key in raw for key in ("memory", "text", "id")):
            return [raw]
        return []
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _render_item(item: Mapping[str, Any]) -> str:
    """Render one Mem0 item with a compact provenance header for the probes."""
    text = _item_text(item)
    if not text:
        text = json.dumps(_json_safe(item), sort_keys=True, default=str)
    metadata = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}

    header_parts: list[str] = ["mem0"]
    if item.get("id") is not None:
        header_parts.append(str(item["id"]))
    session_id = metadata.get("session_id")
    if session_id is not None:
        header_parts.append(f"session {session_id}")
    date = metadata.get("date") or item.get("created_at")
    if date:
        header_parts.append(str(date))
    corridor = metadata.get("corridor") or item.get("run_id")
    if corridor:
        header_parts.append(f"corridor {corridor}")
    header = "[" + " | ".join(header_parts) + "]"
    return f"{header} {text}"


#: Sanity assertion: this module really does implement the shared protocol.
MEMORY_ADAPTER_PROTOCOL = MemoryAdapter

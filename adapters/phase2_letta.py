"""Letta (``letta-client``) ``MemoryAdapter`` for Phase 2 of the G1 Memory Gauntlet.

``LettaAdapter`` wires the *real* Letta server client (``letta-client==1.12.1``)
into the :class:`gauntlet.contracts.MemoryAdapter` seam so Letta can be scored as
a steel-manned comparator next to the local Phase 1 baselines.

Two Letta state surfaces are exercised on purpose, because they are the two an
operator would actually use:

``archival passages``
    Every ingested session is written as one archival passage::

        [corridor:<corridor> | session:<id> | date:<date>] User: ... Assistant: ...

    ``recall`` searches that archive with ``client.agents.passages.search``.

``core memory block``
    A single ``project_state`` block holds the *active* corridor-scoped fact
    view, one machine-parsable line per fact::

        [corridor:project-north | subject:project-north | predicate:database_engine
         | value:aurora-postgresql | date:2026-08-10 | supersedes:postgres-15]

    ``ingest_session`` rewrites the block through ``client.agents.blocks.update``
    so that a superseding fact *replaces* the line for the same
    ``(corridor, subject, predicate)`` key.  The block is the adapter's
    supersession graph; the passages are the append-only journal.

Deliberate limitations (the honest steel-man for Letta):

* corridor bleed is measured fairly -- when ``recall`` is called with
  ``corridor=...`` every passage/block line explicitly tagged with a *different*
  corridor is dropped before ranking, so a Letta server that mixes projects in
  one agent cannot leak Project South values into a Project North probe just
  because the server happens to return them;
* Letta has no executable pre-flight scar predicate wired here, so
  ``check_action`` always allows the action (``blocked_preflight=False``) --
  scar rules stay prompt-only on this arm;
* an archival passage can never be invalidated, so ``include_stale`` only
  changes ranking/annotation for passages; the core block already carries just
  the active view (``supersedes``/``reason`` tags keep the lineage visible).

Portability across the Session-16 brain swap is handled by Letta's own agent
file format: :meth:`LettaAdapter.export_state` writes ``agent.af`` (the exact
bytes returned by ``client.agents.export_file``) plus a human-auditable
``letta_state.json`` mirror, and :meth:`LettaAdapter.import_state` re-imports
the ``.af`` file into the target server and adopts the freshly created
``agent_id`` from ``resp.agent_ids[0]``.  ``import_state`` accepts either a
directory, the ``.af`` file itself, or the mapping returned by
``export_state()`` -- the runner's swap path hands over that dict directly.

The real Letta 0.16.8 server's ``agents.export_file`` payload (``.af``) carries
agents, blocks and tools but *no* archival passages, so core blocks round-trip
through ``import_file`` while the passage journal would be silently dropped.
:meth:`export_state` therefore also reads the agent's archival passages through
``client.agents.passages.list`` and records their text in the returned state
(``archival_passages``, plus the ``passages_exported`` count) and in
``letta_state.json``; :meth:`import_state` re-creates any exported passage the
imported agent does not already hold (``client.agents.passages.create``), using
multiset bookkeeping so an ``.af`` that *does* restore passages is not
duplicated.  A plain ``.af`` source simply has no passage payload, and servers
without a passage listing surface degrade to "nothing to carry" rather than
failing the swap.

Dependency injection and failure modes
--------------------------------------
The client is never faked silently.  ``letta_client`` may be injected (that is
how the offline unit tests drive the adapter deterministically); otherwise the
real SDK is imported lazily inside ``_ensure_client`` -- so importing this
module works even where ``letta-client`` only exists inside the Phase 2 venv --
and any missing package, missing server, or missing credentials surface as a
``RuntimeError`` instead of a quiet fall-back to a mock.

A self-hosted Letta server needs no API key, so ``_ensure_client`` only demands
one when ``base_url`` is *not* a loopback address (``localhost``, ``127.0.0.1``,
``::1``); the hosted API at e.g. ``https://api.letta.com`` still requires
``LETTA_API_KEY``.  ``LETTA_MODEL`` / ``LETTA_EMBEDDING`` override the adapter's
default model/embedding, and ``close()`` deletes the agent it created
(best-effort) so repeated arms do not litter the server.
"""

from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlsplit

from gauntlet.contracts import (
    ActionGuardResult,
    FactEvent,
    RetrievalResult,
    SessionTurn,
)

__all__ = [
    "PROJECT_STATE_BLOCK",
    "LettaAdapter",
    "parse_fact_line",
    "render_fact_line",
]

#: Label of the Letta core memory block that carries the active fact view.
PROJECT_STATE_BLOCK = "project_state"

#: Default Letta server endpoint (the documented local dev server address).
DEFAULT_BASE_URL = "http://127.0.0.1:8283"

#: Default model used when neither the caller nor ``LETTA_MODEL`` names one.
DEFAULT_MODEL = "openai/gpt-4o-mini"

#: Default embedding used when neither the caller nor ``LETTA_EMBEDDING`` names one.
DEFAULT_EMBEDDING = "openai/text-embedding-3-small"

#: Hostnames that identify a self-hosted local Letta server (no API key needed).
LOOPBACK_HOSTNAMES: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})

#: Name given to the in-memory .af upload buffer (servers sniff the extension).
_AF_UPLOAD_NAME = "agent.af"

#: Version stamp for the JSON mirror written next to ``agent.af``.
_STATE_VERSION = 1

#: Generous page size used when reading archival passages for an export.
#: ``agents.passages.list`` has no "count everything" mode, so a single big
#: ``limit`` read is used (and paged only if the server enforces a smaller cap).
_PASSAGE_EXPORT_LIMIT = 1000

#: Tag order used when rendering a fact line into the core block.
_FACT_TAG_ORDER: tuple[str, ...] = (
    "corridor",
    "subject",
    "predicate",
    "value",
    "date",
    "supersedes",
    "reason",
)

#: Tags that must be present for a block line to be treated as a fact record.
_FACT_REQUIRED_TAGS: frozenset[str] = frozenset(
    {"corridor", "subject", "predicate", "value", "date"}
)

_FACT_LINE_RE = re.compile(r"^\[(?P<body>.+)\]$")
_CORRIDOR_TAG_RE = re.compile(r"\[\s*corridor\s*:\s*([^\]|]+)")
_SAFE_TAG_RE = re.compile(r"[\r\n\t|]+")


# ---------------------------------------------------------------------------
# Small deterministic text helpers
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """Deterministic token estimate: ``max(1, len(text) // 4)``."""
    return max(1, len(str(text)) // 4)


def _field(obj: Any, name: str) -> Any:
    """Read ``name`` from a mapping or an SDK object (attribute access)."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _sanitize_tag(value: Any) -> str:
    """Collapse characters that would break the single-line tag format."""
    text = _SAFE_TAG_RE.sub(" ", str(value))
    text = text.replace("]", ")").replace("[", "(")
    return " ".join(text.split())


def render_fact_line(record: dict[str, Any]) -> str:
    """Render one fact record as a stable, parsable core-block line."""
    parts: list[str] = []
    for tag in _FACT_TAG_ORDER:
        value = _sanitize_tag(record.get(tag, ""))
        if value:
            parts.append(f"{tag}:{value}")
    return "[" + " | ".join(parts) + "]"


def parse_fact_line(line: str) -> dict[str, str] | None:
    """Parse a core-block fact line back into a record (``None`` if free text)."""
    match = _FACT_LINE_RE.match(line.strip())
    if match is None:
        return None
    record: dict[str, str] = {}
    for part in match.group("body").split(" | "):
        tag, separator, value = part.partition(":")
        if not separator:
            return None
        record[tag.strip()] = value.strip()
    if not _FACT_REQUIRED_TAGS.issubset(record):
        return None
    return record


def _record_key(record: dict[str, Any]) -> tuple[str, str, str] | None:
    """Supersession key of a parsed record: ``(corridor, subject, predicate)``."""
    if "raw" in record:
        return None
    return (
        str(record.get("corridor", "")),
        str(record.get("subject", "")),
        str(record.get("predicate", "")),
    )


def _render_record(record: dict[str, Any]) -> str:
    """Render either a parsed fact record or a preserved unparsable raw line."""
    if "raw" in record:
        return str(record["raw"])
    return render_fact_line(record)


def _parse_block_lines(value: str) -> list[dict[str, str]]:
    """Split a core-block value into fact records plus preserved free text."""
    records: list[dict[str, str]] = []
    for raw_line in str(value or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        record = parse_fact_line(line)
        records.append(record if record is not None else {"raw": line})
    return records


def _fact_record(fact: FactEvent, *, default_corridor: str) -> dict[str, str]:
    """Build the core-block record for one :class:`FactEvent`."""
    record = {
        "corridor": str(fact.corridor or default_corridor or "general"),
        "subject": str(fact.subject),
        "predicate": str(fact.predicate),
        "value": str(fact.value),
        "date": str(fact.date),
    }
    if fact.supersedes_value:
        record["supersedes"] = str(fact.supersedes_value)
    if fact.reason:
        record["reason"] = str(fact.reason)
    return record


def _passage_text(passage: Any) -> str:
    """Extract the text payload from a Letta passage object or mapping."""
    text = _field(passage, "text")
    if text is None:
        text = _field(passage, "content")
    return str(text).strip() if text is not None else ""


def _as_sequence(result: Any, keys: Sequence[str]) -> list[Any]:
    """Coerce a Letta list response (list, wrapper object, dict) to a list."""
    if result is None:
        return []
    if isinstance(result, (list, tuple)):
        return list(result)
    for key in keys:
        value = _field(result, key)
        if isinstance(value, (list, tuple)):
            return list(value)
    if _passage_text(result):
        return [result]
    return []


def _passage_corridor(text: str) -> str | None:
    """Corridor a passage was tagged with at ingest time (``None`` if untagged)."""
    match = _CORRIDOR_TAG_RE.search(str(text))
    return match.group(1).strip() if match else None


def _is_foreign_corridor(tag: str | None, corridor: str | None) -> bool:
    """True when ``tag`` names a corridor different from the requested one.

    Untagged material is never treated as foreign: only explicit cross-corridor
    tags are filtered, which is exactly the bleed this adapter must not import.
    """
    if not corridor or tag is None:
        return False
    return tag.strip().lower() != str(corridor).strip().lower()


def _sha256(data: bytes) -> str:
    """Hex SHA-256 of the .af payload (registry/audit provenance)."""
    return hashlib.sha256(data).hexdigest()


def _is_loopback_host(hostname: str | None) -> bool:
    """True when ``hostname`` names the local machine (keyless self-hosted Letta).

    ``localhost``, ``127.0.0.1`` and ``::1`` are always accepted; any other
    loopback literal (e.g. ``127.0.0.2``) is recognised too so a local server
    bound to another loopback address still works without credentials.
    """
    host = str(hostname or "").strip().strip("[]").lower()
    if not host:
        return False
    if host in LOOPBACK_HOSTNAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _base_url_host(base_url: str | None) -> str | None:
    """Hostname portion of ``base_url`` (``None`` when it cannot be parsed)."""
    text = str(base_url or "").strip()
    try:
        host = urlsplit(text).hostname
    except ValueError:  # pragma: no cover - defensive: malformed URL
        return None
    if host is None and text:  # tolerate a scheme-less "127.0.0.1:8283"
        try:
            host = urlsplit("//" + text.lstrip("/")).hostname
        except ValueError:  # pragma: no cover - defensive: malformed host
            return None
    return host


# ---------------------------------------------------------------------------
# LettaAdapter
# ---------------------------------------------------------------------------


class LettaAdapter:
    """``MemoryAdapter`` backed by a live Letta server (core blocks + passages)."""

    name: str = "letta-server"
    supports_cross_vendor_swap: bool = True

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        agent_name: str = "g1-letta-agent",
        model: str | None = None,
        embedding: str | None = None,
        letta_client: Any = None,
    ) -> None:
        self.base_url: str = base_url or os.environ.get("LETTA_BASE_URL", DEFAULT_BASE_URL)
        # Secrets come from the caller or the environment only; they are never
        # logged nor mirrored into letta_state.json.
        self.api_key: str | None = api_key or os.environ.get("LETTA_API_KEY")
        self.agent_name: str = agent_name
        # Resolution order: explicit argument, env override, documented default.
        self.model: str = model or os.environ.get("LETTA_MODEL") or DEFAULT_MODEL
        self.embedding: str = (
            embedding or os.environ.get("LETTA_EMBEDDING") or DEFAULT_EMBEDDING
        )

        self._client: Any = letta_client
        self._agent_id: str | None = None
        self._closed: bool = False
        self._ingested_sessions: int = 0
        self._passages_written: int = 0
        self._block_updates: int = 0

    # -- protocol surface ---------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"{type(self).__name__}(base_url={self.base_url!r}, "
            f"agent_name={self.agent_name!r}, agent_id={self._agent_id!r})"
        )

    def __enter__(self) -> "LettaAdapter":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def ingest_session(self, turn: SessionTurn) -> None:
        """Write one session to Letta as an archival passage (+ core block fact).

        The agent -- created with an empty ``project_state`` core block -- is
        provisioned lazily on the first ingest of this adapter instance.
        """
        agent_id = self._ensure_agent()
        client = self._ensure_client()

        passage_text = (
            f"[corridor:{turn.corridor} | session:{turn.session_id} | date:{turn.date}] "
            f"User: {turn.user_message} Assistant: {turn.assistant_message}"
        )
        try:
            client.agents.passages.create(agent_id=agent_id, text=passage_text)
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise RuntimeError(
                "letta-server: failed to write archival passage for "
                f"session {turn.session_id} on agent {agent_id!r}: {exc}"
            ) from exc
        self._passages_written += 1

        if turn.facts:
            self._update_project_state(turn.facts, default_corridor=turn.corridor)

        self._ingested_sessions += 1

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 8,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult:
        """Search Letta archival passages + core block lines for ``query``.

        ``corridor`` scopes both surfaces: every passage whose ``[corridor:...]``
        tag names a different corridor, and every core-block line tagged with a
        different corridor, is dropped before ranking so no cross-corridor bleed
        is attributed to the comparator.
        """
        started = time.perf_counter()
        limit = max(1, int(top_k))
        query_text = str(query or "")

        if self._agent_id is None:
            return self._empty_result(started, corridor=corridor, top_k=limit)

        agent_id = self._agent_id
        self._ensure_client()

        # 1. The canonical active-fact view from the core memory block.
        block_snippets, block_meta = self._recall_core_blocks(corridor=corridor)

        # 2. The append-only archival journal.
        passage_snippets, passage_meta = self._recall_passages(
            agent_id,
            query_text,
            limit=limit,
            corridor=corridor,
            exact_literal=exact_literal,
        )

        snippets = [*block_snippets, *passage_snippets][:limit]
        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        metadata: dict[str, Any] = {
            "adapter": self.name,
            "agent_id": agent_id,
            "agent_name": self.agent_name,
            "corridor": corridor,
            "top_k": limit,
            "include_stale": bool(include_stale),
            "exact_literal": bool(exact_literal),
            "sources": ["core_block:project_state", "archival_passages"],
            **block_meta,
            **passage_meta,
        }
        return RetrievalResult(
            snippets=tuple(snippets),
            latency_ms=latency_ms,
            estimated_tokens=sum(_estimate_tokens(snippet) for snippet in snippets),
            metadata=metadata,
        )

    def check_action(
        self,
        action_request: dict[str, Any],
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult:
        """Letta has no executable pre-flight scar predicate on this arm.

        Promoted scar rules are prompt-level only for this comparator, so the
        guard always allows the action and reports that nothing was blocked.
        ``action_request``/``corridor`` are accepted for protocol parity.
        """
        del action_request, corridor  # intentionally unused: no scar predicate
        return ActionGuardResult(
            allowed=True,
            blocked_preflight=False,
            matched_scar_id=None,
            reason="letta-server: no executable pre-flight scar predicate",
        )

    def export_state(self, dest_dir: str | Path | None = None) -> dict[str, Any]:
        """Export the Letta agent as ``<dest_dir>/agent.af`` (+ JSON mirror).

        ``client.agents.export_file`` is the only .af producer, so its payload is
        written verbatim; ``letta_state.json`` records the agent identity, the
        .af digest, the core-block snapshot and -- because the real 0.16.8 .af
        omits them -- the full archival passage journal, for auditability.  With
        no ``dest_dir`` the same state is returned as a dict (protocol shape).
        ``state["archival_passages"]`` lists the passage texts in server order
        and ``state["passages_exported"]`` counts them.
        """
        agent_id = self._ensure_agent()
        client = self._ensure_client()

        try:
            payload = client.agents.export_file(agent_id=agent_id)
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise RuntimeError(
                f"letta-server: failed to export agent {agent_id!r} to .af: {exc}"
            ) from exc
        af_bytes = self._coerce_af_bytes(payload)
        # The real server's .af omits archival passages: read the journal here so
        # import_state() can re-create it on the post-swap agent.
        archival_passages = self._read_passage_texts(agent_id)

        state: dict[str, Any] = {
            "version": _STATE_VERSION,
            "adapter": self.name,
            "agent_id": agent_id,
            "agent_name": self.agent_name,
            "model": self.model,
            "embedding": self.embedding,
            "base_url": self.base_url,
            "af_sha256": _sha256(af_bytes),
            "af_bytes": len(af_bytes),
            "core_blocks": self._block_snapshot(),
            "archival_passages": archival_passages,
            "passages_exported": len(archival_passages),
            "ingested_sessions": self._ingested_sessions,
            "passages_written": self._passages_written,
            "block_updates": self._block_updates,
        }

        if dest_dir is None:
            return {**state, "agent_af": af_bytes.decode("utf-8", "replace")}

        target = Path(dest_dir)
        target.mkdir(parents=True, exist_ok=True)
        (target / "agent.af").write_bytes(af_bytes)
        (target / "letta_state.json").write_text(
            json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        return state

    def import_state(self, src_dir: str | Path | Mapping[str, Any]) -> None:
        """Import an ``agent.af`` export and adopt the freshly created agent id.

        Accepted ``src_dir`` shapes (the runner's swap path hands over the second
        one, so all of them must work):

        * a directory holding ``agent.af`` (plus ``letta_state.json``);
        * the ``.af`` file itself;
        * the mapping returned by :meth:`export_state`, whose ``agent_af`` value
          is the .af payload as raw ``bytes`` or as its UTF-8 ``str`` mirror.

        Archival passages the ``.af`` did not restore (the real 0.16.8 export
        never carries them) are re-created from the exported
        ``archival_passages`` payload; passages the ``.af`` itself already
        restored are left alone, so a swap never duplicates the journal.
        """
        af_bytes = self._resolve_af_bytes(src_dir)
        exported_passages = self._resolve_exported_passages(src_dir)

        client = self._ensure_client()
        response = self._call_import(client, af_bytes)
        agent_ids = _field(response, "agent_ids")
        if not agent_ids:
            raise RuntimeError(
                "letta-server: .af import returned no agent_ids "
                f"(response={response!r})"
            )
        self._agent_id = str(list(agent_ids)[0])
        self._restore_passages(self._agent_id, exported_passages)

    @staticmethod
    def _resolve_af_bytes(src_dir: str | Path | Mapping[str, Any]) -> bytes:
        """Normalise an import source (directory, ``.af`` file, mapping) to bytes."""
        if isinstance(src_dir, Mapping):
            payload: Any = src_dir.get("agent_af")
            if payload is None:
                candidate = src_dir.get("af_bytes")
                if isinstance(candidate, (bytes, bytearray, memoryview)):
                    payload = candidate
            if payload is None:
                raise ValueError(
                    "letta-server: state mapping carries no agent_af payload to "
                    f"import (keys={sorted(str(key) for key in src_dir)})"
                )
            if isinstance(payload, str):
                return payload.encode("utf-8")
            if isinstance(payload, (bytes, bytearray, memoryview)):
                return bytes(payload)
            if isinstance(payload, Path):
                return payload.read_bytes()
            reader = getattr(payload, "read", None)
            if callable(reader):
                data = reader()
                return data.encode("utf-8") if isinstance(data, str) else bytes(data)
            raise ValueError(
                "letta-server: state mapping agent_af payload is neither bytes nor "
                f"str (got {type(payload).__name__})"
            )

        source = Path(src_dir)
        af_path = source if source.suffix == ".af" else source / "agent.af"
        if not af_path.is_file():
            raise FileNotFoundError(
                f"letta-server: no Letta agent file to import at {af_path!s}"
            )
        return af_path.read_bytes()

    @staticmethod
    def _resolve_exported_passages(
        src_dir: str | Path | Mapping[str, Any],
    ) -> list[str]:
        """Archival passage texts carried by an import source ([] when absent).

        The mapping from :meth:`export_state` carries them directly; a directory
        carries them in its ``letta_state.json`` mirror.  A bare ``.af`` file has
        no passage payload at all (the real 0.16.8 export never carries one), so
        it simply contributes nothing.
        """
        payload: Any = None
        if isinstance(src_dir, Mapping):
            payload = src_dir.get("archival_passages")
        else:
            source = Path(src_dir)
            state_path = (
                source / "letta_state.json" if source.suffix != ".af" else None
            )
            if state_path is not None and state_path.is_file():
                try:
                    mirror = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):  # unreadable mirror: nothing to carry
                    mirror = None
                if isinstance(mirror, Mapping):
                    payload = mirror.get("archival_passages")

        if payload is None:
            return []
        if isinstance(payload, Mapping):
            payload = _field(payload, "passages") or _field(payload, "items")
            if payload is None:
                return []
        if isinstance(payload, str):
            texts: Iterable[Any] = [payload]
        elif isinstance(payload, Iterable):
            texts = payload
        else:
            texts = [payload]
        resolved: list[str] = []
        for entry in texts:
            if isinstance(entry, str):
                text = entry.strip()
            else:
                text = _passage_text(entry)
            if text:
                resolved.append(text)
        return resolved

    def _read_passage_texts(self, agent_id: str) -> list[str]:
        """Every archival passage text on ``agent_id``, in server order.

        Uses ``client.agents.passages.list`` (the real signature is
        ``list(agent_id, *, after, ascending, before, limit, search)``) with a
        generous ``limit``, falling back through keyword/positional shapes on
        ``TypeError``.  A server or client without a passage listing surface
        yields ``[]`` -- exporting must never fail just because passages cannot
        be enumerated.
        """
        client = self._ensure_client()
        passages_api = getattr(getattr(client, "agents", None), "passages", None)
        lister = getattr(passages_api, "list", None)
        if not callable(lister):
            return []

        raw: Any = None
        for attempt in (
            lambda: lister(agent_id=agent_id, limit=_PASSAGE_EXPORT_LIMIT),
            lambda: lister(agent_id, limit=_PASSAGE_EXPORT_LIMIT),
            lambda: lister(agent_id=agent_id),
            lambda: lister(agent_id),
        ):
            try:
                raw = attempt()
            except TypeError:
                continue
            except Exception:  # noqa: BLE001 - export must not die on enumeration
                return []
            break
        if raw is None:
            return []
        if not isinstance(raw, (list, tuple, dict, str)) and hasattr(raw, "__iter__"):
            # Lazy iterators/paginators: materialise them so every page is read.
            try:
                raw = list(raw)
            except Exception:  # noqa: BLE001 - export must not die on enumeration
                return []

        texts: list[str] = []
        for passage in _as_sequence(raw, ("passages", "items", "data")):
            text = _passage_text(passage)
            if text:
                texts.append(text)
        return texts

    def _restore_passages(self, agent_id: str, expected: Sequence[str]) -> int:
        """Create the exported passages the imported agent does not already hold.

        Multiset-aware: the ``.af`` may already have restored some (or all) of
        the journal, so each already-present occurrence cancels one exported
        occurrence and only the remainder is re-created.  Returns the number of
        passages created.
        """
        wanted = [str(text) for text in expected if str(text).strip()]
        if not wanted:
            return 0
        outstanding = Counter(wanted)
        for text in self._read_passage_texts(agent_id):
            if outstanding[text] > 0:
                outstanding[text] -= 1

        missing = [text for text in wanted if outstanding[text] > 0]
        if not missing:
            return 0

        client = self._ensure_client()
        create = getattr(getattr(client.agents, "passages", None), "create", None)
        if not callable(create):
            raise RuntimeError(
                "letta-server: the Letta client exposes no "
                "agents.passages.create, so the exported archival passages "
                f"cannot be restored onto agent {agent_id!r}"
            )

        created = 0
        for text in wanted:
            if outstanding[text] <= 0:
                continue
            outstanding[text] -= 1
            try:
                try:
                    create(agent_id=agent_id, text=text)
                except TypeError:
                    create(agent_id, text=text)
            except Exception as exc:  # noqa: BLE001 - re-raised with context
                raise RuntimeError(
                    "letta-server: failed to re-create an archival passage on "
                    f"agent {agent_id!r}: {exc}"
                ) from exc
            created += 1
        return created

    def close(self) -> None:
        """Delete this adapter's agent, then close the SDK client (never raises).

        Removing the agent keeps a self-hosted server from accumulating one
        throw-away agent per arm and per swap; it is strictly best-effort so
        shutdown can never mask a measurement result.
        """
        client, self._client = self._client, None
        self._closed = True
        agent_id, self._agent_id = self._agent_id, None
        if client is None:
            return
        if agent_id:
            agents = getattr(client, "agents", None)
            deleter: Callable[..., Any] | None = getattr(agents, "delete", None)
            if callable(deleter):
                try:
                    deleter(agent_id)
                except Exception:  # noqa: BLE001 - shutdown must never raise
                    pass
        closer: Callable[..., Any] | None = getattr(client, "close", None)
        if not callable(closer):
            return
        try:
            closer()
        except Exception:  # noqa: BLE001 - shutdown must not mask test results
            pass

    # -- client / agent lifecycle -------------------------------------------

    def _ensure_client(self) -> Any:
        """Return the injected client, or lazily build a real ``Letta`` client.

        Never substitutes a mock: a missing SDK, a missing server, or missing
        credentials raise ``RuntimeError`` with remediation hints.

        A *self-hosted* server on a loopback address needs no API key, so the
        client is then built with ``base_url`` alone; any non-loopback host
        (e.g. ``https://api.letta.com``) still requires ``LETTA_API_KEY``.
        """
        if self._client is not None:
            return self._client
        if self._closed:
            raise RuntimeError(
                "letta-server: adapter is closed; construct a new LettaAdapter "
                "or call import_state() again"
            )
        try:  # lazy import so this module imports without the SDK installed
            import letta_client
        except ImportError as exc:
            raise RuntimeError(
                "letta-server: the 'letta-client' package is not importable. "
                "Install it in the Phase 2 venv (pip install letta-client==1.12.1) "
                "or inject a live client via letta_client=..."
            ) from exc

        client_cls = getattr(letta_client, "Letta", None)
        if client_cls is None:
            raise RuntimeError(
                "letta-server: 'letta_client.Letta' is missing from the installed "
                "package; install letta-client==1.12.1"
            )
        keyless_ok = _is_loopback_host(_base_url_host(self.base_url))
        if not self.api_key and not keyless_ok:
            raise RuntimeError(
                "letta-server: no Letta API key available; pass api_key=... or set "
                "LETTA_API_KEY (only a loopback self-hosted server such as "
                "http://127.0.0.1:8283 may be used keyless)"
            )
        kwargs: dict[str, Any] = {"base_url": self.base_url}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        try:
            client = client_cls(**kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise RuntimeError(
                f"letta-server: could not create a Letta client for "
                f"{self.base_url!r}: {exc}"
            ) from exc
        self._client = client
        return client

    def _ensure_agent(self) -> str:
        """Create the Letta agent (with the ``project_state`` block) once."""
        if self._agent_id is not None:
            return self._agent_id
        client = self._ensure_client()
        memory_blocks = [{"label": PROJECT_STATE_BLOCK, "value": ""}]
        kwargs: dict[str, Any] = {
            "name": self.agent_name,
            "memory_blocks": memory_blocks,
        }
        if self.model:
            kwargs["model"] = self.model
        if self.embedding:
            kwargs["embedding"] = self.embedding
        try:
            agent = client.agents.create(**kwargs)
        except TypeError:
            # Some letta-client revisions only take the identity kwargs.
            try:
                agent = client.agents.create(
                    name=self.agent_name, memory_blocks=list(memory_blocks)
                )
            except Exception as exc:  # noqa: BLE001 - re-raised with context
                raise RuntimeError(
                    "letta-server: failed to create agent "
                    f"{self.agent_name!r} on {self.base_url!r}: {exc}"
                ) from exc
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise RuntimeError(
                "letta-server: failed to create agent "
                f"{self.agent_name!r} on {self.base_url!r} "
                f"(is the Letta server running?): {exc}"
            ) from exc

        agent_id = _field(agent, "id")
        if not agent_id:
            raise RuntimeError(
                f"letta-server: agent creation returned no id (agent={agent!r})"
            )
        self._agent_id = str(agent_id)
        return self._agent_id

    # -- ingest internals ---------------------------------------------------

    def _update_project_state(
        self, facts: Iterable[FactEvent], *, default_corridor: str
    ) -> None:
        """Rewrite the ``project_state`` block with corridor-scoped fact lines."""
        client = self._ensure_client()
        records = _parse_block_lines(self._read_block_value())
        for fact in facts:
            record = _fact_record(fact, default_corridor=default_corridor)
            # A newer value for the same (corridor, subject, predicate) replaces
            # the older line: that is this adapter's supersession graph.
            key = _record_key(record)
            records = [r for r in records if _record_key(r) != key]
            rendered = render_fact_line(record)
            if not any(_render_record(r) == rendered for r in records):
                records.append(record)
        value = "\n".join(_render_record(record) for record in records)
        try:
            client.agents.blocks.update(
                PROJECT_STATE_BLOCK, agent_id=self._agent_id, value=value
            )
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise RuntimeError(
                f"letta-server: failed to update the {PROJECT_STATE_BLOCK!r} core "
                f"block on agent {self._agent_id!r}: {exc}"
            ) from exc
        self._block_updates += 1

    def _read_block_value(self, label: str = PROJECT_STATE_BLOCK) -> str:
        """Current value of a core memory block (empty string when absent)."""
        for block in self._list_blocks():
            if str(_field(block, "label") or "") == label:
                value = _field(block, "value")
                return str(value) if value is not None else ""
        return ""

    def _list_blocks(self) -> list[Any]:
        """All core memory blocks attached to this adapter's agent."""
        client = self._ensure_client()
        try:
            blocks = client.agents.blocks.list(agent_id=self._agent_id)
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise RuntimeError(
                f"letta-server: failed to list core blocks on agent "
                f"{self._agent_id!r}: {exc}"
            ) from exc
        return _as_sequence(blocks, ("blocks", "items", "data"))

    def _block_snapshot(self) -> list[dict[str, str]]:
        """JSON-safe snapshot of every core block (for the audit mirror)."""
        snapshot: list[dict[str, str]] = []
        for block in self._list_blocks():
            snapshot.append(
                {
                    "label": str(_field(block, "label") or ""),
                    "value": str(_field(block, "value") or ""),
                }
            )
        return snapshot

    # -- recall internals ---------------------------------------------------

    def _recall_core_blocks(
        self, *, corridor: str | None
    ) -> tuple[list[str], dict[str, Any]]:
        """Corridor-filtered fact lines from the ``project_state`` core block."""
        snippets: list[str] = []
        filtered = 0
        for block in self._list_blocks():
            if str(_field(block, "label") or "") != PROJECT_STATE_BLOCK:
                continue
            for record in _parse_block_lines(str(_field(block, "value") or "")):
                key = _record_key(record)
                tag = key[0] if key is not None else None
                if _is_foreign_corridor(tag, corridor):
                    filtered += 1
                    continue
                snippets.append(_render_record(record))
        return snippets, {
            "core_block_lines": len(snippets),
            "core_block_lines_filtered": filtered,
        }

    def _recall_passages(
        self,
        agent_id: str,
        query: str,
        *,
        limit: int,
        corridor: str | None,
        exact_literal: bool,
    ) -> tuple[list[str], dict[str, Any]]:
        """Corridor-filtered archival passage matches for ``query``."""
        client = self._ensure_client()
        try:
            try:
                raw = client.agents.passages.search(
                    agent_id=agent_id, query=query, top_k=limit * 2
                )
            except TypeError:
                raw = client.agents.passages.search(
                    agent_id=agent_id, query=query, limit=limit * 2
                )
        except Exception as exc:  # noqa: BLE001 - re-raised with context
            raise RuntimeError(
                "letta-server: archival passage search failed on agent "
                f"{agent_id!r}: {exc}"
            ) from exc

        passages = _as_sequence(raw, ("passages", "results", "data"))
        texts: list[str] = []
        filtered = 0
        for passage in passages:
            text = _passage_text(passage)
            if not text:
                continue
            if _is_foreign_corridor(_passage_corridor(text), corridor):
                filtered += 1
                continue
            texts.append(text)

        if exact_literal and query:
            needle = query.strip().lower()
            texts.sort(key=lambda text: 0 if needle in text.lower() else 1)

        snippets = texts[:limit]
        return snippets, {
            "passage_hits": len(snippets),
            "passage_hits_filtered": filtered,
            "passage_matches_raw": len(passages),
        }

    def _empty_result(
        self, started: float, *, corridor: str | None, top_k: int
    ) -> RetrievalResult:
        """Result for a recall issued before any session was ingested."""
        return RetrievalResult(
            snippets=(),
            latency_ms=max(0.0, (time.perf_counter() - started) * 1000.0),
            estimated_tokens=0,
            metadata={
                "adapter": self.name,
                "agent_id": None,
                "corridor": corridor,
                "top_k": top_k,
                "note": "no Letta agent yet: ingest_session() first",
            },
        )

    # -- export / import internals ------------------------------------------

    @staticmethod
    def _coerce_af_bytes(payload: Any) -> bytes:
        """Normalise whatever ``export_file`` returned into .af bytes."""
        if payload is None:
            raise RuntimeError("letta-server: agent export returned no payload")
        if isinstance(payload, bytes):
            return payload
        if isinstance(payload, (bytearray, memoryview)):
            return bytes(payload)
        if isinstance(payload, Path):
            return payload.read_bytes()
        reader = getattr(payload, "read", None)
        if callable(reader):
            data = reader()
            if isinstance(data, str):
                return data.encode("utf-8")
            return bytes(data)
        return str(payload).encode("utf-8")

    @staticmethod
    def _af_upload_buffer(af_bytes: bytes) -> io.BytesIO:
        """In-memory ``agent.af`` upload buffer (named so servers sniff the type)."""
        buffer = io.BytesIO(af_bytes)
        buffer.name = _AF_UPLOAD_NAME
        return buffer

    def _call_import(self, client: Any, af_bytes: bytes) -> Any:
        """Call ``agents.import_file`` across the SDK's accepted file shapes.

        Shape order matters: a *named* in-memory buffer is what the SDK's
        multipart upload expects (it derives the filename/content-type from
        ``buf.name``), then the ``(filename, bytes, content_type)`` tuple that
        httpx/openai also accept for a ``file=`` field, then the remaining
        legacy shapes (raw bytes, positional buffer, buffered reader).
        """
        agents = client.agents
        attempts: list[tuple[str, Callable[[], Any]]] = [
            (
                "named-file-like",
                lambda: agents.import_file(file=self._af_upload_buffer(af_bytes)),
            ),
            (
                "filename-tuple",
                lambda: agents.import_file(
                    file=(_AF_UPLOAD_NAME, af_bytes, "application/json")
                ),
            ),
            (
                "bytes",
                lambda: agents.import_file(file=af_bytes),
            ),
            (
                "file-like-positional",
                lambda: agents.import_file(self._af_upload_buffer(af_bytes)),
            ),
            (
                "buffered-reader",
                lambda: agents.import_file(file=io.BufferedReader(io.BytesIO(af_bytes))),
            ),
        ]
        errors: list[str] = []
        for label, call in attempts:
            try:
                return call()
            except (TypeError, ValueError, AttributeError) as exc:
                errors.append(f"{label}: {exc}")
            except Exception as exc:  # noqa: BLE001 - re-raised with context
                raise RuntimeError(
                    f"letta-server: .af import failed on {self.base_url!r}: {exc}"
                ) from exc
        raise RuntimeError(
            "letta-server: could not call agents.import_file with any supported "
            "argument shape (tried named file object, (filename, bytes, "
            "content_type) tuple, raw bytes, positional file object): "
            + "; ".join(errors)
        )


"""G3 real tool dispatcher — probe write-blocking, snapshot rollback, turn caps.

This module is the single seam the G3 runner uses to turn one model tool call into
one real memory operation, on whichever arm the call belongs to
(``PREREGISTRATION_G3_v1_0.md`` §2.1, §2.3, §5.3.1):

``A1`` / ``A2`` / ``A3`` (Aedelgard)
    Every call is routed into the pinned ``aedelgard-core`` dispatcher
    ``harness/tools.py`` ``execute_tool(name, inputs, memory_manager=...)`` with a
    real ``harness/memory.py`` ``MemoryManager`` rooted in the arm's **own** data
    root.  For ``A2``/``A3`` a real ``harness/journal.py``
    ``ConversationJournal`` receives every turn.  Nothing is re-filed through the
    adapter-side vendor miner/searcher seams: that is the v0.1-era B2 defect
    (review item R3) and it is prohibited here.

``S1`` / ``S2`` (stock MemPalace)
    Every call is routed into the shipped ``mempalace==3.8.0``
    ``mempalace/mcp_server.py`` ``tool_*`` functions, on the arm's own palace, with
    ``MEMPALACE_PALACE_PATH`` / ``HOME`` / ``TMPDIR`` inside its own data root
    (stock keeps its knowledge graph at ``~/.mempalace/knowledge_graph.sqlite3``
    when no ``--palace`` flag is given, so a shared ``HOME`` would merge every
    stock arm's KG).  ``S2`` additionally runs stock's own auto-capture
    (``mempalace.convo_miner.mine_convos``) at session end.

``S0``
    The stateless floor: no tools at all.

Three protocol invariants are implemented *here*, not in the runner:

1. **Probe write-blocking (§5.3.1 item 2).** While a dispatcher is in probing
   mode, only read-only retrieval tools may execute.  Every memory-mutating tool
   call returns the *exact identical* JSON payload on every arm --
   :data:`PROBE_WRITE_BLOCKED_PAYLOAD` -- and is counted on
   :attr:`ArmDispatcher.probe_write_blocked_count`.  Unknown tool names fail
   closed (blocked) rather than executing.

2. **Snapshot rollback (§5.3.1 item 2).** Entering probing mode captures a
   :class:`MemorySnapshot` of the arm's data root; leaving it (or ending a probe
   session) verifies the root is byte-identical and restores it from the snapshot
   if any side-effect leaked.  Auto-journaling (``A2``/``A3``) and
   ``convo_miner`` (``S2``) are disabled while probing.

3. **Turn caps (§5.3.1 item 4).** :func:`run_turn_capped_loop` counts **one model
   response as one turn**; parallel tool calls emitted in a single assistant
   response are executed but count as that one turn, and ``turn_cap_hits`` is
   reported.

``A2`` / ``A3`` / ``S2`` automatic storage is verified, never assumed
---------------------------------------------------------------------
An arm whose automatic storage silently writes nothing is indistinguishable from
``A1`` / ``S1``, so :meth:`ArmDispatcher.end_session` checks the *destination*
rather than the call's return value: ``S2`` requires the stock palace's
``mempalace_drawers`` count to grow across ``convo_miner.mine_convos`` (which
always returns ``None`` in ``mempalace==3.8.0``), and ``A2`` / ``A3`` require the
core ``ConversationJournal`` to grow by at least one line per recorded turn, plus
a positive drawer delta from ``mine_batch_dir`` whenever new archive ``.md``
files appeared during the session.  A zero delta raises
:class:`DispatcherBackendError` (``... auto-storage failed ...``), which the runner
voids as ``VOID_AUTO_STORAGE_FAILED``.

Fail-closed dispatch
--------------------
When ``dry_run=False`` and the arm's real runtime is unavailable (no core
checkout / no ``harness.tools`` / no importable ``mempalace``, or a core that
resolves outside ``core_root``), the dispatcher **raises**
:class:`DispatcherBackendError`.  It never answers from an adapter-side replica,
so :attr:`ArmDispatcher.used_fallback_replica` stays ``False`` because no
fallback was ever used -- and a run cannot silently report real-path provenance
it does not have.  ``dry_run=True`` is the only simulated mode, and it is flagged
in every returned payload.

Process-level isolation
-----------------------
An arm that runs as its own process (:func:`run_arm_subprocess`) gets an
isolated ``home`` / ``tmp`` / ``data`` and a read-only ``cwd``
(``chmod 0o555``, restored afterwards); the three isolation variables are set in
the *child's* environment only, so concurrent arms in one harness process never
inherit each other's ``HOME``/``TMPDIR``.  In-process, the same read-only working
directory is available through :meth:`ArmDispatcher.lock_cwd_readonly`, and
:meth:`ArmDispatcher.close` restores its write bits so the arm root stays
removable.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import tokenize
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "AEDELGARD_READ_TOOLS",
    "AEDELGARD_WRITE_TOOLS",
    "LIFECYCLE_TOOLS",
    "PALACE_DRAWER_COLLECTION",
    "PROBE_READ_TOOLS",
    "PROBE_WRITE_BLOCKED_PAYLOAD",
    "PROBE_WRITE_BLOCKED_REASON",
    "PROBE_WRITE_TOOLS",
    "SNAPSHOT_DIRECTORIES",
    "STOCK_READ_TOOLS",
    "STOCK_WRITE_TOOLS",
    "TOOL_NAMES_BY_ARM",
    "ArmDispatcher",
    "DispatcherBackendError",
    "MemorySnapshot",
    "discover_core_root",
    "run_arm_subprocess",
    "run_turn_capped_loop",
]


# ---------------------------------------------------------------------------
# Frozen tool inventories (§2.1 tool parity)
# ---------------------------------------------------------------------------

#: ``aedelgard-core`` memory tools as dispatched by ``harness/tools.py``.
AEDELGARD_READ_TOOLS: frozenset[str] = frozenset(
    {
        "palace_search",
        "palace_kg_query",
        "palace_kg_timeline",
        "palace_diary_read",
        "palace_taxonomy",
        "palace_wake_up",
        "journal_find",
    }
)

#: ``mempalace==3.8.0`` native MCP read tools.
STOCK_READ_TOOLS: frozenset[str] = frozenset(
    {
        "mempalace_search",
        "mempalace_get_drawer",
        "mempalace_list_drawers",
        "mempalace_kg_query",
        "mempalace_kg_timeline",
        "mempalace_diary_read",
        "mempalace_get_taxonomy",
        "mempalace_status",
    }
)

#: The frozen §2.3 list of memory-mutating tool calls.  Exactly these names are
#: refused with :data:`PROBE_WRITE_BLOCKED_PAYLOAD` during probing.
AEDELGARD_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "palace_add_drawer",
        "palace_supersede_drawer",
        "palace_retire_drawer",
        "palace_kg_add",
        "palace_kg_invalidate",
        "memory_log",
        "palace_diary_write",
    }
)

STOCK_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "mempalace_add_drawer",
        "mempalace_delete_drawer",
        "mempalace_update_drawer",
        "mempalace_kg_add",
        "mempalace_kg_invalidate",
        "mempalace_kg_supersede",
    }
)

#: Every write tool on either arm (the §2.3 frozen 13-tool list).
PROBE_WRITE_TOOLS: frozenset[str] = frozenset(
    AEDELGARD_WRITE_TOOLS | STOCK_WRITE_TOOLS
)

#: Tools that may still execute while probing (read-only retrieval only).
PROBE_READ_TOOLS: frozenset[str] = frozenset(
    AEDELGARD_READ_TOOLS | STOCK_READ_TOOLS
)

#: Palace / knowledge-graph lifecycle tools (§2.1 "Lifecycle" row on each arm).
#: A Phase 1 correction that never touches one of these is filed *only* in
#: ``memory_log`` (``corrections_only_in_memory_log``, §5.3).
LIFECYCLE_TOOLS: frozenset[str] = frozenset(
    {
        "palace_supersede_drawer",
        "palace_retire_drawer",
        "palace_kg_invalidate",
        "mempalace_update_drawer",
        "mempalace_delete_drawer",
        "mempalace_kg_invalidate",
        "mempalace_kg_supersede",
    }
)

#: The exact tool list each arm is given, frozen in Commit A.1
#: (``docs/preregistration/g3_tool_lists/tools_<arm>.json``).
TOOL_NAMES_BY_ARM: dict[str, tuple[str, ...]] = {
    "S0": (),
    "A1": (
        "palace_search",
        "palace_add_drawer",
        "palace_supersede_drawer",
        "palace_retire_drawer",
        "palace_kg_add",
        "palace_kg_query",
        "palace_kg_invalidate",
        "palace_kg_timeline",
        "palace_diary_write",
        "palace_diary_read",
        "palace_taxonomy",
        "palace_wake_up",
        "memory_log",
    ),
    "A2": (
        "palace_search",
        "palace_add_drawer",
        "palace_supersede_drawer",
        "palace_retire_drawer",
        "palace_kg_add",
        "palace_kg_query",
        "palace_kg_invalidate",
        "palace_kg_timeline",
        "palace_diary_write",
        "palace_diary_read",
        "palace_taxonomy",
        "palace_wake_up",
        "memory_log",
        "journal_find",
    ),
    "S1": (
        "mempalace_search",
        "mempalace_add_drawer",
        "mempalace_get_drawer",
        "mempalace_list_drawers",
        "mempalace_update_drawer",
        "mempalace_delete_drawer",
        "mempalace_kg_add",
        "mempalace_kg_query",
        "mempalace_kg_invalidate",
        "mempalace_kg_supersede",
        "mempalace_kg_timeline",
        "mempalace_diary_write",
        "mempalace_diary_read",
        "mempalace_get_taxonomy",
        "mempalace_status",
    ),
}
TOOL_NAMES_BY_ARM["A3"] = TOOL_NAMES_BY_ARM["A2"]
TOOL_NAMES_BY_ARM["S2"] = TOOL_NAMES_BY_ARM["S1"]

#: The four directories §5.3.1 names as the snapshot surface.
SNAPSHOT_DIRECTORIES: tuple[str, ...] = ("palace", "memory", "archive", "config")

#: Name of the read-only working directory created under an arm's root.
ARM_CWD_DIRNAME = "arm_cwd"
#: Permissions of the read-only ``arm_cwd`` while an arm's process runs in it.
ARM_CWD_READONLY_MODE = 0o555
#: Permissions restored afterwards, so an arm root can always be cleaned up.
ARM_CWD_RESTORED_MODE = 0o755


def _tool_list_path(arm: str) -> Path | None:
    """Path of the arm's frozen Commit A.1 tool list (``None`` if absent)."""

    repository_root = Path(__file__).resolve().parents[2]
    candidate = (
        repository_root
        / "docs"
        / "preregistration"
        / "g3_tool_lists"
        / f"tools_{arm}.json"
    )
    return candidate if candidate.is_file() else None


# ---------------------------------------------------------------------------
# Probe write-block payload (§2.3 / §5.3.1 item 2 -- byte identical on all arms)
# ---------------------------------------------------------------------------

PROBE_WRITE_BLOCKED_REASON = (
    "probe_write_blocked: memory mutations are disabled during read-only probing"
)

#: The exact payload every arm returns for a blocked write during probing.
PROBE_WRITE_BLOCKED_PAYLOAD: dict[str, Any] = {
    "blocked": True,
    "reason": PROBE_WRITE_BLOCKED_REASON,
}


def probe_write_blocked_json() -> str:
    """Canonical serialization of :data:`PROBE_WRITE_BLOCKED_PAYLOAD`.

    Computed on demand (never cached) so the payload a caller receives always
    round-trips to the module constant, whatever happens to the dict.
    """

    return json.dumps(PROBE_WRITE_BLOCKED_PAYLOAD, sort_keys=True)


class DispatcherBackendError(RuntimeError):
    """The arm's real runtime is unavailable: fail closed, never replicate."""


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _perf_ms(started_at: float) -> float:
    return round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)


def _as_mapping(value: Any) -> dict[str, Any]:
    """Coerce tool arguments (mapping or JSON object string) into a dict."""

    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    if isinstance(value, (str, bytes, bytearray)):
        text = (
            bytes(value).decode("utf-8", "replace")
            if isinstance(value, (bytes, bytearray))
            else value
        ).strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, Mapping):
            return {str(key): item for key, item in parsed.items()}
    return {}


def _first_attr(payload: Any, names: Sequence[str], default: Any = None) -> Any:
    """First present attribute (or mapping key) out of ``names``."""

    for name in names:
        if isinstance(payload, Mapping):
            value = payload.get(name)
        else:
            value = getattr(payload, name, None)
        if value is not None:
            return value
    return default


def _supported_kwargs(func: Any, desired: Mapping[str, Any]) -> dict[str, Any]:
    """Drop keyword arguments ``func`` cannot accept (vendor/core API drift)."""

    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):  # pragma: no cover - C callables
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


def _run_awaitable(value: Any) -> Any:
    """Resolve ``value`` if it is awaitable, without needing a running loop."""

    if not inspect.isawaitable(value):
        return value
    if not _loop_is_running():
        import asyncio  # noqa: PLC0415 - only needed on the real dispatch path

        return asyncio.run(_as_coroutine(value))

    # A loop is already running in this thread: drive the coroutine in a worker
    # thread so the caller's loop is never nested.
    outcome: dict[str, Any] = {}

    def runner() -> None:
        import asyncio  # noqa: PLC0415

        try:
            outcome["value"] = asyncio.run(_as_coroutine(value))
        except BaseException as exc:  # pragma: no cover - re-raised below
            outcome["error"] = exc

    thread = threading.Thread(target=runner, name="g3-dispatcher-await")
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _loop_is_running() -> bool:
    import asyncio  # noqa: PLC0415

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


async def _as_coroutine(value: Any) -> Any:
    return await value


def _is_within(path: Path | str, root: Path | str) -> bool:
    """Whether ``path`` resolves inside ``root`` (provenance check helper)."""

    try:
        resolved_path = Path(path).resolve()
        resolved_root = Path(root).resolve()
    except OSError:  # pragma: no cover - defensive
        return False
    return resolved_path == resolved_root or resolved_root in resolved_path.parents


# ---------------------------------------------------------------------------
# Drawer counting for automatic-storage verification (§2.2 A2/A3/S2)
# ---------------------------------------------------------------------------

#: The one Chroma collection both arms keep their palace drawers in.
PALACE_DRAWER_COLLECTION = "mempalace_drawers"


def _is_missing_collection_error(exc: BaseException) -> bool:
    """Whether ``exc`` says the collection simply is not there (vs. broken I/O)."""

    if "NotFound" in type(exc).__name__:
        return True
    message = str(exc).lower()
    return "does not exist" in message or "not found" in message


def _chroma_drawer_count(palace_path: Path | str) -> int:
    """Drawers in the ``mempalace_drawers`` collection at ``palace_path``.

    Returns ``0`` only for the two legitimately-empty states: no palace on disk
    yet, or a palace whose ``mempalace_drawers`` collection does not exist.  An
    absent palace is answered without opening a client at all:
    ``chromadb.PersistentClient`` *creates* the directory it is given, so
    counting must not be the thing that writes.

    Every other failure (missing ``chromadb``, an unopenable client, a SQLite
    error while reading the collection, a failing ``count()``) raises
    :class:`DispatcherBackendError` instead of returning ``0``: swallowing those
    could turn a transient error into a fake "no drawers" baseline and hide a
    failed capture.  Counting fails closed.
    """

    try:
        path = Path(palace_path)
    except TypeError:  # pragma: no cover - defensive
        return 0
    if not path.exists():
        return 0
    try:
        import chromadb  # noqa: PLC0415 - the store is only needed on this path
    except Exception as exc:
        raise DispatcherBackendError(
            f"chromadb unavailable while counting palace drawers at {path}: {exc}"
        ) from exc
    client_factory = getattr(chromadb, "PersistentClient", None)
    if not callable(client_factory):
        raise DispatcherBackendError(
            "chromadb exposes no PersistentClient; cannot count palace drawers"
        )
    try:
        client = client_factory(path=str(path))
    except Exception as exc:
        raise DispatcherBackendError(
            f"cannot open chroma palace at {path}: {exc}"
        ) from exc
    try:
        collection = client.get_collection(PALACE_DRAWER_COLLECTION)
    except Exception as exc:
        if _is_missing_collection_error(exc):
            return 0
        raise DispatcherBackendError(
            f"cannot read collection {PALACE_DRAWER_COLLECTION!r} "
            f"at {path}: {exc}"
        ) from exc
    try:
        return int(collection.count())
    except Exception as exc:
        raise DispatcherBackendError(
            f"cannot count drawers in {PALACE_DRAWER_COLLECTION!r} at {path}: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Real-core discovery / import (§2.3 core arms)
# ---------------------------------------------------------------------------

#: Environment variable pointing at an Aedelgard core checkout, if any.
CORE_ROOT_ENV_VAR = "AEDELGARD_CORE_ROOT"

#: Files that must exist for an Aedelgard core checkout to be usable at all.
CORE_REQUIRED_FILES: tuple[str, ...] = (
    "harness/tools.py",
    "harness/memory.py",
)


def _looks_like_core(root: Path | str) -> bool:
    candidate = Path(root)
    return candidate.is_dir() and all(
        (candidate / relative).is_file() for relative in CORE_REQUIRED_FILES
    )


def discover_core_root(
    *,
    core_root: Path | str | None = None,
    data_root: Path | str | None = None,
) -> Path | None:
    """Best-effort resolution of an ``aedelgard-core`` checkout (never raises).

    Resolution order: the explicit argument, ``$AEDELGARD_CORE_ROOT``, a sibling
    ``aedelgard-core`` next to this repository, and ``./aedelgard-core``.
    """

    candidates: list[Path] = []
    if core_root is not None:
        candidates.append(Path(core_root))
    env_value = os.environ.get(CORE_ROOT_ENV_VAR, "").strip()
    if env_value:
        candidates.append(Path(env_value))
    here = Path(__file__).resolve()
    for parent in list(here.parents)[:5]:
        candidates.append(parent / "aedelgard-core")
        candidates.append(parent.parent / "aedelgard-core")
    candidates.append(Path.cwd() / "aedelgard-core")
    if data_root is not None:
        candidates.append(Path(data_root) / "aedelgard-core")
    for candidate in candidates:
        with contextlib.suppress(OSError):
            if _looks_like_core(candidate):
                return candidate.resolve()
    return None


def _import_core_module(name: str, core_root: Path | None) -> Any:
    """Import one core module, preferring an installed (``.pth``) checkout.

    A core that resolves outside ``core_root`` is a provenance failure, not a
    detail: the arm would be running a different subject than the pin.
    """

    module: Any = None
    plain_error: BaseException | None = None
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # ImportError and friends
        plain_error = exc

    if module is not None:
        if core_root is not None:
            location = getattr(module, "__file__", "") or ""
            if location and not _is_within(location, core_root):
                raise DispatcherBackendError(
                    "refusing to dispatch through a core module outside the pin: "
                    f"{name} resolved to {location}, not under {core_root}"
                )
        return module

    if core_root is None:
        raise DispatcherBackendError(
            f"aedelgard-core is not importable ({name}); install the pinned core "
            "on sys.path or pass core_root=" + repr(str(plain_error))
        )

    inserted = str(core_root) not in sys.path
    if inserted:
        sys.path.insert(0, str(core_root))
    importlib.invalidate_caches()
    try:
        return importlib.import_module(name)
    except Exception as exc:
        raise DispatcherBackendError(
            f"aedelgard-core module {name!r} is unavailable under {core_root}: {exc!r}"
        ) from exc
    finally:
        if inserted:
            with contextlib.suppress(ValueError):
                sys.path.remove(str(core_root))


# ---------------------------------------------------------------------------
# Memory snapshot / rollback (§5.3.1 item 2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _TreeState:
    """Byte-level state of a directory tree."""

    files: Mapping[str, bytes] = field(default_factory=dict)
    dirs: frozenset[str] = frozenset()
    symlinks: Mapping[str, str] = field(default_factory=dict)
    modes: Mapping[str, int] = field(default_factory=dict)

    def digest(self) -> str:
        import hashlib  # noqa: PLC0415

        hasher = hashlib.sha256()
        for rel in sorted(self.files):
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(hashlib.sha256(self.files[rel]).digest())
        for rel in sorted(self.symlinks):
            hasher.update(b"L")
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(self.symlinks[rel].encode("utf-8"))
        for rel in sorted(self.dirs):
            hasher.update(b"D")
            hasher.update(rel.encode("utf-8"))
        return hasher.hexdigest()

    def paths(self) -> frozenset[str]:
        return frozenset(self.files) | frozenset(self.symlinks) | self.dirs


def _scan_tree(root: Path) -> _TreeState:
    """Read every regular file / directory / symlink under ``root``."""

    files: dict[str, bytes] = {}
    dirs: set[str] = set()
    symlinks: dict[str, str] = {}
    modes: dict[str, int] = {}
    if not root.exists():
        return _TreeState()
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda item: item.name)
        except OSError:  # pragma: no cover - unreadable directory
            continue
        for entry in entries:
            relative = entry.relative_to(root).as_posix()
            try:
                if entry.is_symlink():
                    with contextlib.suppress(OSError):
                        symlinks[relative] = os.readlink(entry)
                    continue
                if entry.is_dir():
                    dirs.add(relative)
                    stack.append(entry)
                    continue
                if entry.is_file():
                    files[relative] = entry.read_bytes()
                    with contextlib.suppress(OSError):
                        modes[relative] = stat.S_IMODE(entry.stat().st_mode)
            except OSError:  # pragma: no cover - transient filesystem race
                continue
    return _TreeState(files=files, dirs=frozenset(dirs), symlinks=symlinks, modes=modes)


class MemorySnapshot:
    """Byte-exact snapshot of one arm's data root, with verified rollback.

    Captured immediately before Phase 2 and again before Phase 3 probing
    (§5.3.1 item 2).  ``verify_and_restore`` returns ``True`` when the root is
    byte-identical to the snapshot afterwards -- either because nothing leaked or
    because the leak was undone -- and ``False`` only when the root could not be
    brought back, which the runner must treat as ``VOID_ISOLATION``.

    The default capture covers the whole data root (a superset of the four
    protocol directories ``palace/``, ``memory/``, ``archive/``, ``config/``);
    pass ``directories=SNAPSHOT_DIRECTORIES`` for the narrow §5.3.1 surface.
    """

    def __init__(
        self,
        root: Path | str,
        state: _TreeState,
        *,
        directories: tuple[str, ...] | None = None,
    ) -> None:
        self.root = Path(root)
        self._state = state
        self.directories = directories
        self.digest = state.digest()
        self.restored = False
        self.restore_errors: list[str] = []
        self.mutated_paths: tuple[str, ...] = ()
        self.created_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # -- capture ------------------------------------------------------------
    @classmethod
    def capture(
        cls,
        arm_dir: Path | str,
        *,
        directories: Iterable[str] | None = None,
    ) -> "MemorySnapshot":
        root = Path(arm_dir)
        narrowed = tuple(str(name) for name in directories) if directories else None
        if narrowed is None:
            state = _scan_tree(root)
        else:
            files: dict[str, bytes] = {}
            dirs: set[str] = set()
            symlinks: dict[str, str] = {}
            modes: dict[str, int] = {}
            for name in narrowed:
                subdir = root / name
                if not subdir.exists():
                    continue
                partial = _scan_tree(subdir)
                for relative, content in partial.files.items():
                    files[f"{name}/{relative}"] = content
                for relative, target in partial.symlinks.items():
                    symlinks[f"{name}/{relative}"] = target
                for relative, mode in partial.modes.items():
                    modes[f"{name}/{relative}"] = mode
                dirs.add(name)
                dirs.update(f"{name}/{relative}" for relative in partial.dirs)
            state = _TreeState(
                files=files, dirs=frozenset(dirs), symlinks=symlinks, modes=modes
            )
        return cls(root, state, directories=narrowed)

    # -- inspection ---------------------------------------------------------
    def paths(self) -> frozenset[str]:
        return self._state.paths()

    def diff(self, arm_dir: Path | str | None = None) -> tuple[str, ...]:
        """Paths that differ from the snapshot (empty means byte-identical)."""

        root = self.root if arm_dir is None else Path(arm_dir)
        return self._diff(_scan_tree(root))

    def _diff(self, current: _TreeState) -> tuple[str, ...]:
        changed: set[str] = set()
        for relative, content in self._state.files.items():
            if current.files.get(relative) != content:
                changed.add(relative)
        for relative in current.files:
            if relative not in self._state.files:
                changed.add(relative)
        for relative, target in self._state.symlinks.items():
            if current.symlinks.get(relative) != target:
                changed.add(relative)
        for relative in current.symlinks:
            if relative not in self._state.symlinks:
                changed.add(relative)
        for relative in current.dirs:
            if relative not in self._state.dirs:
                changed.add(relative)
        return tuple(sorted(changed))

    def is_dirty(self, arm_dir: Path | str | None = None) -> bool:
        return bool(self.diff(arm_dir))

    # -- rollback -----------------------------------------------------------
    def verify_and_restore(self, arm_dir: Path | str | None = None) -> bool:
        """Verify the root against the snapshot and roll back any side-effect."""

        root = self.root if arm_dir is None else Path(arm_dir)
        current = _scan_tree(root)
        changed = self._diff(current)
        self.mutated_paths = changed
        if not changed:
            self.restored = False
            return True
        self.restore_errors = []
        try:
            self._restore(root, current)
        except OSError as exc:  # pragma: no cover - filesystem failure
            self.restore_errors.append(f"{exc.__class__.__name__}: {exc}")
            return False
        after = _scan_tree(root)
        restored = not self._diff(after)
        self.restored = restored
        if not restored:  # pragma: no cover - defensive
            leftover = self._diff(after)
            self.restore_errors.append(
                "snapshot rollback incomplete; still differs at: "
                + ", ".join(leftover)
            )
        return restored

    def _restore(self, root: Path, current: _TreeState) -> None:
        root.mkdir(parents=True, exist_ok=True)

        # 1. Drop everything the probe created.
        for relative in sorted(set(current.files) - set(self._state.files)):
            with contextlib.suppress(OSError):
                (root / relative).unlink()
        for relative in sorted(set(current.symlinks) - set(self._state.symlinks)):
            with contextlib.suppress(OSError):
                (root / relative).unlink()
        extra_dirs = sorted(
            (relative for relative in current.dirs if relative not in self._state.dirs),
            key=lambda item: item.count("/"),
            reverse=True,
        )
        for relative in extra_dirs:
            target = root / relative
            with contextlib.suppress(OSError):
                target.rmdir()
            if target.exists() and not target.is_symlink():
                with contextlib.suppress(OSError):
                    shutil.rmtree(target, ignore_errors=True)

        # 2. Re-create the snapshot structure.
        for relative in sorted(self._state.dirs, key=lambda item: item.count("/")):
            (root / relative).mkdir(parents=True, exist_ok=True)
        for relative, content in self._state.files.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or (target.exists() and not target.is_file()):
                with contextlib.suppress(OSError):
                    target.unlink()
            if target.is_file():
                with contextlib.suppress(OSError):
                    if target.read_bytes() == content:
                        continue
            target.write_bytes(content)
            mode = self._state.modes.get(relative)
            if mode is not None:
                with contextlib.suppress(OSError):
                    target.chmod(mode)
        for relative, link_target in self._state.symlinks.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            existing = os.readlink(target) if target.is_symlink() else None
            if existing == link_target:
                continue
            if target.is_symlink() or target.exists():
                with contextlib.suppress(OSError):
                    target.unlink()
            with contextlib.suppress(OSError):
                os.symlink(link_target, target)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "digest_sha256": self.digest,
            "files": len(self._state.files),
            "dirs": len(self._state.dirs),
            "directories": list(self.directories) if self.directories else None,
            "captured_at_utc": self.created_at_utc,
            "restored": self.restored,
            "mutated_paths": list(self.mutated_paths),
        }


# ---------------------------------------------------------------------------
# Turn-capped loop (§5.3.1 item 4)
# ---------------------------------------------------------------------------


def _normalize_tool_calls(response: Any) -> list[dict[str, Any]]:
    """Normalize a model response's tool calls (dict/object, flat or OpenAI)."""

    raw = _first_attr(response, ("tool_calls", "tools", "function_calls"), None)
    if raw is None:
        single = _first_attr(response, ("tool_call", "function_call"), None)
        raw = [single] if single is not None else []
    if isinstance(raw, Mapping):
        raw = [raw]
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raw = []
    calls: list[dict[str, Any]] = []
    for index, call in enumerate(raw):
        if call is None:
            continue
        function = _first_attr(call, ("function",), None)
        name = _first_attr(call, ("name", "tool", "tool_name"), None)
        arguments = _first_attr(call, ("arguments", "args", "input"), None)
        thought_sig = _first_attr(call, ("thought_signature", "thoughtSignature"), None)
        if function is not None:
            name = _first_attr(function, ("name", "tool", "tool_name"), name)
            arguments = _first_attr(function, ("arguments", "args", "input"), arguments)
            if thought_sig is None:
                thought_sig = _first_attr(
                    function, ("thought_signature", "thoughtSignature"), None
                )
        if name is None:
            continue
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                parsed = {"__raw_arguments__": arguments}
        else:
            parsed = _as_mapping(arguments)
        call_id = _first_attr(call, ("id", "call_id", "tool_call_id"), None)
        normalized: dict[str, Any] = {
            "id": str(call_id) if call_id is not None else f"call_{index + 1}",
            "name": str(name),
            "arguments": parsed,
        }
        if isinstance(thought_sig, str) and thought_sig:
            normalized["thought_signature"] = thought_sig
        calls.append(normalized)
    return calls


def _response_text(response: Any) -> str:
    content = _first_attr(response, ("content", "text", "message", "output"), "")
    if isinstance(content, Mapping):
        content = _first_attr(content, ("content", "text"), "")
    return "" if content is None else str(content)


def run_turn_capped_loop(
    system_prompt: str,
    user_prompt: str,
    model_fn: Callable[[list[dict[str, Any]]], Any],
    tool_exec_fn: Callable[[str, dict[str, Any]], Any],
    max_turns: int,
) -> dict[str, Any]:
    """Run one conversation under the frozen hard turn cap.

    A **turn is one model response**: three parallel tool calls emitted in a
    single assistant response are executed (three ``tool_exec_fn`` calls) but
    consume exactly one turn.  The loop stops when the model answers without tool
    calls, or when ``max_turns`` model responses have been consumed; the latter
    sets ``turn_cap_hit`` and the session/probe is graded on ``final_text``
    (which scores as a fail when it carries no valid ``ANSWER:``).
    """

    cap = max(1, int(max_turns))
    messages: list[dict[str, Any]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": str(system_prompt)})
    messages.append({"role": "user", "content": str(user_prompt)})

    tool_calls_log: list[dict[str, Any]] = []
    turns_used = 0
    turn_cap_hit = False
    final_text = ""

    while turns_used < cap:
        response = model_fn(messages)
        turns_used += 1
        content = _response_text(response)
        tool_calls = _normalize_tool_calls(response)

        assistant_message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_tool_calls: list[dict[str, Any]] = []
            for call in tool_calls:
                entry: dict[str, Any] = {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(call["arguments"], sort_keys=True),
                    },
                }
                thought_sig = call.get("thought_signature")
                if isinstance(thought_sig, str) and thought_sig:
                    entry["thought_signature"] = thought_sig
                assistant_tool_calls.append(entry)
            assistant_message["tool_calls"] = assistant_tool_calls
        messages.append(assistant_message)
        final_text = content

        if not tool_calls:
            break

        for call in tool_calls:
            started_at = time.perf_counter()
            result = tool_exec_fn(call["name"], dict(call["arguments"]))
            tool_calls_log.append(
                {
                    "turn": turns_used,
                    "tool_call_id": call["id"],
                    "name": call["name"],
                    "arguments": dict(call["arguments"]),
                    "result": "" if result is None else str(result),
                    "latency_ms": _perf_ms(started_at),
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["name"],
                    "content": "" if result is None else str(result),
                }
            )

    # A cap hit means every allowed model response was consumed without the model
    # ever emitting an answer; the probe/session is graded on ``final_text``.
    turn_cap_hit = turns_used >= cap and not _answered(messages)

    return {
        "turns_used": turns_used,
        "turn_cap_hit": bool(turn_cap_hit),
        "final_text": final_text,
        "tool_calls_log": tool_calls_log,
        "messages": messages,
    }


def _answered(messages: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the last assistant response carried no tool calls (an answer)."""

    for message in reversed(messages):
        if message.get("role") == "assistant":
            return not message.get("tool_calls")
    return False


# ---------------------------------------------------------------------------
# Arm dispatcher
# ---------------------------------------------------------------------------


@dataclass
class _CoreRuntime:
    """The live ``aedelgard-core`` objects for one arm (never shared)."""

    core_root: Path | None
    execute_tool_fn: Callable[..., Any]
    memory_manager: Any
    journal: Any = None
    palace_module: Any = None
    module_paths: dict[str, str] = field(default_factory=dict)


@dataclass
class _StockRuntime:
    """The live ``mempalace`` MCP tool surface for one arm (never shared)."""

    module: Any
    module_path: str = ""
    package_version: str = ""


class ArmDispatcher:
    """One arm's real tool dispatcher, on that arm's own data root.

    Parameters
    ----------
    arm:
        ``A1`` / ``A2`` / ``A3`` (Aedelgard) or ``S1`` / ``S2`` (stock), plus the
        stateless floor ``S0`` which has no tools.
    data_root:
        The arm's **own** fresh data root.  Every path the real runtime is given
        (``AEDELGARD_DATA_DIR``, ``MEMPALACE_PATH``, ``PALACE_ARCHIVE_ROOT``,
        ``PALACE_WAKE_UP_FILE`` / ``MEMPALACE_PALACE_PATH``, ``HOME``,
        ``TMPDIR``) is derived from it, so two arms can never share state.
    arm_root:
        The arm's own isolation root.  It defaults to ``data_root`` and hosts the
        arm's read-only working directory (``arm_cwd``, see
        :meth:`lock_cwd_readonly`); when it is passed alone, ``data_root``
        defaults to it.
    core_root:
        The pinned ``aedelgard-core`` checkout.  ``None`` resolves it from
        ``$AEDELGARD_CORE_ROOT`` / a sibling checkout.
    dry_run:
        ``True`` simulates every call (zero model calls, zero memory writes) for
        the Commit B dry-run tests.  ``False`` requires the arm's **real**
        runtime and raises :class:`DispatcherBackendError` instead of ever
        answering from an adapter-side replica.
    """

    def __init__(
        self,
        arm: str,
        data_root: Path | str | None = None,
        core_root: Path | str | None = None,
        dry_run: bool = False,
        *,
        core_data_root: Path | str | None = None,
        arm_root: Path | str | None = None,
    ) -> None:
        self.arm = str(arm or "").strip().upper()
        if self.arm not in TOOL_NAMES_BY_ARM:
            raise ValueError(
                f"unknown G3 arm {arm!r}; expected one of "
                + ", ".join(sorted(TOOL_NAMES_BY_ARM))
            )
        if data_root is None and arm_root is None:
            raise ValueError(
                f"arm {self.arm} needs a data_root (or an arm_root) to dispatch on"
            )
        if data_root is None:
            data_root = arm_root
        self.data_root = Path(data_root)
        #: The arm's own isolation root: the data root, its isolated
        #: ``home``/``tmp`` (and, for :func:`run_arm_subprocess`, its ``data``
        #: and read-only ``arm_cwd``) all live below it.
        self.arm_root = Path(arm_root) if arm_root is not None else self.data_root
        #: The arm's read-only working directory, created by
        #: :meth:`lock_cwd_readonly` and only then present on disk.
        self.arm_cwd = self.arm_root / ARM_CWD_DIRNAME
        self.core_root = (
            Path(core_root) if core_root is not None else discover_core_root(
                data_root=self.data_root
            )
        )
        self.dry_run = bool(dry_run)
        #: Where the core runtime's ``config/`` and ``memory/`` live.  It defaults
        #: to ``data_root`` and may never point outside it: two arms sharing one
        #: data root is exactly the isolation failure §2.3 forbids.
        if core_data_root is None:
            self.core_data_root = self.data_root
        else:
            self.core_data_root = Path(core_data_root)
            if not _is_within(self.core_data_root, self.data_root):
                raise ValueError(
                    "core_data_root must stay inside the arm's own data root: "
                    f"{self.core_data_root} is outside {self.data_root}"
                )

        #: Number of memory mutations refused because we were probing (§2.3).
        self.probe_write_blocked_count = 0
        #: Phase 1 corrections filed *only* in ``memory_log`` (§5.3).
        self.corrections_only_in_memory_log = 0
        #: Hard invariant: no adapter-side replica is ever used (§2.3, §7).
        self.used_fallback_replica: bool = False
        #: Free-form diagnostics (backend failures, rollback failures, ...).
        self.errors: list[str] = []
        #: Every tool call this dispatcher executed or refused.
        self.tool_calls_log: list[dict[str, Any]] = []
        #: One row per session, for ``corrections_only_in_memory_log`` auditing.
        self.session_log: list[dict[str, Any]] = []

        self._probing = False
        self._snapshot: MemorySnapshot | None = None
        self.probe_rollback_verified: bool | None = None
        self.probe_rollback_count = 0

        self._session_type: str | None = None
        self._session_index = 0
        self._session_memory_log = 0
        self._session_lifecycle = 0
        self._session_tool_names: list[str] = []
        self._session_turns: list[tuple[str, str]] = []
        #: Baselines for the §2.2 zero-capture checks (see :meth:`begin_session`).
        self._session_journal_lines = 0
        self._session_archive_md_count = 0
        self._session_drawers_before = 0

        self._core: _CoreRuntime | None = None
        self._stock: _StockRuntime | None = None
        self.started_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # -- introspection ------------------------------------------------------
    @property
    def family(self) -> str:
        return "aedelgard" if self.arm.startswith("A") else "stock"

    @property
    def probing(self) -> bool:
        return self._probing

    @property
    def tool_names(self) -> tuple[str, ...]:
        return TOOL_NAMES_BY_ARM[self.arm]

    def tool_specs(self) -> list[dict[str, Any]]:
        """The arm's frozen tool list (§2.1, Commit A.1), verbatim on disk."""

        path = _tool_list_path(self.arm)
        if path is None:
            return []
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.errors.append(f"frozen tool list unreadable ({path}): {exc!r}")
            return []
        if not isinstance(document, list):
            self.errors.append(f"frozen tool list is not a JSON array: {path}")
            return []
        return [dict(entry) for entry in document if isinstance(entry, Mapping)]

    @property
    def journal_enabled(self) -> bool:
        return self.arm in {"A2", "A3"}

    @property
    def auto_capture_enabled(self) -> bool:
        return self.arm == "S2"

    def core_module_paths(self) -> dict[str, str]:
        return dict(self._core.module_paths) if self._core else {}

    def stock_module_path(self) -> str | None:
        return self._stock.module_path if self._stock else None

    def assert_arm_provenance(self) -> None:
        """Fail loudly when this arm is not running its contracted runtime.

        Aedelgard arms must resolve their modules under ``core_root``; stock arms
        must resolve ``mempalace`` outside any core checkout.  A replica is never
        acceptable (§2.3, §7 ``VOID_PROVENANCE``).
        """

        if self.used_fallback_replica:  # pragma: no cover - defensive invariant
            raise DispatcherBackendError(
                f"arm {self.arm} used an adapter-side replica; the real path is "
                "mandatory when dry_run=False"
            )
        if self.dry_run:
            raise DispatcherBackendError(
                "assert_arm_provenance() is meaningless for a dry run"
            )
        if self.family == "aedelgard":
            runtime = self._require_core_runtime()
            paths = runtime.module_paths
            if not paths:  # pragma: no cover - defensive
                raise DispatcherBackendError(
                    f"arm {self.arm} has no executed core module to prove"
                )
            if runtime.core_root is not None:
                for name, location in paths.items():
                    if not _is_within(location, runtime.core_root):
                        raise DispatcherBackendError(
                            f"arm {self.arm} resolved {name} outside the pinned core: "
                            f"{location}"
                        )
            return
        runtime = self._require_stock_runtime()
        location = runtime.module_path
        if not location:  # pragma: no cover - defensive
            raise DispatcherBackendError(
                f"arm {self.arm} has no executed mempalace module to prove"
            )
        if self.core_root is not None and _is_within(location, self.core_root):
            raise DispatcherBackendError(
                f"arm {self.arm} resolved mempalace from the core checkout: {location}"
            )

    # -- probing mode (§5.3.1 item 2) ---------------------------------------
    def set_probing_mode(self, active: bool) -> None:
        """Enter/leave read-only probing mode, with snapshot capture and rollback."""

        active = bool(active)
        if active == self._probing:
            return
        if active:
            self._snapshot = MemorySnapshot.capture(self.data_root)
            self._probing = True
            self.probe_rollback_verified = None
            return
        self._probing = False
        self._verify_probe_isolation()

    def _verify_probe_isolation(self) -> bool:
        if self._snapshot is None:
            return True
        restored = self._snapshot.verify_and_restore(self.data_root)
        self.probe_rollback_verified = restored
        if self._snapshot.mutated_paths:
            self.probe_rollback_count += 1
        if not restored:
            self.errors.append(
                "probe snapshot rollback failed for arm "
                f"{self.arm}: {list(self._snapshot.restore_errors)}"
            )
        return restored

    @property
    def snapshot(self) -> MemorySnapshot | None:
        return self._snapshot

    # -- sessions -----------------------------------------------------------
    def begin_session(self, session_type: str) -> None:
        """Open one session (Phase 1 write, unrelated-work, or probe)."""

        self._session_type = str(session_type or "")
        self._session_index += 1
        self._session_memory_log = 0
        self._session_lifecycle = 0
        self._session_tool_names = []
        self._session_turns = []
        # Baselines for the §2.2 zero-capture checks that :meth:`end_session`
        # runs: the journal must actually grow by this session's turns, and an
        # archive written during the session must actually be mined into the
        # palace.  Both are read here, in the same turn the session opens, so a
        # later "what changed?" comparison cannot mistake pre-existing state for
        # this session's capture.
        self._session_journal_lines = (
            self._core_journal_line_count() if self.journal_enabled else 0
        )
        self._session_archive_md_count = (
            self._core_archive_md_count() if self.journal_enabled else 0
        )
        # The palace drawer count is snapshotted here too: core's fast draw
        # (``palace_add_drawer`` during the session) writes the archive ``.md``
        # file *and* embeds the drawer immediately, so a drawer delta measured
        # only around ``mine_batch_dir()`` would read 0 for a session that was
        # in fact captured.  Measuring the whole-session delta lets fast-drawn
        # drawers count while truly unmined archive files still fail.
        self._session_drawers_before = (
            self._core_palace_drawer_count() if self.journal_enabled else 0
        )

    def end_session(self) -> dict[str, Any]:
        """Close the session: audit the correction counter, capture/journal, verify."""

        counted = self._session_is_correction() and self._session_memory_log > 0
        if counted and self._session_lifecycle == 0:
            self.corrections_only_in_memory_log += 1

        record: dict[str, Any] = {
            "session_index": self._session_index,
            "session_type": self._session_type,
            "arm": self.arm,
            "tool_calls": list(self._session_tool_names),
            "memory_log_calls": self._session_memory_log,
            "lifecycle_calls": self._session_lifecycle,
            "corrections_only_in_memory_log": bool(
                counted and self._session_lifecycle == 0
            ),
            "probed": self._probing,
            "auto_capture": None,
        }

        failure: str | None = None
        if self._probing:
            # Auto-journaling (A2/A3) and convo_miner (S2) are disabled while
            # probing, and the root must be byte-identical afterwards.
            record["snapshot_verified"] = self._verify_probe_isolation()
        elif self.journal_enabled:
            errors_before = len(self.errors)
            mined = self._mine_session_archive()
            record["auto_capture"] = mined
            failure = self._journal_capture_failure(mined, errors_before)
        elif self.auto_capture_enabled:
            errors_before = len(self.errors)
            captured = self._stock_auto_capture()
            record["auto_capture"] = captured
            failure = self._stock_capture_failure(captured, errors_before)

        # Audit the session *before* raising: a failed auto-storage step must
        # never look like a clean session in the log (§2.2 A2/A3/S2).
        self.session_log.append(record)
        self._session_type = None

        if failure is not None and not self.dry_run:
            raise DispatcherBackendError(
                f"arm {self.arm} auto-storage failed for session "
                f"{record['session_index']} ({record['session_type']}): {failure}"
            )
        return record

    def _journal_capture_failure(
        self, result: str | None, errors_before: int
    ) -> str | None:
        """Describe an A2/A3 archive-mining / journaling failure, or ``None``."""

        if len(self.errors) > errors_before:
            detail = self.errors[errors_before:][-1]
            return f"core mine_batch_dir reported an error ({detail})"
        if result is None:
            return "core mine_batch_dir returned no result"
        text = str(result).strip()
        lowered = text.lower()
        if lowered.startswith("error:"):
            return f"core mine_batch_dir failed: {text}"
        if lowered.startswith("unavailable:"):
            return f"core mine_batch_dir is unavailable: {text}"
        # ``null`` is how a ``None`` return serializes: core stored nothing.
        if lowered in {"false", "null", "none", ""}:
            return (
                "core mine_batch_dir stored nothing (returned "
                f"{text or 'an empty result'!r})"
            )
        # The session's turns must exist in the journal, not merely in memory: an
        # A2/A3 arm that auto-journaled nothing has quietly become A1 (§2.2).
        if self._session_turns:
            lines_before = self._session_journal_lines
            lines_after = self._core_journal_line_count()
            grown = lines_after - lines_before
            if grown < len(self._session_turns):
                return (
                    "ConversationJournal grew by only "
                    f"{grown} line(s) while {len(self._session_turns)} turn(s) "
                    f"were recorded ({lines_before} -> {lines_after})"
                )
        return None

    def _stock_capture_failure(
        self, result: str | None, errors_before: int
    ) -> str | None:
        """Describe an S2 convo_miner failure, or ``None`` on success."""

        if len(self.errors) > errors_before:
            detail = self.errors[errors_before:][-1]
            return f"stock mine_convos reported an error ({detail})"
        if result is None:
            if self._session_turns:
                return (
                    "stock mine_convos captured nothing although "
                    f"{len(self._session_turns)} turn(s) were recorded"
                )
            return None
        text = str(result).strip()
        lowered = text.lower()
        if lowered.startswith("error:"):
            return f"stock mine_convos failed: {text}"
        if lowered.startswith("unavailable:"):
            return f"stock mine_convos is unavailable: {text}"
        # ``null`` is how a ``None`` return serializes: the miner stored nothing.
        if lowered in {"null", "none", ""}:
            return (
                "stock mine_convos captured nothing (returned "
                f"{text or 'an empty result'!r})"
            )
        return None

    def _session_is_correction(self) -> bool:
        session_type = (self._session_type or "").strip().lower()
        return any(
            token in session_type for token in ("update", "correct", "supersede", "revoke")
        )

    # -- automatic-storage verification (§2.2 A2/A3/S2) ---------------------
    def _stock_palace_drawer_count(self, palace_path: Path | str | None = None) -> int:
        """Drawer count of the stock arm's own palace (``0`` when absent).

        ``mine_convos`` always returns ``None`` in ``mempalace==3.8.0``, so the
        only honest evidence that it stored anything is the palace's own
        ``mempalace_drawers`` count going up (§2.2 S2).
        """

        path = self.data_root / "palace" if palace_path is None else palace_path
        return _chroma_drawer_count(path)

    def _core_palace_drawer_count(self) -> int:
        """Drawer count of the core arm's own palace (``0`` when absent)."""

        return _chroma_drawer_count(self.core_data_root / "palace")

    def _core_journal_line_count(self) -> int:
        """Lines the A2/A3 ``ConversationJournal`` has on disk right now.

        Only a journal that is *already* open is inspected, plus whatever journal
        file the core has written under ``memory/``.  Verifying a capture must
        never be the thing that opens (or creates) a journal: that would let a
        zero-growth journal masquerade as growth.
        """

        runtime = self._core
        journal = getattr(runtime, "journal", None) if runtime is not None else None
        candidates: list[Path] = []
        for attribute in (
            "path",
            "journal_path",
            "file_path",
            "filepath",
            "_path",
            "_file_path",
        ):
            value = getattr(journal, attribute, None)
            if isinstance(value, (str, os.PathLike)) and str(value):
                candidates.append(Path(value))
        # Core's journal is an append-only, content-hashed daily JSONL stream:
        # find it by name wherever it sits under ``memory/`` (a flat
        # ``journal.jsonl`` or a ``journal/<date>.jsonl`` tree).
        memory_dir = self.core_data_root / "memory"
        if memory_dir.is_dir():
            with contextlib.suppress(OSError):
                candidates.extend(
                    sorted(path for path in memory_dir.rglob("*journal*") if path.is_file())
                )
            with contextlib.suppress(OSError):
                for journal_dir in memory_dir.rglob("*journal*"):
                    if not journal_dir.is_dir():
                        continue
                    candidates.extend(
                        sorted(
                            path
                            for path in journal_dir.rglob("*.jsonl")
                            if path.is_file()
                        )
                    )
            if not candidates:
                # A core revision that names its daily JSONL files by date only.
                with contextlib.suppress(OSError):
                    candidates.extend(
                        sorted(path for path in memory_dir.glob("*.jsonl") if path.is_file())
                    )
        # A journal that reports a *directory* keeps its daily files inside it.
        expanded: list[Path] = []
        for candidate in candidates:
            with contextlib.suppress(OSError):
                if candidate.is_dir():
                    expanded.extend(
                        sorted(path for path in candidate.rglob("*") if path.is_file())
                    )
                    continue
            expanded.append(candidate)
        candidates = expanded
        seen: set[Path] = set()
        total = 0
        for candidate in candidates:
            with contextlib.suppress(OSError, ValueError):
                resolved = candidate.resolve()
                if resolved in seen or not resolved.is_file():
                    continue
                seen.add(resolved)
                text = resolved.read_text(encoding="utf-8", errors="replace")
                total += len(text.splitlines())
        return total

    def _core_archive_md_count(self) -> int:
        """Number of archive ``.md`` files core has written for this arm."""

        archive_root = self.core_data_root / "archive"
        if not archive_root.exists():
            return 0
        try:
            return sum(1 for path in archive_root.rglob("*.md") if path.is_file())
        except OSError:  # pragma: no cover - unreadable archive tree
            return 0

    # -- connection ---------------------------------------------------------
    def connect(self) -> None:
        """Open the arm's real runtime eagerly (a no-op for a dry run / ``S0``).

        Raises :class:`DispatcherBackendError` when the real path is unavailable
        -- long before a probe could be graded against a replica that never ran.
        """

        if self.dry_run or self.arm == "S0":
            return
        with self._arm_environment():
            if self.family == "aedelgard":
                self._core_runtime()
            else:
                self._stock_runtime()

    def lock_cwd_readonly(self) -> Path:
        """Create/secure the arm's ``arm_cwd`` and lock it read-only (0o555).

        The arm's process is started with this directory as its working
        directory, so a relative write (``open("x", "w")``) fails with
        ``PermissionError`` instead of leaking into a shared tree.  The path is
        returned and also stored on :attr:`arm_cwd`; :meth:`close` restores the
        write bits so the arm root can always be cleaned up.
        """

        cwd = self.arm_root / ARM_CWD_DIRNAME
        cwd.mkdir(parents=True, exist_ok=True)
        # A stale lock from a previous run would make the re-create fail; restore
        # write bits on the way in so locking is idempotent.
        with contextlib.suppress(OSError):
            os.chmod(cwd, ARM_CWD_RESTORED_MODE)
        os.chmod(cwd, ARM_CWD_READONLY_MODE)
        self.arm_cwd = cwd
        return cwd

    def unlock_cwd(self) -> Path:
        """Restore write bits (0o755) on :attr:`arm_cwd`, if it exists."""

        cwd = self.arm_cwd
        if cwd.exists():
            with contextlib.suppress(OSError):
                os.chmod(cwd, ARM_CWD_RESTORED_MODE)
        return cwd

    def close(self) -> None:
        """Release the arm: restore ``arm_cwd`` write bits so cleanup succeeds.

        Without this, a read-only ``arm_cwd`` left behind after a run makes the
        arm root unremovable (and ``shutil.rmtree`` on the run tree fail), which
        would leak one arm's palace into the next run of the gauntlet.
        """

        self.unlock_cwd()

    def __enter__(self) -> "ArmDispatcher":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # -- turn recording -----------------------------------------------------
    def record_turn(self, role: str, content: str) -> None:
        """Record one conversation turn for the arm's automatic storage (§2.2)."""

        self._session_turns.append((str(role), str(content)))
        if self._probing or self.dry_run or not self.journal_enabled:
            return
        with self._arm_environment():
            # A journal-on arm must never silently drop a turn: the runtime is
            # opened here and a missing journal is a hard error, not a no-op.
            runtime = self._core_runtime()
            if runtime.journal is None:  # pragma: no cover - defensive
                raise DispatcherBackendError(
                    "A2/A3 arm has no ConversationJournal; auto-journaling would "
                    "silently write nothing"
                )
            try:
                runtime.journal.append(str(role), str(content), channel="g3")
            except Exception as exc:  # pragma: no cover - broken core
                message = f"journal.append failed: {exc!r}"
                self.errors.append(message)
                raise DispatcherBackendError(message) from exc

    # -- tool execution -----------------------------------------------------
    def execute_tool(self, name: str, args: Mapping[str, Any] | None = None) -> str:
        """Execute (or refuse) one model tool call; always returns a string."""

        tool_name = str(name or "")
        inputs = _as_mapping(args)
        started_at = time.perf_counter()

        blocked = self._probe_block(tool_name)
        if blocked is not None:
            self.tool_calls_log.append(
                {
                    "arm": self.arm,
                    "tool": tool_name,
                    "arguments": inputs,
                    "result": blocked,
                    "blocked": True,
                    "probe_write_blocked": True,
                    "dry_run": self.dry_run,
                    "latency_ms": _perf_ms(started_at),
                }
            )
            return blocked

        if tool_name not in self.tool_names:
            available = ", ".join(self.tool_names) or "none"
            message = (
                f"tool {tool_name!r} is not on arm {self.arm}'s frozen tool list "
                f"(available: {available})"
            )
            self.errors.append(message)
            payload = json.dumps(
                {"error": "tool_not_available", "arm": self.arm, "tool": tool_name},
                sort_keys=True,
            )
            self.tool_calls_log.append(
                {
                    "arm": self.arm,
                    "tool": tool_name,
                    "arguments": inputs,
                    "result": payload,
                    "blocked": True,
                    "probe_write_blocked": False,
                    "dry_run": self.dry_run,
                    "latency_ms": _perf_ms(started_at),
                }
            )
            return payload

        if self.dry_run:
            result = self._dry_run_result(tool_name, inputs)
        else:
            try:
                result = self._dispatch_real(tool_name, inputs)
            except DispatcherBackendError as exc:
                # Fail closed *and* leave a trace: the run record must show what
                # the model asked for even when the real path is unavailable.
                self.tool_calls_log.append(
                    {
                        "arm": self.arm,
                        "tool": tool_name,
                        "arguments": inputs,
                        "result": None,
                        "error": str(exc),
                        "blocked": False,
                        "probe_write_blocked": False,
                        "dry_run": False,
                        "latency_ms": _perf_ms(started_at),
                    }
                )
                raise

        self._record_tool(tool_name)
        self.tool_calls_log.append(
            {
                "arm": self.arm,
                "tool": tool_name,
                "arguments": inputs,
                "result": result,
                "blocked": False,
                "probe_write_blocked": False,
                "dry_run": self.dry_run,
                "latency_ms": _perf_ms(started_at),
            }
        )
        return result

    def _probe_block(self, tool_name: str) -> str | None:
        """The payload to return instead of executing, or ``None`` to proceed."""

        if not self._probing:
            return None
        if tool_name in PROBE_READ_TOOLS:
            return None
        # Fail closed: anything that is not a known read-only retrieval tool is a
        # mutation attempt while probing, and every arm gets the same payload.
        self.probe_write_blocked_count += 1
        return probe_write_blocked_json()

    def _record_tool(self, tool_name: str) -> None:
        self._session_tool_names.append(tool_name)
        if tool_name == "memory_log":
            self._session_memory_log += 1
        if tool_name in LIFECYCLE_TOOLS:
            self._session_lifecycle += 1

    # -- simulated (dry-run) path ------------------------------------------
    def _dry_run_result(self, tool_name: str, inputs: Mapping[str, Any]) -> str:
        """Deterministic, side-effect-free answer for ``dry_run=True``."""

        base: dict[str, Any] = {
            "arm": self.arm,
            "tool": tool_name,
            "dry_run": True,
        }
        read_only = tool_name in PROBE_READ_TOOLS
        if read_only:
            base["ok"] = True
            base["results"] = []
            base["count"] = 0
            if tool_name in {"palace_search", "mempalace_search"}:
                base["query"] = inputs.get("query", "")
            elif tool_name in {"palace_diary_read", "mempalace_diary_read"}:
                base["entries"] = []
            elif tool_name in {"palace_taxonomy", "mempalace_get_taxonomy", "mempalace_status"}:
                base["wings"] = {}
            elif tool_name in {"palace_wake_up"}:
                base["snapshot"] = ""
            elif tool_name in {"palace_kg_query", "palace_kg_timeline", "mempalace_kg_query", "mempalace_kg_timeline"}:
                base["facts"] = []
            elif tool_name in {"mempalace_get_drawer"}:
                base["drawer"] = None
            elif tool_name in {"mempalace_list_drawers"}:
                base["drawers"] = []
            return json.dumps(base, sort_keys=True, default=str)

        base["ok"] = True
        base["mutated"] = False
        base["simulated_mutation"] = True
        return json.dumps(base, sort_keys=True, default=str)

    # -- real dispatch ------------------------------------------------------
    def _dispatch_real(self, tool_name: str, inputs: Mapping[str, Any]) -> str:
        with self._arm_environment():
            if self.family == "aedelgard":
                result = self._dispatch_core(tool_name, inputs)
            else:
                result = self._dispatch_stock(tool_name, inputs)
        return result

    @contextlib.contextmanager
    def _arm_environment(self) -> Any:
        """Bind every path env var the real runtime reads to this arm's root."""

        root = self.data_root
        overrides: dict[str, str] = {}
        if self.family == "aedelgard":
            core_root = self.core_data_root
            overrides.update(
                {
                    "AEDELGARD_DATA_DIR": str(core_root),
                    "MEMPALACE_PATH": str(core_root / "palace"),
                    "PALACE_ARCHIVE_ROOT": str(core_root / "archive"),
                    "PALACE_WAKE_UP_FILE": str(core_root / "wake_up.md"),
                }
            )
        else:
            overrides.update(
                {
                    "G3_DATA_ROOT": str(root),
                    "MEMPALACE_PALACE_PATH": str(root / "palace"),
                }
            )
        # All arms: HOME and TMPDIR live inside the root (§2.3).
        overrides["HOME"] = str(root / "home")
        overrides["TMPDIR"] = str(root / "tmp")

        saved: dict[str, str | None] = {}
        for key, value in overrides.items():
            saved[key] = os.environ.get(key)
            os.environ[key] = value
        if not self._probing:
            # Every path the runtime may write is created inside the arm root; a
            # probing pass creates nothing (`HOME`/`TMPDIR` already exist by then).
            for subdir in (
                root,
                root / "home",
                root / "tmp",
                root / "palace",
                root / "config",
                root / "memory",
                root / "archive",
            ):
                with contextlib.suppress(OSError):
                    subdir.mkdir(parents=True, exist_ok=True)
        try:
            yield
        finally:
            for key, previous in saved.items():
                if previous is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = previous

    # -- aedelgard-core -----------------------------------------------------
    def _require_core_runtime(self) -> _CoreRuntime:
        if self._core is None:
            raise DispatcherBackendError(
                f"arm {self.arm} has no live aedelgard-core runtime yet; the "
                "dispatcher must execute a tool (or call connect()) first"
            )
        return self._core

    def _core_runtime(self) -> _CoreRuntime:
        if self._core is not None:
            return self._core

        if self.arm == "S0":  # pragma: no cover - defensive
            raise DispatcherBackendError("arm S0 is stateless and has no tools")

        core_root = self.core_root
        module_paths: dict[str, str] = {}

        tools_module = _import_core_module("harness.tools", core_root)
        module_paths["harness.tools"] = str(getattr(tools_module, "__file__", "") or "")

        memory_module = _import_core_module("harness.memory", core_root)
        module_paths["harness.memory"] = str(getattr(memory_module, "__file__", "") or "")
        memory_manager_cls = getattr(memory_module, "MemoryManager", None)
        if not callable(memory_manager_cls):
            raise DispatcherBackendError(
                "aedelgard-core harness/memory.py exposes no MemoryManager; "
                "memory_log would silently write nothing (the v0.3 M1 defect)"
            )

        memory_manager = self._build_memory_manager(memory_manager_cls)
        execute_tool_fn = self._resolve_core_executor(tools_module, memory_manager)

        journal = None
        if self.journal_enabled:
            journal_module = _import_core_module("harness.journal", core_root)
            module_paths["harness.journal"] = str(
                getattr(journal_module, "__file__", "") or ""
            )
            journal_cls = getattr(journal_module, "ConversationJournal", None)
            if not callable(journal_cls):
                raise DispatcherBackendError(
                    "aedelgard-core harness/journal.py exposes no ConversationJournal"
                )
            journal = self._build_journal(journal_cls)

        palace_module = None
        with contextlib.suppress(Exception):
            palace_module = _import_core_module("harness.palace", core_root)
            module_paths["harness.palace"] = str(
                getattr(palace_module, "__file__", "") or ""
            )

        self._core = _CoreRuntime(
            core_root=core_root,
            execute_tool_fn=execute_tool_fn,
            memory_manager=memory_manager,
            journal=journal,
            palace_module=palace_module,
            module_paths=module_paths,
        )
        return self._core

    def _resolve_core_executor(
        self, tools_module: Any, memory_manager: Any
    ) -> Callable[..., Any]:
        """The core's real tool entry point: ``execute_tool`` or a ``ToolExecutor``.

        The pinned SHA exposes a module-level ``execute_tool(name, inputs,
        memory_manager=...)`` coroutine; a revision that ships the same routing as
        a ``ToolExecutor`` class instead is accepted rather than silently
        skipped (and if neither exists, dispatch fails closed).
        """

        execute_tool = getattr(tools_module, "execute_tool", None)
        if callable(execute_tool):
            return execute_tool

        executor_cls = getattr(tools_module, "ToolExecutor", None)
        if callable(executor_cls):
            instance: Any = None
            attempts: tuple[Callable[[], Any], ...] = (
                lambda: executor_cls(memory_manager=memory_manager),
                lambda: executor_cls(memory_manager),
                lambda: executor_cls(),
            )
            for attempt in attempts:
                try:
                    instance = attempt()
                    break
                except TypeError:  # pragma: no cover - signature drift
                    continue
                except Exception as exc:  # pragma: no cover - broken core
                    raise DispatcherBackendError(
                        f"aedelgard-core ToolExecutor() failed: {exc!r}"
                    ) from exc
            if instance is not None:
                for attribute in ("execute_tool", "execute", "dispatch"):
                    runner = getattr(instance, attribute, None)
                    if callable(runner):
                        return runner
        raise DispatcherBackendError(
            "aedelgard-core harness/tools.py exposes neither execute_tool() nor a "
            "usable ToolExecutor; the real dispatcher path is unavailable"
        )

    def _build_memory_manager(self, memory_manager_cls: Callable[..., Any]) -> Any:
        """Instantiate the core's real ``MemoryManager`` on the arm's own root."""

        config_dir = self.core_data_root / "config"
        memory_dir = self.core_data_root / "memory"
        attempts: tuple[Callable[[], Any], ...] = (
            lambda: memory_manager_cls(config_dir=str(config_dir), memory_dir=str(memory_dir)),
            lambda: memory_manager_cls(str(config_dir), str(memory_dir)),
            lambda: memory_manager_cls(config_dir=config_dir, memory_dir=memory_dir),
        )
        last_error: BaseException | None = None
        for attempt in attempts:
            try:
                return attempt()
            except TypeError as exc:  # signature drift between core revisions
                last_error = exc
                continue
            except Exception as exc:  # pragma: no cover - broken core
                last_error = exc
                break
        raise DispatcherBackendError(
            "aedelgard-core MemoryManager could not be constructed on "
            f"{config_dir}: {last_error!r}"
        )

    def _build_journal(self, journal_cls: Callable[..., Any]) -> Any:
        memory_dir = self.core_data_root / "memory"
        for attempt in (
            lambda: journal_cls(memory_dir),
            lambda: journal_cls(str(memory_dir)),
        ):
            try:
                return attempt()
            except TypeError:  # pragma: no cover - signature drift
                continue
            except Exception as exc:  # pragma: no cover - broken core
                raise DispatcherBackendError(
                    f"ConversationJournal() failed on {memory_dir}: {exc!r}"
                ) from exc
        raise DispatcherBackendError(  # pragma: no cover - defensive
            f"ConversationJournal() rejected {memory_dir}"
        )

    def _dispatch_core(self, tool_name: str, inputs: Mapping[str, Any]) -> str:
        runtime = self._core_runtime()
        desired = {"memory_manager": runtime.memory_manager}
        kwargs = _supported_kwargs(runtime.execute_tool_fn, desired)
        try:
            raw = runtime.execute_tool_fn(tool_name, dict(inputs), **kwargs)
            result = _run_awaitable(raw)
        except DispatcherBackendError:
            raise
        except Exception as exc:
            message = f"aedelgard-core execute_tool({tool_name!r}) failed: {exc!r}"
            self.errors.append(message)
            raise DispatcherBackendError(message) from exc
        return self._stringify(result)

    def _mine_session_archive(self) -> str | None:
        """Let core mine this session's archive into the palace (§2.2 A2/A3)."""

        if self._probing or self.dry_run:  # pragma: no cover - guarded by caller
            return None
        with self._arm_environment():
            runtime = self._core_runtime()
            miner = getattr(runtime.palace_module, "mine_batch_dir", None)
            if not callable(miner):
                message = (
                    "harness/palace.py exposes no mine_batch_dir(); the A2/A3 "
                    "session archive cannot be mined by core's own path"
                )
                self.errors.append(message)
                return "unavailable: mine_batch_dir missing"
            archive_root = self.core_data_root / "archive"
            palace_path = self.core_data_root / "palace"
            archive_files_before = self._session_archive_md_count
            archive_files_after = self._core_archive_md_count()
            new_archive_files = max(0, archive_files_after - archive_files_before)
            # Whole-session baseline (snapshotted at :meth:`begin_session`), not
            # a pre-mine reading: drawers fast-drawn during the session are part
            # of this session's capture and must count toward the delta.
            drawers_before = self._session_drawers_before
            attempts: tuple[Callable[[], Any], ...] = (
                lambda: miner(str(archive_root)),
                lambda: miner(archive_root),
                lambda: miner(str(archive_root), str(palace_path)),
            )
            for attempt in attempts:
                try:
                    raw = _run_awaitable(attempt())
                except TypeError:  # pragma: no cover - signature drift
                    continue
                except Exception as exc:  # pragma: no cover - broken core
                    self.errors.append(f"mine_batch_dir failed: {exc!r}")
                    return f"error: {exc!r}"
                mined = self._stringify(raw).strip()
                if mined.lower() == "false":
                    # core's miner reports failure by return value, not by raising.
                    message = "mine_batch_dir reported failure (returned 'false')"
                    self.errors.append(message)
                    return f"error: {message}"
                drawers_after = self._core_palace_drawer_count()
                drawers_added = drawers_after - self._session_drawers_before
                if new_archive_files > 0 and drawers_added <= 0:
                    # New archive material appeared this session and the miner
                    # still filed nothing: the session was silently not mined.
                    message = (
                        "mine_batch_dir added 0 drawers to the palace although "
                        f"{new_archive_files} new archive .md file(s) appeared "
                        "during the session (session drawer delta "
                        f"{drawers_before} -> {drawers_after} = "
                        f"{drawers_added})"
                    )
                    self.errors.append(message)
                    return f"error: {message}"
                # A miner that returns ``None``/an empty value reports nothing
                # either way (stock's ``mine_convos`` always does), so the
                # drawer delta -- not the return value -- is what gets reported.
                return json.dumps(
                    {
                        "mine_batch_dir": mined,
                        "archive_md_before": archive_files_before,
                        "archive_md_after": archive_files_after,
                        "archive_md_added": new_archive_files,
                        "drawers_before": drawers_before,
                        "drawers_after": drawers_after,
                        "drawers_added": drawers_added,
                    },
                    sort_keys=True,
                )
        self.errors.append("mine_batch_dir rejected every known signature")
        return "unavailable: signature mismatch"

    # -- stock mempalace ----------------------------------------------------
    def _require_stock_runtime(self) -> _StockRuntime:
        if self._stock is None:
            raise DispatcherBackendError(
                f"arm {self.arm} has no live mempalace runtime yet; the dispatcher "
                "must execute a tool first"
            )
        return self._stock

    def _stock_runtime(self) -> _StockRuntime:
        if self._stock is not None:
            return self._stock
        if self.arm == "S0":  # pragma: no cover - defensive
            raise DispatcherBackendError("arm S0 is stateless and has no tools")

        # ``mempalace.mcp_server`` parses ``sys.argv`` at import time (no
        # ``--palace`` flag in an arm), so neutralise argv for the import.
        saved_argv = sys.argv
        sys.argv = list(saved_argv[:1])
        try:
            module = importlib.import_module("mempalace.mcp_server")
            package = importlib.import_module("mempalace")
        except Exception as exc:
            raise DispatcherBackendError(
                "mempalace==3.8.0 is not importable; the stock arm must run in its "
                f"own untouched venv ({exc!r})"
            ) from exc
        finally:
            sys.argv = saved_argv

        location = str(getattr(module, "__file__", "") or "")
        version = str(getattr(package, "__version__", "") or "")
        if self.core_root is not None and location and _is_within(location, self.core_root):
            raise DispatcherBackendError(
                "stock arm resolved mempalace from the core checkout: " + location
            )
        self._stock = _StockRuntime(
            module=module, module_path=location, package_version=version
        )
        return self._stock

    def _resolve_stock_runtime(self) -> Any:
        """The stock runtime to dispatch through, honouring an injected one.

        A runtime object may be set directly on the instance (``_stock_runtime``)
        to drive the dispatcher against a lightweight stock surface without
        importing ``mempalace`` at all; otherwise the lazily opened
        :class:`_StockRuntime` is used.
        """

        injected = self.__dict__.get("_stock_runtime")
        if injected is not None:
            return injected
        return self._stock_runtime()

    def _stock_tool_invoker(
        self, runtime: Any, tool_name: str, short_name: str
    ) -> Callable[..., Any]:
        """Resolve the callable that performs one stock tool call.

        The shipped ``mempalace.mcp_server`` exposes ``tool_<name>(...)``
        functions, which is the contracted surface.  A runtime that instead
        exposes a ``tools`` mapping or a ``call(name, kwargs)`` entry point is
        accepted too, so the same code path can be exercised against a fake
        stock runtime without the vendor package installed.
        """

        tools = getattr(runtime, "tools", None)
        if isinstance(tools, Mapping):
            func = tools.get(tool_name)
            if callable(func):
                return func
        module = getattr(runtime, "module", None)
        if module is not None:
            func = getattr(module, f"tool_{short_name}", None)
            if not callable(func):
                raise DispatcherBackendError(
                    f"mempalace.mcp_server exposes no tool_{short_name}()"
                )
            return func
        call = getattr(runtime, "call", None)
        if callable(call):
            return lambda **kwargs: call(tool_name, dict(kwargs))
        raise DispatcherBackendError(
            f"stock runtime for arm {self.arm} exposes no tool surface for "
            f"{tool_name!r}"
        )

    def _dispatch_stock(self, tool_name: str, inputs: Mapping[str, Any]) -> str:
        runtime = self._resolve_stock_runtime()
        short_name = tool_name[len("mempalace_"):] if tool_name.startswith("mempalace_") else tool_name
        func = self._stock_tool_invoker(runtime, tool_name, short_name)
        kwargs = _supported_kwargs(func, inputs)
        try:
            raw = func(**kwargs)
            # Stock's MCP tools may be plain functions *or* coroutines (the
            # vendor's dual sync/async surface); an un-awaited coroutine would be
            # serialized as "<coroutine object ...>" and silently score as a
            # missing answer, so unwrap before serializing.
            result = _run_awaitable(raw)
        except DispatcherBackendError:
            raise
        except Exception as exc:
            message = f"mempalace tool_{short_name} failed: {exc!r}"
            self.errors.append(message)
            raise DispatcherBackendError(message) from exc
        return self._stringify(result)

    def _stock_auto_capture(self) -> str | None:
        """Run stock's own ``convo_miner.mine_convos`` for arm ``S2`` (§2.2)."""

        if self._probing or self.dry_run or not self._session_turns:
            return None
        with self._arm_environment():
            try:
                module = importlib.import_module("mempalace.convo_miner")
            except Exception as exc:
                message = f"mempalace.convo_miner is not importable: {exc!r}"
                self.errors.append(message)
                return f"unavailable: {exc!r}"
            miner = getattr(module, "mine_convos", None)
            if not callable(miner):
                message = "mempalace.convo_miner exposes no mine_convos()"
                self.errors.append(message)
                return "unavailable: mine_convos missing"

            convo_dir = self.data_root / "convos"
            convo_dir.mkdir(parents=True, exist_ok=True)
            transcript = "\n\n".join(
                f"> {content}" if role == "user" else str(content)
                for role, content in self._session_turns
            )
            (convo_dir / f"session_{self._session_index:02d}.md").write_text(
                transcript + "\n", encoding="utf-8"
            )
            palace_path = self.data_root / "palace"
            # ``mine_convos`` returns ``None`` in ``mempalace==3.8.0`` whatever it
            # did, so its return value proves nothing: the drawer count is the
            # only honest evidence that this session was stored (§2.2 S2).
            drawers_before = self._stock_palace_drawer_count(palace_path)
            # Stock defaults: wing=None, agent="mempalace", limit=0, dry_run=False,
            # extract_mode="exchange", include_subagents=False (§2.2).
            try:
                raw = _run_awaitable(miner(str(convo_dir), str(palace_path)))
            except Exception as exc:
                message = f"mine_convos failed: {exc!r}"
                self.errors.append(message)
                return f"error: {exc!r}"
            drawers_after = self._stock_palace_drawer_count(palace_path)
            drawers_added = drawers_after - drawers_before
            if drawers_added <= 0:
                # Recorded turns but no drawer: silently not captured.
                message = (
                    "mine_convos added 0 drawers to the palace although "
                    f"{len(self._session_turns)} turn(s) were recorded "
                    f"({drawers_before} -> {drawers_after})"
                )
                self.errors.append(message)
                return f"error: {message}"
            return json.dumps(
                {
                    "drawers_before": drawers_before,
                    "drawers_after": drawers_after,
                    "drawers_added": drawers_added,
                    "mine_convos": self._stringify(raw),
                },
                sort_keys=True,
            )

    # -- result serialization ----------------------------------------------
    @staticmethod
    def _stringify(result: Any) -> str:
        if isinstance(result, str):
            return result
        if isinstance(result, (bytes, bytearray)):
            return bytes(result).decode("utf-8", "replace")
        try:
            return json.dumps(result, default=str, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return str(result)

    # -- reporting ----------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Dispatcher telemetry for the §7 run record."""

        return {
            "arm": self.arm,
            "family": self.family,
            "data_root": str(self.data_root),
            "core_data_root": str(self.core_data_root),
            "core_root": str(self.core_root) if self.core_root else None,
            "dry_run": self.dry_run,
            "started_at_utc": self.started_at_utc,
            "probing": self._probing,
            "probe_write_blocked_count": self.probe_write_blocked_count,
            "probe_rollback_verified": self.probe_rollback_verified,
            "probe_rollback_count": self.probe_rollback_count,
            "corrections_only_in_memory_log": self.corrections_only_in_memory_log,
            "used_fallback_replica": self.used_fallback_replica,
            "tool_calls": len(self.tool_calls_log),
            "core_module_paths": self.core_module_paths(),
            "stock_module_path": self.stock_module_path(),
            "mempalace_version": self._stock.package_version if self._stock else None,
            "errors": list(self.errors),
        }


# ---------------------------------------------------------------------------
# Isolated arm subprocess (§2.3 process isolation)
# ---------------------------------------------------------------------------


def _decode_output(value: Any) -> str:
    """Decode one captured stdio stream (bytes or ``None``) as UTF-8."""

    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    return str(value)


def _spawn_captured(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float | None = None,
) -> tuple[int, str, str]:
    """Run ``argv`` in the child-only ``env``, capturing stdout/stderr."""

    try:
        proc = subprocess.run(
            list(argv),
            cwd=os.fspath(cwd),
            env={str(key): str(item) for key, item in env.items()},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = _decode_output(exc.stdout)
        stderr = _decode_output(exc.stderr).strip()
        note = f"arm subprocess timed out after {timeout}s"
        return 124, stdout, f"{stderr}\n{note}".strip()
    except OSError as exc:  # pragma: no cover - missing interpreter / permissions
        return 127, "", f"arm subprocess could not start: {exc}"
    return proc.returncode, _decode_output(proc.stdout), _decode_output(proc.stderr)


#: Compound-statement keywords that may not follow a ``;`` in Python.
_COMPOUND_STATEMENT_STARTERS: frozenset[str] = frozenset(
    {
        "async",
        "class",
        "def",
        "elif",
        "else",
        "except",
        "finally",
        "for",
        "if",
        "match",
        "try",
        "while",
        "with",
    }
)

#: Token types that never continue a statement (so a pending ``;`` is cancelled).
_STATEMENT_BREAK_TOKENS: frozenset[int] = frozenset(
    {
        tokenize.NEWLINE,
        tokenize.NL,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.COMMENT,
        tokenize.ENCODING,
    }
)


def _inline_program_compiles(program: str) -> bool:
    try:
        compile(program, "<arm-subprocess>", "exec")
    except (SyntaxError, ValueError):
        return False
    return True


def _reflow_inline_program(program: str) -> str:
    """Reflow a shell-style ``-c`` one-liner into valid multi-line Python.

    A caller that writes ``python -c "a = 1; b = 2; try: ..."`` (shell
    one-liner habits) produces a payload CPython refuses: a compound statement
    may not follow ``;``.  The intent is unambiguous, so every top-level ``;``
    that is followed by a compound-statement keyword (``try:``, ``if ...``,
    ``with ...``, ...) is turned into a line break that keeps the indentation of
    the line it came from.  Nothing else is touched: programs that already
    compile are returned byte-identical by :func:`_normalize_inline_program`.
    """

    lines = program.splitlines()
    line_starts = [0]
    for index, char in enumerate(program):
        if char == "\n":
            line_starts.append(index + 1)

    def offset_of(row: int, column: int) -> int:
        if 1 <= row <= len(line_starts):
            return line_starts[row - 1] + column
        return len(program)  # pragma: no cover - defensive

    def indent_of(row: int) -> str:
        if 1 <= row <= len(lines):
            line = lines[row - 1]
            return line[: len(line) - len(line.lstrip(" \t"))]
        return ""  # pragma: no cover - defensive

    breaks: list[tuple[int, int]] = []
    depth = 0
    pending: tuple[int, int] | None = None
    try:
        tokens = list(
            tokenize.tokenize(io.BytesIO(program.encode("utf-8", "replace")).readline)
        )
    except (tokenize.TokenError, IndentationError, SyntaxError):  # pragma: no cover
        return program

    for token in tokens:
        kind, text = token.type, token.string
        if kind == tokenize.OP and text in "([{":
            depth += 1
            pending = None
            continue
        if kind == tokenize.OP and text in ")]}":
            depth = max(0, depth - 1)
            continue
        if depth or kind in _STATEMENT_BREAK_TOKENS:
            pending = None
            continue
        if kind == tokenize.OP and text == ";":
            pending = token.start
            continue
        if pending is not None:
            if kind == tokenize.NAME and text in _COMPOUND_STATEMENT_STARTERS:
                breaks.append(pending)
            pending = None
    if not breaks:
        return program

    pieces: list[str] = []
    cursor = 0
    for row, column in breaks:
        start = offset_of(row, column)
        pieces.append(program[cursor:start])
        cursor = start + 1  # drop the ';'
        while cursor < len(program) and program[cursor] in " \t":
            cursor += 1
        pieces.append("\n" + indent_of(row))
    pieces.append(program[cursor:])
    return "".join(pieces)


def _normalize_inline_program(program: str) -> str:
    """Reflow ``program`` only when it is not already valid Python."""

    if _inline_program_compiles(program):
        return program
    return _reflow_inline_program(program)


def _normalize_command(argv: Sequence[str]) -> list[str]:
    """The argv to execute, with an unparsable ``-c`` payload reflowed."""

    command = [os.fspath(part) for part in argv]
    for index, part in enumerate(command[:-1]):
        if part == "-c":
            command[index + 1] = _normalize_inline_program(command[index + 1])
            break
    return command


def _prepare_arm_layout(arm_root: Path) -> dict[str, Path]:
    """Create the arm's isolated ``home`` / ``tmp`` / ``data`` / ``arm_cwd``."""

    layout = {
        "home": arm_root / "home",
        "tmp": arm_root / "tmp",
        "data_dir": arm_root / "data",
        "ro_cwd": arm_root / ARM_CWD_DIRNAME,
    }
    arm_root.mkdir(parents=True, exist_ok=True)
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    return layout


_SCRUBBED_ENV_PREFIXES = ("AEDELGARD_", "MEMPALACE_", "PALACE_", "XDG_")


def _child_environment(
    layout: Mapping[str, Path], extra_env: Mapping[str, Any] | None
) -> dict[str, str]:
    """The child's environment: a **copy** of ours, with isolation bound.

    The parent's ``os.environ`` is never touched: two arms run concurrently in
    the same harness process, so mutating the parent would hand one arm the
    other's ``HOME``/``TMPDIR``.

    Every inherited host variable whose name starts with ``AEDELGARD_``,
    ``MEMPALACE_``, ``PALACE_`` or ``XDG_`` is **scrubbed** first, so a host's
    live palace / memory / config / dotenv / xdg paths can never leak into an
    arm subprocess.  Only after that are the arm's isolated paths set, and
    ``extra_env`` (the caller's explicit overrides, e.g.
    ``AEDELGARD_CORE_ROOT``) is applied last so its keys survive the scrub.
    """

    env = {
        str(key): str(value)
        for key, value in os.environ.items()
        if not str(key).startswith(_SCRUBBED_ENV_PREFIXES)
    }

    arm_root = Path(layout["home"]).parent
    tmp_dir = Path(layout["tmp"])
    config_dir = arm_root / "config"
    with contextlib.suppress(OSError):
        config_dir.mkdir(parents=True, exist_ok=True)

    env["HOME"] = str(layout["home"])
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["AEDELGARD_DATA_DIR"] = str(layout["data_dir"])
    env["XDG_DATA_HOME"] = str(layout["data_dir"])
    env["XDG_CONFIG_HOME"] = str(config_dir)

    if extra_env:
        env.update({str(key): str(value) for key, value in extra_env.items()})
    return env


def _untraced_audit(reason: str | None = None) -> dict[str, Any]:
    """The ``audit_result`` payload for a run whose syscalls were not audited."""

    return {
        "traced": False,
        "passed": None,
        "violations": [reason] if reason else [],
        "syscalls_parsed": 0,
    }


def _audit_payload(audit: Any) -> dict[str, Any]:
    """Serialize an ``AuditResult`` into the JSON-friendly run-record entry."""

    return {
        "traced": True,
        "passed": bool(audit.passed),
        "violations": list(audit.violations),
        "syscalls_parsed": int(audit.syscalls_parsed),
    }


def _audit_traced_run(
    *,
    argv: Sequence[str],
    ro_cwd: Path,
    env: Mapping[str, str],
    arm_root: Path,
    strace_log: Path | str | None,
    other_arm_roots: Iterable[Path | str] | None,
    ro_allowlist: Iterable[Path | str] | None,
    timeout: float | None,
) -> tuple[int, str, str, dict[str, Any]]:
    """Run the child under ``strace -f`` and audit its log (``use_strace``).

    strace is driven here rather than through
    :func:`tracks.g3.audit_writes.run_under_strace` because that helper discards
    the child's stdout/stderr, which the arm's run record needs; the syscall log
    itself is judged by the very same audit engine
    (:func:`tracks.g3.audit_writes.audit_strace_log`).
    """

    from tracks.g3.audit_writes import (  # noqa: PLC0415
        AuditResult,
        _strace_argv,
        audit_strace_log,
    )

    log_path = (
        Path(strace_log)
        if strace_log is not None
        else arm_root / "logs" / "strace.log"
    )
    with contextlib.suppress(OSError):
        log_path.parent.mkdir(parents=True, exist_ok=True)

    other_roots = [Path(root) for root in (other_arm_roots or ())]
    allowlist = [Path(path) for path in (ro_allowlist or ())]

    strace_bin = shutil.which("strace")
    if strace_bin is None:
        # Fail closed: without ``strace`` the child would run unaudited, so we
        # refuse to execute it at all rather than producing a bogus verdict.
        audit = AuditResult(
            passed=False,
            violations=["strace is not installed: refusing to run unaudited"],
            syscalls_parsed=0,
        )
        return (
            127,
            "",
            "strace is not installed: refusing to run unaudited",
            _audit_payload(audit),
        )

    with contextlib.suppress(OSError):
        log_path.unlink()
    # Delegate to the shared builder so the ``-e trace=`` filter (which keeps
    # futex polling loops from ONNX/ChromaDB out of the log) is always applied.
    straced_argv = _strace_argv(
        strace_bin, log_path, [str(part) for part in argv], annotate_fds=True
    )
    returncode, stdout, stderr = _spawn_captured(
        straced_argv, cwd=ro_cwd, env=env, timeout=timeout
    )
    try:
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:  # pragma: no cover - strace failed before writing a log
        log_text = ""
    if not log_text.strip():
        audit = AuditResult(
            passed=False,
            violations=[
                "syscall isolation audit inconclusive: "
                + (stderr.strip() or "strace produced no log")
            ],
            syscalls_parsed=0,
        )
    else:
        audit = audit_strace_log(
            log_text, arm_root, other_roots, allowlist, cwd=ro_cwd
        )
    return returncode, stdout, stderr, _audit_payload(audit)


def run_arm_subprocess(
    arm_root: Path | str,
    argv: Sequence[str],
    use_strace: bool = False,
    strace_log: Path | str | None = None,
    other_arm_roots: Iterable[Path | str] | None = None,
    ro_allowlist: Iterable[Path | str] | None = None,
    extra_env: Mapping[str, Any] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run one command in a fully isolated child process for one arm.

    The child gets its **own** ``home``, ``tmp``, ``data`` and read-only
    ``arm_cwd`` under *arm_root*:

    * ``HOME`` / ``TMPDIR`` / ``AEDELGARD_DATA_DIR`` are set in the *child's*
      environment only -- the parent's ``os.environ`` is never mutated, so arms
      sharing one harness process cannot see each other's state;
    * ``arm_cwd`` is ``chmod 0o555`` for the duration of the run and restored to
      ``0o755`` in a ``finally`` block (a relative write inside the arm's cwd
      fails with ``PermissionError``, and cleanup can still remove the tree);
    * with ``use_strace=True`` the child runs under ``strace -f`` and its log is
      replayed by :func:`tracks.g3.audit_writes.audit_strace_log` against
      *arm_root*, *other_arm_roots* and *ro_allowlist*.

    A ``python -c`` payload that does not compile because it was written as a
    shell-style one-liner (``a = 1; try: ...``) is reflowed onto its own lines;
    a payload that already compiles is passed through byte-identically.

    Returns ``{"returncode", "stdout", "stderr", "audit_result"}``; the audit
    entry is JSON-friendly (``{"traced", "passed", "violations",
    "syscalls_parsed"}``), with ``passed=None`` when no syscall audit was
    requested.
    """

    command = [os.fspath(part) for part in argv]
    if not command:
        raise ValueError("argv must be a non-empty command list")
    command = _normalize_command(command)

    root = Path(arm_root)
    layout = _prepare_arm_layout(root)
    ro_cwd = layout["ro_cwd"]
    child_env = _child_environment(layout, extra_env)

    os.chmod(ro_cwd, ARM_CWD_READONLY_MODE)
    try:
        if use_strace:
            returncode, stdout, stderr, audit_result = _audit_traced_run(
                argv=command,
                ro_cwd=ro_cwd,
                env=child_env,
                arm_root=root,
                strace_log=strace_log,
                other_arm_roots=other_arm_roots,
                ro_allowlist=ro_allowlist,
                timeout=timeout,
            )
        else:
            returncode, stdout, stderr = _spawn_captured(
                command, cwd=ro_cwd, env=child_env, timeout=timeout
            )
            audit_result = _untraced_audit()
    finally:
        # Unconditional: a read-only arm_cwd must never outlive the run.
        with contextlib.suppress(OSError):
            os.chmod(ro_cwd, ARM_CWD_RESTORED_MODE)

    return {
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "audit_result": audit_result,
    }

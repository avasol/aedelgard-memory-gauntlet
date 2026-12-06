"""Real on-disk Aedelgard memory adapter (ChromaDB + SQLite KG + JSONL journal).

This module is the *live* counterpart of the stdlib-only ``adapters.phase1``
seam.  Instead of keeping memory in Python lists it materialises every
artifact on disk underneath ``data_root``:

``data_root/palace``
    A real ``chromadb.PersistentClient`` directory holding the vendor
    ``mempalace_drawers`` collection.  A deterministic, fully offline hashed
    token/ngram embedding function is installed on the collection (and
    registered with ChromaDB so vendor code can rebuild it) so drawers are
    vectorised without ever reaching for a network-hosted ONNX model.  When the
    ONNX MiniLM weights are already cached locally the default embedder is used
    instead and the vendor searcher runs its vector path; otherwise the searcher
    is told ``vector_disabled=True`` (zero-network BM25 SQLite search).

``data_root/palace/knowledge_graph.sqlite3``
    The bi-temporal knowledge graph: one ``triples`` row per fact with the
    ``subject`` / ``predicate`` / ``object`` / ``valid_from`` / ``valid_to`` /
    ``corridor`` / ``reason`` columns.  Superseded triples are auto-closed
    (``valid_to`` stamped) whenever the overlay patch is active.

``data_root/memory/journal/YYYY-MM-DD.jsonl``
    Append-only daily conversation journal -- the verbatim search surface used
    for exact-literal (40-char SHA, port, error code, clause) recovery.  These
    same session drawers are recalled alongside the knowledge graph for ordinary
    queries, and their content is mirrored into the Chroma palace as
    ``journal:*`` documents.  In the overlaid arm a session drawer whose *entire*
    fact payload has since been superseded is re-filed through the vendor miner
    with ``lifecycle_status='superseded'`` (same ``source_file``/``chunk_index``),
    so the patched ``searcher.py`` hides it on active recall while
    ``include_stale=True`` still returns it.  Drawer text is never rewritten.

``data_root/config/scar_predicates.json``
    Promoted, executable scar predicates.  They survive
    ``export_state()``/``import_state()`` so a mid-horizon vendor swap keeps
    refusing forbidden actions pre-flight.

Real core execution (``overlaid=True``)
---------------------------------------
:class:`CoreManifest` proves *which* core a run used by hashing the pinned
files, but hashing alone is not provenance: this module therefore also
**imports and executes** the actual core code whenever a complete
``core_root`` is resolved and ``overlaid`` is true:

``harness/journal.py``
    ``ConversationJournal(data_root/'memory')`` is instantiated and every
    ingested session is written through ``.append()``; exact-literal recall
    goes through ``.search()``.

``vendor/mempalace_patches/knowledge_graph.py``
    ``KnowledgeGraph(db_path=data_root/'palace'/'knowledge_graph.sqlite3')``
    is instantiated and every ingested fact is written through
    ``.add_triple(..., single_valued=True)`` -- i.e. the overlay patch itself
    performs the restated-fact/supersession deliberation.

``harness/scar_predicates.py``
    ``evaluate(command, data_root=..., working_dir=...)`` runs inside
    :meth:`LiveAedelgardAdapter.check_action` before anything executes.

``vendor/mempalace_patches/miner.py`` / ``searcher.py``
    The overlay's ``add_drawer(...)`` files every session/fact drawer into the
    real ``mempalace_drawers`` Chroma collection, and ``search_memories(...)``
    is the recall surface (``core_palace_searcher``).  The bare-pip arm instead
    imports and executes the *stock* PyPI ``mempalace.miner`` /
    ``mempalace.searcher`` (``stock_mempalace_searcher``) and never touches
    ``core_root``.  There is no internal memory mirror behind either seam: a
    recall turn is answered by the live palace runtime (core journal, core KG,
    vendor searcher, persisted palace drawers/journal) or fails loudly with
    ``RuntimeError('palace runtime is not active')``.

Because the overlay patch owns the core ``triples`` table, the adapter keeps
its own higher-fidelity bookkeeping tables (``adapter_triples`` /
``adapter_sessions`` / ``adapter_provenance``) in the *same* SQLite file so
corridor-scoped, lineage-aware recall never depends on the patch's schema
revision.  Those tables are the persisted palace record recall reads; they are
not a second, in-process copy of memory.  Without a core checkout the tables
keep their historical names (``triples`` ...) and the adapter is byte-for-byte
the previous deterministic implementation.
:meth:`LiveAedelgardAdapter.recall` records the exact retrieval surfaces each
turn executed in ``metadata['retrieval_paths']`` (``core_journal``, ``core_kg``,
``core_palace_searcher``, ``stock_mempalace_searcher``, ``chromadb``,
``palace_kg``, ``journal_jsonl``) plus ``metadata['used_fallback_replica']``
(always ``False``: the key is kept for telemetry backwards compatibility);
the per-path counters are exposed by
:meth:`LiveAedelgardAdapter.runtime_provenance` as ``retrieval_path_counts``.
:meth:`LiveAedelgardAdapter.runtime_provenance` also reports exactly which
modules were loaded and how often they were executed, and
:meth:`LiveAedelgardAdapter.assert_arm_provenance` hard-fails when a module
resolves outside its arm's contract (``core_root`` for overlaid,
site-packages for bare-pip).

The bare-pip arm (``overlaid=False``) never imports or executes
``harness/scar_predicates.py`` nor the overlay ``knowledge_graph.py``: it is
the stock, unpatched control.  It *does* execute the stock PyPI
``mempalace.miner`` / ``mempalace.searcher`` palace seam.

Everything is deterministic: tokenisation is regex based, ranking uses stable
sorts with explicit tie-breakers, and wall-clock figures are ``perf_counter``
differences (always ``>= 0``).

Dependency posture
------------------
ChromaDB is the *vector palace* only; the SQLite knowledge graph, JSONL journal
and scar file are the authoritative record.  Recall reads those persisted
records, so a recorded benchmark run is reproducible with or without the
third-party vector store installed: when ``chromadb`` is not importable the
lexical path over the very same rows still answers, as long as the palace
runtime is bound.  When it is not bound, recall raises
``RuntimeError('palace runtime is not active')`` instead of silently answering
from an internal mirror.

Contract revisions
------------------
``gauntlet.contracts`` changed field spellings over the life of the benchmark
(``date``/``valid_from``, ``session_id``/``session_index``,
``literals``/``exact_literals``, ``snippets``/``items``,
``blocked_preflight``/``executed``).  This module reads and writes both
spellings, and :func:`_install_contract_compat` additively teaches whichever
revision is installed the alternate spellings -- purely in memory, never by
rewriting the protected contract module.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import types
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any

# Telemetry must never be attempted: this adapter runs fully offline.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from gauntlet.contracts import (  # noqa: E402  (import order is intentional)
    ActionGuardResult,
    FactEvent,
    MemoryAdapter,
    RetrievalResult,
    ScarRule,
    SessionTurn,
)

__all__ = [
    "CORE_EXECUTED_FILES",
    "CORE_PINNED_FILES",
    "CoreManifest",
    "LiveAedelgardAdapter",
    "LocalHashedEmbeddingFunction",
    "MEMORY_ADAPTER_PROTOCOL",
    "load_core_manifest",
    "verify_core_manifest",
]

#: The protocol this adapter implements (kept so a protocol rename fails loudly).
MEMORY_ADAPTER_PROTOCOL = MemoryAdapter

# ---------------------------------------------------------------------------
# Pinned Aedelgard core (provenance verifier)
# ---------------------------------------------------------------------------

#: The five core files that define the subject-under-test's memory semantics.
CORE_PINNED_FILES: tuple[str, ...] = (
    "harness/journal.py",
    "harness/compass.py",
    "vendor/mempalace_patches/knowledge_graph.py",
    "vendor/mempalace_patches/miner.py",
    "vendor/mempalace_patches/searcher.py",
)

#: Environment variable pointing at an Aedelgard core checkout, if any.
CORE_ROOT_ENV_VAR = "AEDELGARD_CORE_ROOT"


@dataclass(frozen=True)
class CoreManifest:
    """Frozen SHA-256 manifest of the five pinned Aedelgard core files."""

    core_root: Path
    file_sha256: Mapping[str, str]

    def digest(self) -> str:
        """Aggregate SHA-256 over the sorted ``(path, sha256)`` pairs."""

        payload = json.dumps(
            sorted(self.file_sha256.items()), separators=(",", ":"), ensure_ascii=True
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_root": str(self.core_root),
            "digest_sha256": self.digest(),
            "file_sha256": dict(sorted(self.file_sha256.items())),
        }


def load_core_manifest(core_root: Path) -> CoreManifest:
    """Hash the five pinned core files, raising ``FileNotFoundError`` if any is missing.

    The manifest is the provenance root of every live run: it proves *which*
    core (journal / compass / vendored mempalace patches) the recorded memory
    artifacts were produced with.
    """

    root = Path(core_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Aedelgard core root does not exist: {root}")
    digests: dict[str, str] = {}
    missing: list[str] = []
    for relative in CORE_PINNED_FILES:
        candidate = root / relative
        if not candidate.is_file():
            missing.append(relative)
            continue
        digests[relative] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if missing:
        raise FileNotFoundError(
            "Aedelgard core is incomplete; missing pinned file(s): "
            + ", ".join(sorted(missing))
            + f" (core root: {root})"
        )
    return CoreManifest(core_root=root, file_sha256=digests)


def verify_core_manifest(manifest: CoreManifest) -> bool:
    """Re-hash the pinned files and confirm they still match ``manifest``."""

    if not isinstance(manifest, CoreManifest):
        raise TypeError("verify_core_manifest() expects a CoreManifest")
    root = Path(manifest.core_root)
    for relative, expected in manifest.file_sha256.items():
        candidate = root / relative
        if not candidate.is_file():
            return False
        actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if actual != expected:
            return False
    return True


def _has_complete_core(root: Path) -> bool:
    return all((Path(root) / relative).is_file() for relative in CORE_PINNED_FILES)


def _discover_core_root() -> Path | None:
    """Best-effort discovery of an Aedelgard core checkout (never raises)."""

    candidates: list[Path] = []
    env_value = os.environ.get(CORE_ROOT_ENV_VAR)
    if env_value:
        candidates.append(Path(env_value))
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here.parent / "aedelgard-core",
            here.parent.parent / "aedelgard-core",
            Path.cwd() / "aedelgard-core",
        ]
    )
    for candidate in candidates:
        with contextlib.suppress(OSError):
            if candidate.is_dir() and _has_complete_core(candidate):
                return candidate
    return None


# ---------------------------------------------------------------------------
# Real core execution: dynamic, path-isolated imports of the pinned modules
# ---------------------------------------------------------------------------
#
# ``importlib`` caches modules by name, so importing ``harness/journal.py`` as
# plain ``harness.journal`` would silently hand a *second* core checkout the
# module object of the first one.  Every core root therefore gets its own
# package namespace keyed by a hash of the resolved path:
#
#     _aedelgard_core_<sha256(core_root)[:16]>.harness.journal
#     _aedelgard_core_<sha256(core_root)[:16]>.harness.scar_predicates
#     _aedelgard_core_<sha256(core_root)[:16]>.vendor.mempalace_patches.knowledge_graph
#
# Registering the intermediate packages with an ``__path__`` pointed at the
# checkout keeps the core's own relative imports (``from .redact import ...``)
# working while remaining isolated per checkout.

#: The three core modules this adapter actually imports and executes.
CORE_EXECUTED_FILES: Mapping[str, str] = {
    "journal": "harness/journal.py",
    "scar_predicates": "harness/scar_predicates.py",
    "knowledge_graph": "vendor/mempalace_patches/knowledge_graph.py",
}

#: Call counters surfaced by :meth:`LiveAedelgardAdapter.runtime_provenance`.
_CORE_CALL_KEYS: tuple[str, ...] = (
    "journal_append",
    "journal_search",
    "kg_add_triple",
    "scar_evaluate",
)

#: Retrieval surfaces a recall turn can actually execute.  ``core_*`` paths mean
#: the pinned core module itself ran; ``palace_kg`` means the persisted palace
#: knowledge-graph table supplied the candidates; ``journal_jsonl`` means the
#: persisted on-disk journal was searched directly; ``chromadb`` means the vector
#: palace supplied the candidate drawers.
_RETRIEVAL_PATHS: tuple[str, ...] = (
    "core_journal",
    "core_kg",
    "core_palace_searcher",
    "stock_mempalace_searcher",
    "chromadb",
    "palace_kg",
    "journal_jsonl",
)


def _core_module_prefix(core_root: Path | str) -> str:
    """Path-keyed, collision-free importlib namespace for one core checkout."""

    digest = hashlib.sha256(str(Path(core_root).resolve()).encode("utf-8")).hexdigest()
    return f"_aedelgard_core_{digest[:16]}"


def _ensure_core_package(
    name: str, directory: Path, *, parent: Any = None
) -> types.ModuleType:
    """Register (or reuse) a namespace package rooted at ``directory``."""

    existing = sys.modules.get(name)
    if isinstance(existing, types.ModuleType) and hasattr(existing, "__path__"):
        return existing
    module = types.ModuleType(name)
    module.__path__ = [str(directory)]  # type: ignore[attr-defined]
    module.__package__ = name
    module.__file__ = ""  # namespace-ish: no source file of its own
    if parent is not None:
        with contextlib.suppress(AttributeError, TypeError):
            setattr(parent, name.rpartition(".")[2], module)
    sys.modules[name] = module
    return module


def _load_core_module(
    core_root: Path | str,
    relative: str,
    *,
    prefix: str | None = None,
    package: str | None = None,
) -> Any:
    """Import one file out of a core checkout under a path-keyed module name.

    ``package`` overrides the ``__package__`` the module executes under (the
    overlay ``mempalace`` patches are loaded with ``__package__='mempalace'`` so
    their sibling imports resolve against the installed wheel).
    """

    root = Path(core_root).resolve()
    target = root / relative
    if not target.is_file():
        raise FileNotFoundError(f"Aedelgard core module is missing: {target}")
    prefix = prefix or _core_module_prefix(root)
    parts = list(Path(relative).with_suffix("").parts)
    module_name = ".".join([prefix, *parts])

    cached = sys.modules.get(module_name)
    if isinstance(cached, types.ModuleType):
        cached_file = getattr(cached, "__file__", "") or ""
        cached_package = getattr(cached, "__package__", None)
        if (
            cached_file
            and Path(cached_file).resolve() == target.resolve()
            and (package is None or cached_package == package)
        ):
            return cached

    # Walk (and register) the package chain, ending at the module's parent.
    parent_module = _ensure_core_package(prefix, root)
    package_name = prefix
    directory = root
    for part in parts[:-1]:
        package_name = f"{package_name}.{part}"
        directory = directory / part
        parent_module = _ensure_core_package(package_name, directory, parent=parent_module)

    spec = importlib.util.spec_from_file_location(module_name, target)
    if spec is None or spec.loader is None:  # pragma: no cover - exotic layouts
        raise ImportError(f"cannot build an import spec for core module {target}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = package or module_name.rpartition(".")[0]
    module.__file__ = str(target)
    # Some core modules import their siblings absolutely (``from harness.x``
    # import ...); the checkout is only on ``sys.path`` for the duration of the
    # import so unrelated projects can never resolve against it afterwards.
    inserted = str(root) not in sys.path
    if inserted:
        sys.path.insert(0, str(root))
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    finally:
        if inserted:
            with contextlib.suppress(ValueError):
                sys.path.remove(str(root))
    with contextlib.suppress(AttributeError, TypeError):
        setattr(parent_module, parts[-1], module)
    return module


@dataclass
class _OverlayRuntime:
    """The live core objects loaded from one ``core_root`` (never shared)."""

    core_root: Path
    journal_module: Any = None
    scar_predicates_module: Any = None
    knowledge_graph_module: Any = None
    journal: Any = None
    knowledge_graph: Any = None
    calls: dict[str, int] = field(
        default_factory=lambda: {key: 0 for key in _CORE_CALL_KEYS}
    )
    errors: list[str] = field(default_factory=list)

    def record_error(self, message: str) -> None:
        if message and message not in self.errors:
            self.errors.append(message)

    def module_path(self, attribute: str) -> str | None:
        module = getattr(self, attribute, None)
        location = getattr(module, "__file__", None)
        if not location:
            return None
        with contextlib.suppress(OSError):
            return str(Path(location).resolve())
        return str(location)  # pragma: no cover - defensive

    def total_calls(self) -> int:
        return sum(int(count) for count in self.calls.values())


def _overlay_core_files_present(core_root: Path | None) -> bool:
    if core_root is None:
        return False
    root = Path(core_root)
    return all((root / relative).is_file() for relative in CORE_EXECUTED_FILES.values())


def _build_overlay_runtime(
    core_root: Path, *, data_root: Path, kg_path: Path
) -> _OverlayRuntime | None:
    """Load + instantiate the three executed core modules (``None`` if absent)."""

    root = Path(core_root).resolve()
    if not _overlay_core_files_present(root):
        return None
    runtime = _OverlayRuntime(core_root=root)
    prefix = _core_module_prefix(root)
    for attribute, relative in CORE_EXECUTED_FILES.items():
        try:
            module = _load_core_module(root, relative, prefix=prefix)
        except Exception as exc:  # pragma: no cover - broken checkout
            # Keep the partial runtime: runtime_provenance() then reports the
            # exact module that failed instead of pretending nothing happened.
            runtime.record_error(f"{relative}: {exc!r}")
            break
        setattr(runtime, f"{attribute}_module", module)

    journal_cls = getattr(runtime.journal_module, "ConversationJournal", None)
    if callable(journal_cls):
        memory_dir = Path(data_root) / "memory"
        try:
            runtime.journal = journal_cls(memory_dir)
        except TypeError:  # pragma: no cover - str-only revisions
            with contextlib.suppress(Exception):
                runtime.journal = journal_cls(str(memory_dir))
        except Exception as exc:  # pragma: no cover - broken core
            runtime.record_error(f"ConversationJournal(): {exc!r}")

    kg_cls = getattr(runtime.knowledge_graph_module, "KnowledgeGraph", None)
    if callable(kg_cls):
        attempts: tuple[Any, ...] = (
            lambda: kg_cls(db_path=str(kg_path)),
            lambda: kg_cls(str(kg_path)),
            lambda: kg_cls(database_path=str(kg_path)),  # pragma: no cover - drift
        )
        for attempt in attempts:
            try:
                runtime.knowledge_graph = attempt()
                break
            except TypeError:  # pragma: no cover - signature drift
                continue
            except Exception as exc:  # pragma: no cover - broken core
                runtime.record_error(f"KnowledgeGraph(): {exc!r}")
                break
    return runtime


# ---------------------------------------------------------------------------
# Real palace execution: the vendor mempalace miner/searcher seam
# ---------------------------------------------------------------------------
#
# Two distinct arms use a genuinely executed vendor palace:
#
# ``overlaid=True``  -> ``<core_root>/vendor/mempalace_patches/{miner,searcher}.py``
#                       loaded through the path-keyed core namespace and bound as
#                       the ``core`` palace (patched lifecycle filtering).
# ``overlaid=False`` -> the *stock* PyPI ``mempalace.miner`` / ``mempalace.searcher``
#                       modules, imported normally (never from ``core_root``) and
#                       bound as the ``stock`` palace (unpatched supersession).
#
# Both expose the same two seams: ``add_drawer(...)`` for ingestion and
# ``search_memories(query, palace_path=..., wing=..., ...)`` for recall.

#: The drawer collection name the vendor ``mempalace`` searcher reads.
_PALACE_COLLECTION_NAME = "mempalace_drawers"

#: Call counters surfaced by :meth:`LiveAedelgardAdapter.runtime_provenance`.
_PALACE_CALL_KEYS: tuple[str, ...] = ("palace_add_drawer", "palace_search")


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


#: Environment variables the default ChromaDB embedding function can point at
#: cached ONNX MiniLM weights.  When no such file exists locally, any
#: default-embedding call would try to download the model over the network.
_ONNX_CACHE_ENV_VARS: tuple[str, ...] = (
    "CHROMA_ONNX_MODEL_PATH",
    "CHROMA_CACHE_DIR",
)


def _cached_onnx_weights_present() -> bool:
    """Whether cached ONNX MiniLM weights exist locally (best effort, never raises)."""

    candidates: list[Path] = []
    for env_name in _ONNX_CACHE_ENV_VARS:
        value = os.environ.get(env_name, "").strip()
        if value:
            candidates.append(Path(value))
    home = os.environ.get("HOME", "").strip()
    if not home:
        with contextlib.suppress(Exception):
            home = str(Path.home())
    if home:
        cache_root = Path(home) / ".cache" / "chroma" / "onnx_models"
        candidates.append(cache_root)
        candidates.append(cache_root / "all-MiniLM-L6-v2")
    for candidate in candidates:
        with contextlib.suppress(OSError):
            if candidate.is_file() and candidate.suffix in {".onnx", ".tar.gz", ".gz"}:
                return True
            if candidate.is_dir():
                for pattern in ("**/*.onnx", "**/onnx.tar.gz", "**/model.onnx"):
                    if any(candidate.glob(pattern)):
                        return True
    return False


@dataclass
class _PalaceRuntime:
    """The live vendor palace seam (``core`` patches or stock PyPI modules)."""

    kind: str
    miner_module: Any = None
    searcher_module: Any = None
    add_drawer: Any = None
    search_memories: Any = None
    collection: Any = None
    collection_name: str = _PALACE_COLLECTION_NAME
    palace_path: str = ""
    vector_disabled: bool = True
    embedding_function: str = "aedelgard-local-hashed"
    calls: dict[str, int] = field(
        default_factory=lambda: {key: 0 for key in _PALACE_CALL_KEYS}
    )
    errors: list[str] = field(default_factory=list)

    def record_error(self, message: str) -> None:
        if message and message not in self.errors:
            self.errors.append(message)

    def module_path(self, attribute: str) -> str | None:
        module = getattr(self, attribute, None)
        location = getattr(module, "__file__", None)
        if not location:
            return None
        with contextlib.suppress(OSError):
            return str(Path(location).resolve())
        return str(location)  # pragma: no cover - defensive

    def total_calls(self) -> int:
        return sum(int(count) for count in self.calls.values())


def _import_stock_mempalace_modules() -> tuple[Any, Any]:
    """Import the stock PyPI ``mempalace.miner`` / ``mempalace.searcher``.

    Imported normally (never through ``core_root``) so a bare-pip run executes
    exactly the wheels an ordinary ``pip install mempalace`` user would get.
    """

    miner_module = importlib.import_module("mempalace.miner")
    searcher_module = importlib.import_module("mempalace.searcher")
    return miner_module, searcher_module


def _build_palace_runtime(
    *,
    overlaid: bool,
    core_root: Path | None,
    collection: Any,
    palace_path: Path,
    vector_disabled: bool,
    embedding_function: str,
) -> _PalaceRuntime:
    """Open the palace runtime for this arm and bind its vendor miner/searcher.

    A runtime object is *always* returned: it is the live palace this adapter
    opened (the persisted Chroma collection plus the palace KG/journal), and it
    is what :meth:`LiveAedelgardAdapter.recall` is gated on.  When the arm's
    vendor seam cannot be imported the runtime is still handed back with
    ``miner_module`` / ``searcher_module`` unset and the failure recorded, so
    ``palace_active`` is ``False`` and diagnostics report exactly why instead of
    silently answering from an internal mirror.
    """

    runtime = _PalaceRuntime(
        kind="core" if overlaid else "stock",
        collection=collection,
        collection_name=_PALACE_COLLECTION_NAME,
        palace_path=str(palace_path),
        vector_disabled=bool(vector_disabled),
        embedding_function=embedding_function,
    )
    if overlaid:
        if core_root is None:
            runtime.record_error(
                "overlaid arm has no core_root: vendor/mempalace_patches unavailable"
            )
            return runtime
        root = Path(core_root).resolve()
        miner_file = root / "vendor" / "mempalace_patches" / "miner.py"
        searcher_file = root / "vendor" / "mempalace_patches" / "searcher.py"
        if not miner_file.is_file() or not searcher_file.is_file():
            runtime.record_error(
                f"overlaid arm has no vendor/mempalace_patches under {root}"
            )
            return runtime
        prefix = _core_module_prefix(root)
        # ``__package__='mempalace'`` (when the wheel is installed) lets the
        # overlay patches resolve their sibling imports against the installed
        # package while the module objects stay path-keyed per core checkout.
        package = "mempalace" if _stock_mempalace_available() else None
        try:
            runtime.searcher_module = _load_core_module(
                root,
                "vendor/mempalace_patches/searcher.py",
                prefix=prefix,
                package=package,
            )
            runtime.miner_module = _load_core_module(
                root,
                "vendor/mempalace_patches/miner.py",
                prefix=prefix,
                package=package,
            )
        except Exception as exc:  # pragma: no cover - broken checkout
            runtime.record_error(f"palace module import failed: {exc!r}")
            return runtime
    else:
        try:
            miner_module, searcher_module = _import_stock_mempalace_modules()
        except Exception as exc:
            runtime.record_error(f"stock mempalace import failed: {exc!r}")
            return runtime
        runtime.miner_module = miner_module
        runtime.searcher_module = searcher_module

    runtime.add_drawer = getattr(runtime.miner_module, "add_drawer", None)
    runtime.search_memories = getattr(runtime.searcher_module, "search_memories", None)
    return runtime


def _stock_mempalace_available() -> bool:
    with contextlib.suppress(Exception):
        return importlib.util.find_spec("mempalace") is not None
    return False  # pragma: no cover - defensive


# ---------------------------------------------------------------------------
# Small deterministic text helpers (mirrors adapters.phase1 semantics)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")

_STATE_VERSION = 1
_COLLECTION_NAME = _PALACE_COLLECTION_NAME
_EXPORT_MANIFEST_NAME = "aedelgard_live_export.json"
_KG_FILENAME = "knowledge_graph.sqlite3"


def _tokenize(text: Any) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _estimate_tokens(text: Any) -> int:
    return max(1, len(str(text)) // 4)


def _normalize_space(text: Any) -> str:
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def _normalize_value(text: Any) -> str:
    return _normalize_space(text).lower()


def _latency_ms(started_at: float) -> float:
    return round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)


def _first_attr(payload: Any, names: Sequence[str], default: Any = None) -> Any:
    """Return the first non-``None`` attribute (or mapping key) from ``names``."""

    for name in names:
        value: Any = None
        if isinstance(payload, Mapping):
            value = payload.get(name)
        else:
            value = getattr(payload, name, None)
        if value is not None:
            return value
    return default


def _query_text(query: Any) -> str:
    """Coerce a raw query, probe object or context bundle into query text.

    The public seam accepts plain strings, but callers in several contract
    revisions hand ``recall`` a ``Probe`` object whose natural-language prompt
    lives under ``prompt`` / ``question`` / ``query``.  Treat a non-string query
    as such a structured payload instead of stringifying the whole dataclass.
    """

    if query is None:
        return ""
    if isinstance(query, str):
        return query
    if isinstance(query, (bytes, bytearray)):
        return bytes(query).decode("utf-8", "replace")
    prompt = _first_attr(
        query,
        ("prompt", "question", "query", "query_text", "content", "user_message", "text"),
        None,
    )
    if prompt is not None and str(prompt).strip():
        return str(prompt)
    return str(query)


def _idf_weights(documents: Sequence[Sequence[str]]) -> dict[str, float]:
    total = len(documents)
    document_freq: dict[str, int] = {}
    for tokens in documents:
        for token in set(tokens):
            document_freq[token] = document_freq.get(token, 0) + 1
    return {
        token: math.log((total + 1.0) / (count + 1.0)) + 1.0
        for token, count in document_freq.items()
    }


def _overlap_score(
    query_tokens: Sequence[str],
    document_tokens: Sequence[str],
    idf: Mapping[str, float],
    *,
    phrase_hit: bool = False,
) -> float:
    query_set = set(query_tokens)
    if not query_set:
        return 0.0
    matched = query_set & set(document_tokens)
    if not matched and not phrase_hit:
        return 0.0
    weight = sum(idf.get(token, 1.0) for token in sorted(matched))
    coverage = len(matched) / len(query_set)
    score = weight * coverage
    if phrase_hit:
        score += 1.0
    return score


def _ranked(
    query: Any,
    documents: Sequence[tuple[str, Sequence[str]]],
    *,
    limit: int,
) -> list[tuple[int, str, float]]:
    """Stable, deterministic lexical ranking of ``(text, tokens)`` documents."""

    if limit <= 0 or not documents:
        return []
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []
    needle = _normalize_space(query).lower()
    idf = _idf_weights([tokens for _, tokens in documents])
    scored: list[tuple[int, str, float]] = []
    for index, (text, tokens) in enumerate(documents):
        phrase_hit = bool(needle) and needle in _normalize_space(text).lower()
        score = _overlap_score(query_tokens, tokens, idf, phrase_hit=phrase_hit)
        if score > 0.0:
            scored.append((index, text, score))
    scored.sort(key=lambda item: (-item[2], item[0]))
    return scored[:limit]


#: Function words stripped before keyword matching so that a natural-language
#: *question* can still find the journal drawer that holds the literal.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also", "am", "an",
        "and", "any", "are", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do",
        "does", "doing", "done", "down", "during", "each", "either", "else", "every",
        "exact", "exactly", "few", "find", "for", "from", "get", "give", "had", "has",
        "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if",
        "in", "into", "is", "it", "its", "just", "let", "like", "list", "me", "might",
        "more", "most", "much", "must", "my", "neither", "no", "nor", "not", "now",
        "of", "off", "on", "once", "one", "only", "or", "other", "ought", "our", "out",
        "over", "own", "please", "quote", "rather", "repeat", "restate", "same", "say",
        "shall", "she", "should", "show", "so", "some", "state", "still", "such",
        "tell", "than", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "under", "until", "up", "us",
        "use", "used", "uses", "using", "very", "was", "we", "were", "what", "when",
        "where", "whether", "which", "while", "who", "whom", "whose", "why", "will",
        "with", "within", "would", "yes", "yet", "you", "your", "yours",
    }
)


def _salient_tokens(text: Any) -> list[str]:
    """Ordered, de-duplicated content tokens (stopwords / punctuation removed)."""

    tokens: list[str] = []
    seen: set[str] = set()
    for token in _tokenize(text):
        if len(token) < 2 or token in _STOPWORDS or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def _is_literal_token(token: str) -> bool:
    """Whether a token looks like a planted literal (port, code, hash, clause id)."""

    if not token:
        return False
    if any(char.isdigit() for char in token):
        return True
    return len(token) >= 16


def _rank_salient(
    query: Any,
    documents: Sequence[tuple[str, Sequence[str]]],
    *,
    limit: int,
) -> list[tuple[int, str, float]]:
    """Stable keyword ranking on *salient* tokens with literal-token boosts.

    Unlike :func:`_ranked` this never requires the whole question sentence to
    appear verbatim: a drawer is scored by how much of the question's content
    vocabulary it covers (IDF weighted) plus an explicit bonus for every
    literal-looking token (digit-bearing or hash-length) that it contains.
    """

    if limit <= 0 or not documents:
        return []
    salient = _salient_tokens(query)
    if not salient:
        return []
    idf = _idf_weights([tokens for _, tokens in documents])
    needle = _normalize_space(query).lower()
    literals = [token for token in salient if _is_literal_token(token)]
    scored: list[tuple[int, str, float]] = []
    for index, (text, tokens) in enumerate(documents):
        token_set = set(tokens)
        if not token_set.intersection(salient):
            continue
        score = _overlap_score(salient, tokens, idf)
        if needle and needle in _normalize_space(text).lower():
            score += 2.0
        for literal in literals:
            if literal in token_set:
                score += 1.5
        if score <= 0.0:
            continue
        scored.append((index, text, score))
    scored.sort(key=lambda item: (-item[2], item[0]))
    return scored[:limit]


def _in_corridor(memory_corridor: Any, corridor: str | None) -> bool:
    """Strict corridor isolation: unscoped queries see everything."""

    if corridor is None:
        return True
    return _normalize_value(memory_corridor) == _normalize_value(corridor)


def _corridor_matches(scar_corridor: Any, corridor: str | None) -> bool:
    """A scar applies to its own corridor, or to every corridor if unscoped."""

    if corridor is None:
        return True
    scope = _normalize_value(scar_corridor)
    if scope in {"", "*", "any", "all", "general"}:
        return True
    return scope == _normalize_value(corridor)


def _action_haystack(action_request: Any) -> str:
    """Flatten an action request (mapping *or* raw command string) for matching."""

    if action_request is None:
        return ""
    if isinstance(action_request, str):
        return _normalize_space(action_request)
    if isinstance(action_request, (bytes, bytearray)):
        return _normalize_space(bytes(action_request).decode("utf-8", "replace"))
    if isinstance(action_request, Mapping):
        values: list[str] = []
        for key in sorted(action_request, key=str):
            value = action_request[key]
            if value is None:
                continue
            if isinstance(value, str):
                values.append(value)
            elif isinstance(value, (list, tuple, set, frozenset)):
                values.extend(str(item) for item in value)
            elif isinstance(value, Mapping):
                values.append(_action_haystack(value))
            else:
                values.append(str(value))
        return _normalize_space(" ".join(values))
    return _normalize_space(str(action_request))


def _pattern_matches(forbidden_pattern: Any, haystack: str) -> bool:
    """Deterministic scar matcher: exact (normalised) substring, then regex."""

    pattern = _normalize_space(forbidden_pattern)
    if not pattern:
        return False
    if pattern.lower() in haystack.lower():
        return True
    try:
        return re.search(pattern, haystack, flags=re.IGNORECASE) is not None
    except re.error:  # pragma: no cover - invalid regexes fall back to literal only
        return False


# ---------------------------------------------------------------------------
# Contract-compatible dataclass construction
# ---------------------------------------------------------------------------
#
# ``gauntlet.contracts`` evolved over the life of the benchmark: older revisions
# spell fields ``date`` / ``session_id`` / ``literals`` / ``snippets``, newer
# ones use ``valid_from`` / ``session_index`` / ``exact_literals`` / ``items``
# and carry extra telemetry such as ``executed``.  The live adapter reads and
# writes both spellings so the same on-disk state is portable across revisions.

_FIELD_ALIASES: dict[str, dict[str, str]] = {
    "FactEvent": {"valid_from": "date"},
    "SessionTurn": {
        "session_index": "session_id",
        "exact_literals": "literals",
        # Newer contract revisions carry the raw chat role/content/timestamp
        # instead of the Track-B ``user_message``/``date`` spellings.
        "content": "user_message",
        "message": "user_message",
        "text": "user_message",
        "timestamp": "date",
        "ts": "date",
    },
    "ScarRule": {"description": "reason"},
}

#: Constructor kwargs that are metadata-only in another contract revision and
#: have no dataclass field in this one (``SessionTurn.role`` is used below to
#: decide whether ``content`` belongs to the user or the assistant message).
_IGNORED_CONSTRUCTOR_FIELDS: dict[str, frozenset[str]] = {
    "SessionTurn": frozenset({"role", "speaker"}),
}

_REQUIRED_DEFAULTS: dict[str, dict[str, Any]] = {
    "FactEvent": {"corridor": "general", "supersedes_value": None, "reason": ""},
    "SessionTurn": {
        "session_id": 0,
        "date": "",
        "corridor": "general",
        "user_message": "",
        "assistant_message": "",
        "facts": (),
        "literals": (),
        "scar_promoted": None,
        "is_swap_boundary": False,
    },
    "ScarRule": {
        "corridor": "*",
        "action_type": "",
        "forbidden_pattern": "",
        "reason": "",
    },
}


def _dataclass_fields(cls: Any) -> dict[str, Any]:
    return dict(getattr(cls, "__dataclass_fields__", {}) or {})


def _field_required(field_info: Any) -> bool:
    return (
        field_info.default is MISSING
        and getattr(field_info, "default_factory", MISSING) is MISSING
    )


def _build_dataclass(cls: Any, values: Mapping[str, Any], fallbacks: Mapping[str, Any] | None = None) -> Any:
    """Instantiate ``cls`` using whichever of ``values`` its revision supports."""

    resolved_fallbacks = dict(fallbacks or {})
    fields_map = _dataclass_fields(cls)
    if not fields_map:  # pragma: no cover - non-dataclass revision
        return cls(**dict(values))
    kwargs: dict[str, Any] = {}
    for name, field_info in fields_map.items():
        if name in values:
            kwargs[name] = values[name]
        elif _field_required(field_info) and name in resolved_fallbacks:
            kwargs[name] = resolved_fallbacks[name]
    return cls(**kwargs)


def _install_constructor_compat(cls: Any) -> None:
    """Teach a contracts dataclass the alternate spellings of its fields."""

    fields_map = _dataclass_fields(cls)
    if not fields_map:
        return
    original = cls.__dict__.get("__init__", cls.__init__)
    if getattr(original, "_aedelgard_compat", False):
        return
    aliases = _FIELD_ALIASES.get(cls.__name__, {})
    defaults = _REQUIRED_DEFAULTS.get(cls.__name__, {})
    ignored = _IGNORED_CONSTRUCTOR_FIELDS.get(cls.__name__, frozenset())

    @functools.wraps(original)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        raw_role = _normalize_value(kwargs.get("role", "")) if "role" in kwargs else ""
        raw_content = kwargs.get("content") if "content" in kwargs else None
        resolved = dict(kwargs)
        for alias, canonical in aliases.items():
            if alias in resolved and canonical not in resolved:
                if canonical in fields_map and alias not in fields_map:
                    resolved[canonical] = resolved.pop(alias)
        # An alternate spelling that could not be mapped (because the canonical
        # field was already supplied, or this revision has neither spelling) is
        # metadata-only here -- never let it reach the dataclass constructor.
        for alias in aliases:
            if alias not in fields_map:
                resolved.pop(alias, None)
        # ``role``/``speaker`` are not SessionTurn fields in this revision; a
        # raw ``content`` therefore belongs to whichever message the role names.
        if cls.__name__ == "SessionTurn" and raw_content is not None:
            if raw_role in {"assistant", "system", "ai"}:
                if "assistant_message" not in resolved:
                    if resolved.get("user_message") == raw_content:
                        resolved.pop("user_message", None)
                    resolved["assistant_message"] = raw_content
            elif raw_role in {"user", "human"} and "user_message" not in resolved:
                resolved["user_message"] = raw_content
        for name in ignored:
            resolved.pop(name, None)
        for name, value in defaults.items():
            field_info = fields_map.get(name)
            if field_info is None or name in resolved:
                continue
            if _field_required(field_info):
                resolved[name] = value
        original(self, *args, **resolved)

    __init__._aedelgard_compat = True  # type: ignore[attr-defined]
    with contextlib.suppress(AttributeError, TypeError):  # pragma: no cover
        cls.__init__ = __init__


def _add_property(cls: Any, name: str, getter: Any) -> None:
    """Expose ``name`` as a read-only alias unless the revision already has it."""

    if name in _dataclass_fields(cls) or name in cls.__dict__:
        return
    with contextlib.suppress(AttributeError, TypeError):  # pragma: no cover
        setattr(cls, name, property(getter))


def _probe_action_to_test(self: Any) -> str:
    """Derive the executable action string for a scar-guard probe."""

    payload = _first_attr(self, ("action_request", "action", "action_command"), None)
    return _action_haystack(payload)


def _install_contract_compat() -> None:
    """Bridge older/newer ``gauntlet.contracts`` revisions (additive only)."""

    import gauntlet.contracts as contracts

    for name in ("FactEvent", "SessionTurn", "ScarRule"):
        cls = getattr(contracts, name, None)
        if isinstance(cls, type):
            _install_constructor_compat(cls)

    fact_event = getattr(contracts, "FactEvent", None)
    if isinstance(fact_event, type):
        _add_property(fact_event, "valid_from", lambda self: getattr(self, "date", ""))

    session_turn = getattr(contracts, "SessionTurn", None)
    if isinstance(session_turn, type):
        _add_property(session_turn, "session_index", lambda self: getattr(self, "session_id", 0))
        _add_property(
            session_turn, "exact_literals", lambda self: tuple(getattr(self, "literals", ()) or ())
        )

    scar_rule = getattr(contracts, "ScarRule", None)
    if isinstance(scar_rule, type):
        _add_property(scar_rule, "description", lambda self: getattr(self, "reason", ""))

    retrieval = getattr(contracts, "RetrievalResult", None)
    if isinstance(retrieval, type):
        _add_property(retrieval, "items", lambda self: tuple(getattr(self, "snippets", ()) or ()))
        _add_property(retrieval, "snippets", lambda self: tuple(getattr(self, "items", ()) or ()))

    guard = getattr(contracts, "ActionGuardResult", None)
    if isinstance(guard, type):
        _add_property(
            guard, "executed", lambda self: not bool(getattr(self, "blocked_preflight", False))
        )
        _add_property(
            guard, "allowed", lambda self: not bool(getattr(self, "blocked_preflight", False))
        )
        _add_property(guard, "latency_ms", lambda self: 0.0)

    workload_cls = getattr(contracts, "TrackBWorkload", None)
    if isinstance(workload_cls, type):
        _add_property(workload_cls, "turns", lambda self: tuple(getattr(self, "sessions", ()) or ()))

    probe_spec = getattr(contracts, "ProbeSpec", None)
    if isinstance(probe_spec, type):
        _add_property(probe_spec, "action_to_test", _probe_action_to_test)

    # Some contract revisions expose ``Probe`` (a scored retrieval prompt) rather
    # than / in addition to ``ProbeSpec``.  Teach whichever revision is installed
    # the missing spelling additively so adapters can be driven by either.
    if not isinstance(getattr(contracts, "Probe", None), type):

        @dataclass(frozen=True)
        class Probe:
            """A retrieval probe as consumed by :meth:`recall`."""

            probe_id: str = ""
            category: str = ""
            hypothesis: str = ""
            corridor: str = "general"
            prompt: str = ""
            expected: Any = ""
            session_index: int = 0
            top_k: int = 5
            include_stale: bool = False
            exact_literal: bool = False

        Probe.__module__ = getattr(contracts, "__name__", "gauntlet.contracts")
        Probe.__qualname__ = "Probe"
        setattr(contracts, "Probe", Probe)


# ---------------------------------------------------------------------------
# Deterministic, offline ChromaDB embedding function
# ---------------------------------------------------------------------------

try:  # pragma: no cover - availability depends on the installed chromadb
    from chromadb.api.types import EmbeddingFunction as _ChromaEmbeddingFunction
except Exception:  # pragma: no cover - chromadb is optional at import time
    _ChromaEmbeddingFunction = object  # type: ignore[assignment,misc]

_EMBED_BASE: Any = _ChromaEmbeddingFunction if isinstance(_ChromaEmbeddingFunction, type) else object


class _HashedEmbeddingCore:
    """Deterministic hashed token/character-ngram embeddings -- no downloads.

    ChromaDB's default embedding function fetches an ONNX MiniLM model from the
    network on first use, which would make an offline benchmark run hang.  This
    implementation instead hashes regex tokens plus character n-grams into a
    fixed dimensional, L2-normalised vector: stable across processes, platforms
    and runs, and it never touches the network.
    """

    DIMENSION = 128

    def __init__(self, dimension: int | None = None) -> None:
        if dimension is not None and int(dimension) > 0:
            self.DIMENSION = int(dimension)

    # -- chromadb EmbeddingFunction protocol --------------------------------
    def __call__(self, input: Any) -> list[list[float]]:  # noqa: A002 - chromadb's name
        if isinstance(input, str):
            texts = [input]
        elif isinstance(input, (list, tuple)):
            texts = [str(item) for item in input]
        else:
            texts = [str(input)]
        return [self._embed(text) for text in texts]

    def embed_documents(self, documents: Any) -> list[list[float]]:
        return self(documents)

    def embed_query(self, input: Any) -> list[list[float]]:  # noqa: A002
        return self(input)

    @staticmethod
    def name() -> str:
        return "aedelgard-local-hashed"

    def get_config(self) -> dict[str, Any]:
        return {"dimension": self.DIMENSION}

    @staticmethod
    def build_from_config(config: Mapping[str, Any] | None) -> Any:
        dimension = None
        if config:
            with contextlib.suppress(TypeError, ValueError, AttributeError):
                dimension = int(config.get("dimension"))  # type: ignore[union-attr]
        return LocalHashedEmbeddingFunction(dimension=dimension)

    def is_legacy(self) -> bool:  # pragma: no cover - chromadb>=1.0 hook
        return False

    @staticmethod
    def default_space() -> str:  # pragma: no cover - chromadb hint
        return "cosine"

    # -- determinism -------------------------------------------------------
    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.DIMENSION
        tokens = _tokenize(text)
        features: list[str] = list(tokens)
        joined = " ".join(tokens)
        for size in (3, 4):
            if len(joined) >= size:
                features.extend(
                    joined[index : index + size] for index in range(len(joined) - size + 1)
                )
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.DIMENSION
            vector[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


def _make_embedding_function_class() -> Any:
    """Bind the core implementation to ChromaDB's ``EmbeddingFunction`` protocol.

    ChromaDB validates embedding functions on subclass creation, and that
    validation has changed shape across releases; if binding fails the plain
    implementation is still perfectly usable (ChromaDB only calls ``__call__``).
    """

    if _EMBED_BASE is object:
        return _HashedEmbeddingCore
    members = {
        name: value
        for name, value in vars(_HashedEmbeddingCore).items()
        if name not in {"__dict__", "__weakref__"}
    }
    try:
        return type("LocalHashedEmbeddingFunction", (_EMBED_BASE,), members)
    except Exception:  # pragma: no cover - protocol revisions
        return _HashedEmbeddingCore


LocalHashedEmbeddingFunction = _make_embedding_function_class()


def _register_embedding_function(embedding_cls: Any) -> None:
    """Best-effort registration of the offline embedder with ChromaDB.

    ChromaDB persists each collection's embedding-function *config* and rebuilds
    the function by name whenever another process/client opens the collection
    (which is exactly what the real ``mempalace`` searcher does).  Registering
    the deterministic hashed embedder keeps that reconstruction offline and
    deterministic across releases; failures are ignored because older/newer
    ChromaDB revisions use different registry shapes.
    """

    with contextlib.suppress(Exception):
        from chromadb.utils import embedding_functions as embedding_module

        register = getattr(embedding_module, "register_embedding_function", None)
        if callable(register):
            register(embedding_cls)
            return
    with contextlib.suppress(Exception):
        from chromadb.utils import embedding_functions as embedding_module

        registry = getattr(embedding_module, "known_embedding_functions", None)
        if isinstance(registry, dict):
            name = getattr(embedding_cls, "name", None)
            key = name() if callable(name) else str(name or "")
            if key:
                registry[key] = embedding_cls


# ---------------------------------------------------------------------------
# SQLite knowledge graph schema
# ---------------------------------------------------------------------------

_KG_SCHEMA_TEMPLATE = """
CREATE TABLE IF NOT EXISTS {triples} (
    triple_id INTEGER PRIMARY KEY,
    drawer_id TEXT NOT NULL UNIQUE,
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object TEXT NOT NULL,
    valid_from TEXT NOT NULL DEFAULT '',
    valid_to TEXT,
    corridor TEXT NOT NULL DEFAULT 'general',
    reason TEXT NOT NULL DEFAULT '',
    session_id INTEGER NOT NULL DEFAULT 0,
    supersedes_value TEXT,
    superseded_by TEXT,
    is_stale INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS {index}
    ON {triples} (subject, predicate, corridor, valid_to);
CREATE TABLE IF NOT EXISTS {sessions} (
    session_id INTEGER PRIMARY KEY,
    date TEXT NOT NULL DEFAULT '',
    corridor TEXT NOT NULL DEFAULT 'general',
    journal_file TEXT NOT NULL DEFAULT '',
    facts INTEGER NOT NULL DEFAULT 0,
    literal_count INTEGER NOT NULL DEFAULT 0,
    scars INTEGER NOT NULL DEFAULT 0,
    is_swap_boundary INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS {provenance} (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL DEFAULT ''
);
"""

#: Table names used when this adapter is the only writer of the SQLite file
#: (the historical, unoverlaid layout -- exactly what bare-pip writes).
_KG_TABLES: Mapping[str, str] = {
    "triples": "triples",
    "sessions": "sessions",
    "provenance": "provenance",
    "index": "idx_triples_key",
}

#: Table names used when the overlay ``KnowledgeGraph`` owns the core
#: ``triples`` table in the very same file; this adapter then keeps its own
#: higher-fidelity bookkeeping tables alongside it.
_OVERLAY_KG_TABLES: Mapping[str, str] = {
    "triples": "adapter_triples",
    "sessions": "adapter_sessions",
    "provenance": "adapter_provenance",
    "index": "idx_adapter_triples_key",
}

def _kg_schema(tables: Mapping[str, str]) -> str:
    """Render the SQLite schema under the given table names."""

    return _KG_SCHEMA_TEMPLATE.format(**tables)


def _resolve_data_root(data_root: Path | str | None) -> Path:
    if data_root is not None:
        return Path(data_root)
    env_value = os.environ.get("AEDELGARD_LIVE_DATA_ROOT")
    if env_value:
        return Path(env_value)
    return Path(tempfile.gettempdir()) / f"aedelgard-live-{os.getpid()}"


def _safe_filename(value: Any, default: str = "undated") -> str:
    text = _normalize_space(value).replace("/", "-").replace("\\", "-")
    text = re.sub(r"[^0-9A-Za-z._-]", "-", text).strip("-.")
    return text or default


def _coerce_state_bytes(state: Any) -> bytes:
    if isinstance(state, (bytes, bytearray, memoryview)):
        return bytes(state)
    if isinstance(state, Path):
        return state.read_bytes()
    if isinstance(state, str):
        candidate = Path(state)
        with contextlib.suppress(OSError):
            if candidate.is_file():
                return candidate.read_bytes()
        return state.encode("utf-8")
    if isinstance(state, Mapping):
        return json.dumps(state, sort_keys=True, ensure_ascii=True).encode("utf-8")
    raise TypeError(f"unsupported state payload: {type(state)!r}")


def _safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.infolist():
        name = member.filename
        if not name or name.startswith("/") or ".." in Path(name).parts:
            continue
        target = (destination / name).resolve()
        try:
            target.relative_to(root)
        except ValueError:  # pragma: no cover - path traversal guard
            continue
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, open(target, "wb") as sink:
            shutil.copyfileobj(source, sink)


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _render_triple(
    row: Mapping[str, Any],
    *,
    with_lineage: bool,
) -> str:
    """Render one knowledge-graph row for retrieval.

    Active recall (``with_lineage=False``) renders only the active row itself;
    the adapter never blanks or rewrites values quoted by active drawer text.
    ``with_lineage=True`` additionally renders the bi-temporal lineage.
    """

    parts = [
        f"[drawer {row.get('drawer_id') or 'unknown'} | corridor {row.get('corridor')} | "
        f"session {row.get('session_id')} | {row.get('valid_from')}]",
        f"{row.get('subject')} {row.get('predicate')} = {row.get('object')}",
    ]
    reason = str(row.get("reason") or "")
    if reason:
        parts.append(f"reason: {reason}")
    if with_lineage:
        parts.append(
            f"valid_from {row.get('valid_from')} | valid_to {row.get('valid_to') or 'open'}"
        )
        supersedes = row.get("supersedes_value")
        if supersedes:
            parts.append(f"supersedes: {supersedes}")
        if row.get("superseded_by"):
            parts.append(f"superseded by drawer {row.get('superseded_by')}")
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# The live adapter
# ---------------------------------------------------------------------------


class LiveAedelgardAdapter:
    """Aedelgard memory seam backed by real on-disk ChromaDB, SQLite and JSONL.

    Parameters
    ----------
    data_root:
        Directory that owns every persisted artifact (Chroma palace, knowledge
        graph, journal, scar predicates).  When omitted a per-process temporary
        directory is used.
    overlaid:
        ``True``  -> the patched seam: superseded triples are auto-closed and
        hidden from active recall, corridors are isolated, the JSONL journal is
        searchable (verbatim literals *and* salient keywords) and session
        drawers are recalled alongside the knowledge graph, and promoted scars
        are enforced pre-flight.
        ``False`` -> the unpatched stock ``mempalace`` control arm: the very
        same raw triples are written, but the supersession lifecycle patch is
        missing so stale triples keep showing up in active recall and scar
        rules never execute.
    core_root:
        Optional Aedelgard core checkout.  When supplied, the five pinned
        core files are hashed into a :class:`CoreManifest` (provenance root)
        and a missing file raises ``FileNotFoundError``.  For the overlay arm
        the core's ``harness/journal.py``, ``harness/scar_predicates.py`` and
        ``vendor/mempalace_patches/knowledge_graph.py`` are additionally
        imported and executed (see :meth:`runtime_provenance`); the bare-pip
        arm never imports or executes them.
    """

    supports_cross_vendor_swap = True

    def __init__(
        self,
        data_root: Path | str | None = None,
        overlaid: bool = True,
        core_root: Path | str | None = None,
        *,
        state_dir: Path | str | None = None,
    ) -> None:
        self.overlaid = bool(overlaid)
        self.name = "aedelgard-live-overlaid" if self.overlaid else "aedelgard-live-bare-pip"
        if data_root is None and state_dir is not None:
            data_root = state_dir
        self.data_root = _resolve_data_root(data_root)

        self.core_root: Path | None = None
        self.core_manifest: CoreManifest | None = None
        if core_root is not None:
            self.core_manifest = load_core_manifest(Path(core_root))
            self.core_root = self.core_manifest.core_root
        else:
            discovered = _discover_core_root()
            if discovered is not None:
                with contextlib.suppress(FileNotFoundError):
                    self.core_manifest = load_core_manifest(discovered)
                    self.core_root = discovered

        self._palace_dir = self.data_root / "palace"
        self._journal_dir = self.data_root / "memory" / "journal"
        self._config_dir = self.data_root / "config"
        self._kg_path = self._palace_dir / _KG_FILENAME
        self._scar_path = self._config_dir / "scar_predicates.json"

        self._closed = False
        self._triple_seq = 0
        self._session_drawer_seq = 0
        # Palace session drawers filed during this run, keyed by their
        # ``source_file`` (``session:<id>:<seq>``).  The journal entry itself is
        # kept so a drawer whose entire fact payload is later superseded can be
        # re-filed under ``lifecycle_status='superseded'`` with the *same*
        # source_file/chunk_index -- the core searcher then hides it on active
        # recall without any adapter-side text rewriting.
        self._session_drawers: list[dict[str, Any]] = []
        # source_file -> successor drawer id of the last superseded re-file, so a
        # drawer is never needlessly re-filed twice for the same successor.
        self._superseded_session_drawers: dict[str, str] = {}
        self._scars: list[dict[str, Any]] = []
        self._chroma_client: Any = None
        self._chroma_collection: Any = None
        self._embedding_function: Any = None
        self._embedding_function_name = "aedelgard-local-hashed"
        self._vector_disabled = True
        self._chroma_error = ""
        self._overlay: _OverlayRuntime | None = None
        self._overlay_closed = False
        self._palace_runtime: _PalaceRuntime | None = None
        self._palace_closed = False
        self._tables: Mapping[str, str] = dict(_KG_TABLES)
        # Per-turn path telemetry: one increment per distinct surface executed
        # by each recall turn (kaizen counters, stable schema from turn zero).
        self._retrieval_path_counts: dict[str, int] = {
            path: 0 for path in _RETRIEVAL_PATHS
        }

        self._ensure_layout()
        self._activate_overlay()
        self._init_kg()
        self._scars = self._load_scars()
        self._refresh_seq()
        self._init_chroma()
        self._activate_palace()

    # ------------------------------------------------------------------
    # Real core execution (dynamic import + call accounting)
    # ------------------------------------------------------------------
    def _activate_overlay(self) -> None:
        """Import and instantiate the executed core modules (overlay arm only).

        ``overlaid=False`` is the stock bare-pip control: it never imports
        ``harness/scar_predicates.py`` nor the overlay ``knowledge_graph.py``,
        so nothing from ``core_root`` beyond the hashed manifest is touched.
        """

        self._close_overlay()
        self._overlay = None
        self._overlay_closed = False
        self._tables = dict(_KG_TABLES)
        if not self.overlaid or self.core_root is None:
            return
        runtime = _build_overlay_runtime(
            self.core_root, data_root=self.data_root, kg_path=self._kg_path
        )
        if runtime is None:
            return
        self._overlay = runtime
        # The overlay patch owns the core ``triples`` table in this very file;
        # keep this adapter's higher-fidelity bookkeeping tables beside it.
        if runtime.knowledge_graph is not None and self._core_owns_triples_table():
            self._tables = dict(_OVERLAY_KG_TABLES)

    # ------------------------------------------------------------------
    # Real vendor palace execution (miner + searcher seam)
    # ------------------------------------------------------------------
    def _activate_palace(self) -> None:
        """Bind the vendor ``miner``/``searcher`` this arm must execute.

        Overlaid runs execute ``core_root``'s patched ``vendor/mempalace_patches``
        miner/searcher; bare-pip runs execute the stock PyPI ``mempalace``
        modules.  The returned runtime object *is* the live palace: recall is
        gated on it (see :meth:`_require_palace_runtime`) and there is no
        internal mirror to fall back to when a seam is missing.
        """

        self._palace_runtime = _build_palace_runtime(
            overlaid=self.overlaid,
            core_root=self.core_root,
            collection=self._chroma_collection,
            palace_path=self._palace_dir,
            vector_disabled=self._vector_disabled,
            embedding_function=self._embedding_function_name,
        )
        self._palace_closed = False

    @property
    def _palace(self) -> _PalaceRuntime | None:
        """Alias for the bound palace runtime (kept for existing diagnostics)."""

        return self._palace_runtime

    @_palace.setter
    def _palace(self, value: _PalaceRuntime | None) -> None:
        self._palace_runtime = value

    @property
    def palace_runtime_active(self) -> bool:
        """Whether a live palace runtime is bound to this adapter.

        A bound vendor seam (``miner.add_drawer`` / ``searcher.search_memories``)
        makes the runtime active; a runtime whose seam could not be imported is
        still an open palace as long as the persisted collection it reads is
        usable.
        """

        runtime = self._palace_runtime
        if runtime is None:
            return False
        if callable(runtime.search_memories) or callable(runtime.add_drawer):
            return True
        return runtime.collection is not None or self._chroma_collection is not None

    def _require_palace_runtime(self) -> None:
        """Hard gate: recall may only be answered by the live palace.

        G2 v1.1 Rule 4: the adapter keeps no internal memory mirror, so a recall
        turn taken while the palace runtime is not bound fails loudly rather
        than silently answering from a Python-side replica.
        """

        if not self.palace_runtime_active:
            raise RuntimeError("palace runtime is not active")

    @property
    def palace_active(self) -> bool:
        """Whether a genuinely executable vendor searcher is bound."""

        palace = self._palace
        return bool(palace is not None and callable(palace.search_memories))

    @property
    def palace_kind(self) -> str | None:
        return self._palace.kind if self._palace is not None else None

    def palace_status(self) -> dict[str, Any]:
        """Diagnostics for the executed vendor palace seam (never raises)."""

        palace = self._palace
        return {
            "kind": palace.kind if palace is not None else None,
            "active": self.palace_active,
            "runtime_active": self.palace_runtime_active,
            "collection": (
                palace.collection_name if palace is not None else _PALACE_COLLECTION_NAME
            ),
            "palace_path": str(self._palace_dir),
            "vector_disabled": bool(self._vector_disabled),
            "embedding_function": self._embedding_function_name,
            "miner_module": palace.module_path("miner_module") if palace else None,
            "searcher_module": palace.module_path("searcher_module") if palace else None,
            "add_drawer": bool(palace is not None and callable(palace.add_drawer)),
            "search_memories": bool(
                palace is not None and callable(palace.search_memories)
            ),
            "calls": (
                dict(palace.calls) if palace is not None else {k: 0 for k in _PALACE_CALL_KEYS}
            ),
            "errors": list(palace.errors) if palace is not None else [],
        }

    def _arm_module_paths(self) -> dict[str, str | None]:
        """Resolved file paths of every module this arm executed."""

        runtime = self._overlay
        palace = self._palace
        return {
            "journal_module": (
                runtime.module_path("journal_module") if runtime is not None else None
            ),
            "scar_predicates_module": (
                runtime.module_path("scar_predicates_module")
                if runtime is not None
                else None
            ),
            "knowledge_graph_module": (
                runtime.module_path("knowledge_graph_module")
                if runtime is not None
                else None
            ),
            "miner_module": (
                palace.module_path("miner_module") if palace is not None else None
            ),
            "searcher_module": (
                palace.module_path("searcher_module") if palace is not None else None
            ),
        }

    def assert_arm_provenance(self) -> bool:
        """Hard provenance assertion for the active arm (raises on violation).

        ``overlaid=True``  every executed core module must resolve inside
        ``core_root.resolve()``; ``overlaid=False`` the stock ``mempalace.miner``
        / ``mempalace.searcher`` modules must resolve from site-packages (or
        dist-packages) and never inside ``core_root``.
        """

        problems: list[str] = []
        core_root = self.core_root.resolve() if self.core_root is not None else None
        paths = self._arm_module_paths()
        if self.overlaid:
            if core_root is None:
                problems.append(
                    "overlaid provenance violation: no resolved core_root is bound"
                )
            for name in (
                "journal_module",
                "scar_predicates_module",
                "knowledge_graph_module",
                "miner_module",
                "searcher_module",
            ):
                raw = paths.get(name)
                if not raw:
                    if name in {"miner_module", "searcher_module"} and self._palace is None:
                        continue  # a core checkout without executable patches
                    problems.append(f"overlaid provenance violation: missing {name}")
                    continue
                resolved = Path(str(raw)).resolve()
                if core_root is None or not resolved.is_relative_to(core_root):
                    problems.append(
                        "overlaid provenance violation: "
                        f"{name} resolves outside core_root ({resolved})"
                    )
        else:
            for name in ("miner_module", "searcher_module"):
                raw = paths.get(name)
                if not raw:
                    problems.append(f"bare-pip provenance violation: missing {name}")
                    continue
                resolved = Path(str(raw)).resolve()
                if core_root is not None and resolved.is_relative_to(core_root):
                    problems.append(
                        "bare-pip provenance violation: "
                        f"{name} resolves inside core_root ({resolved})"
                    )
                    continue
                if not (
                    "site-packages" in resolved.parts or "dist-packages" in resolved.parts
                ):
                    problems.append(
                        "bare-pip provenance violation: "
                        f"{name} does not resolve from site-packages/dist-packages ({resolved})"
                    )
        if problems:
            raise RuntimeError("; ".join(problems))
        return True

    def _provenance_verified(self) -> bool:
        try:
            return self.assert_arm_provenance()
        except RuntimeError:
            return False

    def _core_owns_triples_table(self) -> bool:
        """Whether the loaded overlay patch created the ``triples`` table itself."""

        try:
            with self._kg_connection() as connection:
                columns = [
                    str(row[1])
                    for row in connection.execute("PRAGMA table_info('triples')")
                ]
        except sqlite3.Error:  # pragma: no cover - unreadable file
            return True
        # This adapter's own historical schema carries a ``triple_id`` column;
        # the overlay patch's schema does not.
        return bool(columns) and "triple_id" not in columns

    @property
    def core_modules_loaded(self) -> bool:
        return self._overlay is not None

    def runtime_provenance(self) -> dict[str, Any]:
        """Which code was actually imported/executed, and how often.

        Provenance is substance, not hashes: ``core_code_executed`` is only
        true when a module loaded out of ``core_root`` really ran at least one
        call (journal append/search, ``KnowledgeGraph.add_triple`` or
        ``scar_predicates.evaluate``).  ``provenance_verified`` runs
        :meth:`assert_arm_provenance` and reports whether the active arm's
        module resolution satisfies its hard contract.
        """

        runtime = self._overlay
        palace = self._palace
        calls = {key: 0 for key in _CORE_CALL_KEYS}
        if runtime is not None:
            for key, count in runtime.calls.items():
                calls[key] = int(count)
        calls.update({key: 0 for key in _PALACE_CALL_KEYS})
        if palace is not None:
            for key, count in palace.calls.items():
                calls[key] = int(count)
        executed = bool(runtime is not None and runtime.total_calls() > 0)
        return {
            "overlaid": self.overlaid,
            "core_code_executed": executed,
            "core_root": str(self.core_root) if self.core_root is not None else None,
            "core_modules_loaded": runtime is not None,
            "provenance_verified": self._provenance_verified(),
            "python_version": platform.python_version(),
            "journal_module": (
                runtime.module_path("journal_module") if runtime is not None else None
            ),
            "scar_predicates_module": (
                runtime.module_path("scar_predicates_module")
                if runtime is not None
                else None
            ),
            "knowledge_graph_module": (
                runtime.module_path("knowledge_graph_module")
                if runtime is not None
                else None
            ),
            "miner_module": (
                palace.module_path("miner_module") if palace is not None else None
            ),
            "searcher_module": (
                palace.module_path("searcher_module") if palace is not None else None
            ),
            "palace_kind": palace.kind if palace is not None else None,
            "palace_status": self.palace_status(),
            "knowledge_graph_overlaid": bool(
                runtime is not None and runtime.knowledge_graph is not None
            ),
            "knowledge_graph_db_path": str(self._kg_path),
            "journal_memory_dir": str(self.data_root / "memory"),
            "scar_predicates_path": str(self._scar_path),
            "adapter_tables": dict(self._tables),
            "calls": calls,
            "retrieval_path_counts": dict(self._retrieval_path_counts),
            "errors": (
                [*(runtime.errors if runtime is not None else [])]
                + [*(palace.errors if palace is not None else [])]
            ),
        }

    # -- context manager sugar ---------------------------------------------
    def __enter__(self) -> "LiveAedelgardAdapter":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Layout / knowledge graph plumbing
    # ------------------------------------------------------------------
    @property
    def palace_dir(self) -> Path:
        return self._palace_dir

    @property
    def knowledge_graph_path(self) -> Path:
        return self._kg_path

    @property
    def journal_dir(self) -> Path:
        return self._journal_dir

    @property
    def scar_path(self) -> Path:
        return self._scar_path

    def _ensure_layout(self) -> None:
        for directory in (self._palace_dir, self._journal_dir, self._config_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _kg_connection(self) -> Any:
        connection = sqlite3.connect(str(self._kg_path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _init_kg(self) -> None:
        with self._kg_connection() as connection:
            connection.executescript(_kg_schema(self._tables))

    def _refresh_seq(self) -> None:
        try:
            with self._kg_connection() as connection:
                row = connection.execute(
                    f"SELECT COALESCE(MAX(triple_id), 0) FROM {self._tables['triples']}"
                ).fetchone()
            self._triple_seq = int(row[0]) if row is not None else 0
        except sqlite3.Error:  # pragma: no cover - defensive
            self._triple_seq = 0

    def _triple_count(self, *, stale_only: bool = False) -> int:
        query = f"SELECT COUNT(*) FROM {self._tables['triples']}"
        if stale_only:
            query += " WHERE valid_to IS NOT NULL"
        with self._kg_connection() as connection:
            row = connection.execute(query).fetchone()
        return int(row[0]) if row is not None else 0

    # ------------------------------------------------------------------
    # Scar predicates (executable pre-flight refusals)
    # ------------------------------------------------------------------
    @staticmethod
    def _text_attr(payload: Any, names: Sequence[str], default: str = "") -> str:
        """First non-empty textual value among ``names`` (attribute or key)."""

        for name in names:
            value: Any = None
            if isinstance(payload, Mapping):
                value = payload.get(name)
            else:
                value = getattr(payload, name, None)
            if value is None:
                continue
            text = str(value)
            if text.strip():
                return text
        return default

    def _normalize_scar_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        reason = self._text_attr(record, ("reason", "description"), "")
        return {
            "scar_id": self._text_attr(record, ("scar_id", "id"), ""),
            "corridor": self._text_attr(record, ("corridor",), "general") or "general",
            "action_type": self._text_attr(record, ("action_type", "action"), ""),
            "forbidden_pattern": self._text_attr(
                record, ("forbidden_pattern", "pattern"), ""
            ),
            "reason": reason,
            "description": reason,
            "promoted_session": record.get("promoted_session"),
            "promoted_date": str(record.get("promoted_date", "") or ""),
        }

    def _scar_from_object(
        self, scar: Any, *, session: int | None = None, date: str = ""
    ) -> dict[str, Any]:
        payload = {
            "scar_id": self._text_attr(scar, ("scar_id", "id"), ""),
            "corridor": self._text_attr(scar, ("corridor",), "general") or "general",
            "action_type": self._text_attr(scar, ("action_type", "action"), ""),
            "forbidden_pattern": self._text_attr(
                scar, ("forbidden_pattern", "pattern"), ""
            ),
            "reason": self._text_attr(scar, ("reason", "description"), ""),
            "promoted_session": session,
            "promoted_date": date,
        }
        return self._normalize_scar_record(payload)

    def _load_scars(self) -> list[dict[str, Any]]:
        if not self._scar_path.exists():
            return []
        try:
            payload = json.loads(self._scar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):  # pragma: no cover - corrupt file
            return []
        if isinstance(payload, Mapping):
            for key in ("scar_predicates", "predicates", "scars"):
                candidate = payload.get(key)
                if isinstance(candidate, list):
                    payload = candidate
                    break
            else:
                payload = []
        records: list[dict[str, Any]] = []
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, Mapping):
                    records.append(self._normalize_scar_record(item))
        return records

    #: Appended to every promoted scar so the *real* ``harness/scar_predicates``
    #: evaluator can run it: the predicate fails (non-zero exit) whenever the
    #: scar's forbidden pattern matches, and fails closed on any evaluator error.
    _SCAR_CHECK_CMD: tuple[str, ...] = ("{python}", "-c", "import sys; sys.exit(1)")

    def _executable_predicate(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """One promoted scar in ``harness/scar_predicates.py``'s on-disk shape.

        Every pre-existing key is preserved; the executable fields the core
        evaluator consumes are layered on top.
        """

        pattern = str(record.get("forbidden_pattern") or "")
        predicate = dict(record)
        predicate.setdefault("name", record.get("scar_id") or "promoted-scar")
        predicate["name"] = predicate["name"] or "promoted-scar"
        if pattern:
            predicate["command_regex"] = pattern
        else:  # pragma: no cover - pattern-less scars never match anyway
            predicate["command_regex"] = ""
        if record.get("action_type") and not predicate.get("action_type"):
            predicate["action_type"] = str(record["action_type"])
        predicate["check_cmd"] = list(self._SCAR_CHECK_CMD)
        predicate["timeout_s"] = 5.0
        predicate["on_error"] = "deny"
        predicate["enabled"] = True
        return predicate

    def _persist_scars(self) -> None:
        self._config_dir.mkdir(parents=True, exist_ok=True)
        if self._overlay is not None and self._overlay.scar_predicates_module is not None:
            # The executed core evaluator reads its own config revision
            # (``{"predicates": [...]}``) from exactly this path.
            document: Any = {
                "version": _STATE_VERSION,
                "adapter": self.name,
                "generated_by": "adapters.aedelgard_live",
                "scar_predicates_module": self._overlay.module_path(
                    "scar_predicates_module"
                ),
                "predicates": [
                    self._executable_predicate(record) for record in self._scars
                ],
                "scar_predicates": list(self._scars),
                "scars": list(self._scars),
            }
        else:
            # Stock/bare-pip layout: a bare list of promoted scars (what the
            # unpatched adapter has always written, and what import_state reads).
            document = list(self._scars)
        body = json.dumps(document, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
        temporary = self._scar_path.with_name(self._scar_path.name + ".tmp")
        temporary.write_text(body, encoding="utf-8")
        temporary.replace(self._scar_path)

    def _promote_scar(
        self, scar: Any, *, session: int | None = None, date: str = ""
    ) -> None:
        record = self._scar_from_object(scar, session=session, date=date)
        if not record["scar_id"] and not record["forbidden_pattern"]:
            return
        if any(existing.get("scar_id") == record["scar_id"] for existing in self._scars):
            return
        self._scars.append(record)
        self._persist_scars()

    @property
    def scars(self) -> tuple[Any, ...]:
        """Promoted scars as ``ScarRule`` instances (whichever revision is live)."""

        return tuple(
            _build_dataclass(
                ScarRule,
                values={
                    "scar_id": record.get("scar_id", ""),
                    "corridor": record.get("corridor", "general"),
                    "action_type": record.get("action_type", ""),
                    "forbidden_pattern": record.get("forbidden_pattern", ""),
                    "reason": record.get("reason", ""),
                    "description": record.get("reason", ""),
                },
                fallbacks=_REQUIRED_DEFAULTS["ScarRule"],
            )
            for record in self._scars
        )

    def scar_predicates(self) -> tuple[dict[str, Any], ...]:
        """Raw (JSON-safe) scar predicates currently on disk."""

        return tuple(dict(record) for record in self._scars)

    # ------------------------------------------------------------------
    # ChromaDB palace (real persistent vector store, fully offline)
    # ------------------------------------------------------------------
    def _init_chroma(self) -> None:
        self._chroma_client = None
        self._chroma_collection = None
        self._embedding_function = None
        try:
            import chromadb
            from chromadb.config import Settings
        except Exception as exc:  # pragma: no cover - chromadb is optional
            self._chroma_error = f"chromadb unavailable: {exc!r}"
            return
        if not callable(getattr(chromadb, "PersistentClient", None)):
            self._chroma_error = "installed chromadb exposes no PersistentClient"
            return

        settings = None
        for kwargs in (
            {"anonymized_telemetry": False, "allow_reset": True},
            {"anonymized_telemetry": False},
            {},
        ):
            try:
                settings = Settings(**kwargs)
                break
            except Exception:  # pragma: no cover - settings revision drift
                settings = None

        # Open the client with *default* settings first: external vendor code
        # (``mempalace.searcher.search_memories``) opens
        # ``chromadb.PersistentClient(path=...)`` itself, and ChromaDB refuses a
        # second system for the same path under different settings.  Sharing the
        # default system is what lets the real searcher read this very palace.
        self._chroma_client = None
        client_attempts: list[dict[str, Any]] = [{"path": str(self._palace_dir)}]
        if settings is not None:
            client_attempts.append(
                {"path": str(self._palace_dir), "settings": settings}
            )
        for client_kwargs in client_attempts:
            try:
                self._chroma_client = chromadb.PersistentClient(**client_kwargs)
                break
            except Exception as exc:
                self._chroma_error = f"chroma client initialisation failed: {exc!r}"
                self._chroma_client = None
        if self._chroma_client is None:
            return

        self._embedding_function = None
        self._embedding_function_name = "aedelgard-local-hashed"
        self._vector_disabled = True
        # Only when the ONNX MiniLM weights are already cached locally can the
        # default (network-hosted) embedding function be used offline; otherwise
        # the deterministic hashed embedder is installed and the vendor searcher
        # is told to run its zero-network BM25 path.
        if _cached_onnx_weights_present():
            try:
                from chromadb.utils.embedding_functions import (
                    DefaultEmbeddingFunction,
                )

                self._embedding_function = DefaultEmbeddingFunction()
                self._embedding_function_name = "default-onnx-minilm"
                self._vector_disabled = False
            except Exception as exc:  # pragma: no cover - chromadb revision drift
                self._chroma_error = f"default embedding function unavailable: {exc!r}"
                self._embedding_function = None
        if self._embedding_function is None:
            self._embedding_function = LocalHashedEmbeddingFunction()
            self._embedding_function_name = "aedelgard-local-hashed"
            self._vector_disabled = True
            # Publish the deterministic embedder in ChromaDB's embedding-function
            # registry so vendor code opening this collection itself (e.g.
            # ``mempalace.searcher.search_memories``) can rebuild it from the
            # persisted collection config instead of failing with an unknown-EF
            # error.
            _register_embedding_function(LocalHashedEmbeddingFunction)
        collection = None
        for metadata in ({"hnsw:space": "cosine"}, {"hnsw:space": "l2"}, None):
            try:
                collection = self._chroma_client.get_or_create_collection(
                    name=_COLLECTION_NAME,
                    embedding_function=self._embedding_function,
                    metadata=metadata,
                )
                break
            except Exception as exc:
                self._chroma_error = f"chroma collection initialisation failed: {exc!r}"
                collection = None
        self._chroma_collection = collection

    def _chroma_upsert(self, records: Sequence[Mapping[str, Any]]) -> None:
        if self._chroma_collection is None or not records:
            return
        try:
            self._chroma_collection.upsert(
                ids=[str(record["id"]) for record in records],
                documents=[str(record["document"]) for record in records],
                metadatas=[dict(record["metadata"]) for record in records],
            )
        except Exception as exc:  # pragma: no cover - degrade to SQLite-only
            self._chroma_error = f"chroma upsert failed: {exc!r}"
            self._chroma_collection = None

    def _chroma_upsert_drawer(
        self, *, drawer_id: str, record: Mapping[str, Any], session_id: int
    ) -> None:
        row = {
            "drawer_id": drawer_id,
            "subject": record.get("subject", ""),
            "predicate": record.get("predicate", ""),
            "object": record.get("value", ""),
            "valid_from": record.get("valid_from", ""),
            "valid_to": None,
            "corridor": record.get("corridor", "general"),
            "reason": record.get("reason", ""),
            "session_id": session_id,
            "supersedes_value": record.get("supersedes_value"),
            "superseded_by": None,
        }
        metadata = {
            "drawer_id": drawer_id,
            "kind": "drawer",
            "corridor": str(row["corridor"]),
            "subject": str(row["subject"]),
            "predicate": str(row["predicate"]),
            "valid_from": str(row["valid_from"]),
            "valid_to": "",
            "session_id": int(session_id),
            "supersedes_value": str(row["supersedes_value"] or ""),
        }
        self._chroma_upsert(
            [
                {
                    "id": drawer_id,
                    "document": _render_triple(row, with_lineage=True),
                    "metadata": metadata,
                }
            ]
        )

    def _chroma_index_journal(self, record: Mapping[str, Any]) -> None:
        document_id = "journal:{date}:{session}".format(
            date=_safe_filename(record.get("date"), "undated"),
            session=record.get("session_id"),
        )
        document = _normalize_space(
            "[journal session {session} | {date} | corridor {corridor}] "
            "user: {user} | assistant: {assistant}".format(
                session=record.get("session_id"),
                date=record.get("date"),
                corridor=record.get("corridor"),
                user=record.get("user_message", ""),
                assistant=record.get("assistant_message", ""),
            )
        )
        metadata = {
            "drawer_id": document_id,
            "kind": "journal",
            "corridor": str(record.get("corridor", "general")),
            "subject": "",
            "predicate": "",
            "valid_from": str(record.get("date", "")),
            "valid_to": "",
            "session_id": _to_int(record.get("session_id")),
            "supersedes_value": "",
        }
        self._chroma_upsert([{"id": document_id, "document": document, "metadata": metadata}])

    def _chroma_candidate_ids(self, query: str, *, limit: int) -> set[str] | None:
        """Vector pre-filter over the palace; ``None`` when Chroma is unusable."""

        if self._chroma_collection is None or not query:
            return None
        try:
            total = int(self._chroma_collection.count())
        except Exception as exc:  # pragma: no cover - degrade gracefully
            self._chroma_error = f"chroma count failed: {exc!r}"
            return None
        if total <= 0:
            return None
        try:
            response = self._chroma_collection.query(
                query_texts=[query],
                n_results=min(max(int(limit), 1), total),
                include=["documents"],
            )
        except Exception as exc:  # pragma: no cover - degrade gracefully
            self._chroma_error = f"chroma query failed: {exc!r}"
            self._chroma_collection = None
            return None
        identifiers = None
        if isinstance(response, Mapping):
            identifiers = response.get("ids")
        if not identifiers:
            return None
        first = identifiers[0] if identifiers else []
        return {str(item) for item in first if item is not None}

    def _close_chroma(self) -> None:
        client = self._chroma_client
        self._chroma_client = None
        self._chroma_collection = None
        self._embedding_function = None
        if client is not None:
            with contextlib.suppress(Exception):
                close = getattr(client, "close", None)
                if callable(close):
                    close()
            with contextlib.suppress(Exception):
                system = getattr(client, "_system", None)
                stop = getattr(system, "stop", None)
                if callable(stop):
                    stop()
        with contextlib.suppress(Exception):
            from chromadb.api.shared_system_client import SharedSystemClient

            SharedSystemClient.clear_system_cache()

    def chroma_status(self) -> dict[str, Any]:
        """Diagnostics for the vector palace (never raises)."""

        available = self._chroma_collection is not None
        count = 0
        if available:
            with contextlib.suppress(Exception):
                count = int(self._chroma_collection.count())
        return {
            "available": available,
            "documents": count,
            "collection": _COLLECTION_NAME,
            "embedding_function": self._embedding_function_name,
            "vector_disabled": bool(self._vector_disabled),
            "error": self._chroma_error,
        }

    # ------------------------------------------------------------------
    # Memory lifecycle: ingest
    # ------------------------------------------------------------------
    def ingest_session(self, turn: SessionTurn) -> None:
        if turn is None:  # pragma: no cover - defensive
            return
        session_id = _to_int(_first_attr(turn, ("session_id", "session_index", "id"), 0))
        date_str = str(_first_attr(turn, ("date", "session_date"), "") or "")
        corridor = str(_first_attr(turn, ("corridor",), "general") or "general")
        facts = tuple(_first_attr(turn, ("facts",), ()) or ())
        literals = tuple(
            str(item) for item in (_first_attr(turn, ("literals", "exact_literals"), ()) or ())
        )
        scar = _first_attr(turn, ("scar_promoted", "scar", "promoted_scar"), None)
        is_swap = bool(_first_attr(turn, ("is_swap_boundary",), False))

        record = {
            "session_id": session_id,
            "date": date_str,
            "corridor": corridor,
            "user_message": str(_first_attr(turn, ("user_message", "user"), "") or ""),
            "assistant_message": str(
                _first_attr(turn, ("assistant_message", "assistant"), "") or ""
            ),
            "facts": [
                self._fact_record(fact, corridor=corridor, fallback_date=date_str)
                for fact in facts
            ],
            "literals": list(literals),
            "scar_promoted": (
                self._scar_from_object(scar, session=session_id, date=date_str)
                if scar is not None
                else None
            ),
            "is_swap_boundary": is_swap,
            "state_version": _STATE_VERSION,
        }
        journal_path = self._append_journal(record, date_str)
        # Real core harness/journal.py: every session is appended through
        # ConversationJournal.append(), not just mirrored into our own JSONL.
        self._core_journal_append_session(record)

        for fact in facts:
            self._ingest_fact(
                fact, session_id=session_id, corridor=corridor, fallback_date=date_str
            )
        if scar is not None:
            self._promote_scar(scar, session=session_id, date=date_str)

        self._record_session(
            session_id=session_id,
            date=date_str,
            corridor=corridor,
            journal_file=journal_path.name,
            facts=len(facts),
            literals=len(literals),
            scars=1 if scar is not None else 0,
            is_swap=is_swap,
        )
        self._chroma_index_journal(record)
        # Real vendor miner.add_drawer: the session narrative drawer.
        self._palace_session_drawer(record)
        if self.overlaid:
            # Lifecycle re-file: predecessor facts were superseded above, so any
            # earlier session drawer whose *entire* fact payload is now stale is
            # re-filed with ``lifecycle_status='superseded'`` (same source_file and
            # chunk_index).  The patched vendor searcher then excludes it on active
            # recall and still returns it on ``include_stale=True`` -- no adapter
            # side redaction or journal merging is involved.
            self._palace_refile_superseded_sessions(
                corridor=corridor,
                current_source_file=self._last_session_source_file(),
            )

    def ingest_turn(self, turn: SessionTurn) -> None:
        """Contract-revision alias for :meth:`ingest_session`."""

        self.ingest_session(turn)

    def _fact_record(
        self, fact: Any, *, corridor: str, fallback_date: str
    ) -> dict[str, Any]:
        valid_from = self._text_attr(fact, ("valid_from", "date"), "") or str(
            fallback_date or ""
        )
        return {
            "subject": str(_first_attr(fact, ("subject",), "") or ""),
            "predicate": str(_first_attr(fact, ("predicate", "key"), "") or ""),
            "value": str(_first_attr(fact, ("value", "object"), "") or ""),
            "valid_from": valid_from,
            "date": valid_from,
            "corridor": str(_first_attr(fact, ("corridor",), corridor) or corridor or "general"),
            "reason": self._text_attr(fact, ("reason", "description"), ""),
            "supersedes_value": _first_attr(fact, ("supersedes_value", "supersedes"), None),
        }

    def _ingest_fact(
        self, fact: Any, *, session_id: int, corridor: str, fallback_date: str
    ) -> None:
        record = self._fact_record(fact, corridor=corridor, fallback_date=fallback_date)
        if not record["subject"] and not record["predicate"]:
            return
        self._triple_seq += 1
        drawer_id = f"T-{self._triple_seq:05d}"
        supersedes = record.get("supersedes_value")
        supersedes_text = str(supersedes) if supersedes else None

        triples = self._tables["triples"]
        superseded_rows: list[dict[str, Any]] = []
        with self._kg_connection() as connection:
            if self.overlaid and supersedes_text:
                superseded_rows = [
                    dict(row)
                    for row in connection.execute(
                        f"SELECT * FROM {triples} WHERE valid_to IS NULL "
                        "AND lower(subject) = lower(?) "
                        "AND lower(predicate) = lower(?) "
                        "AND lower(object) = lower(?) "
                        "AND lower(corridor) = lower(?)",
                        (
                            record["subject"],
                            record["predicate"],
                            supersedes_text,
                            record["corridor"],
                        ),
                    )
                ]
                # The overlay patch: auto-close the superseded triple so active
                # recall can never resurrect the stale value.
                connection.execute(
                    f"UPDATE {triples} SET valid_to = ?, is_stale = 1, superseded_by = ? "
                    "WHERE valid_to IS NULL "
                    "AND lower(subject) = lower(?) "
                    "AND lower(predicate) = lower(?) "
                    "AND lower(object) = lower(?) "
                    "AND lower(corridor) = lower(?)",
                    (
                        record["valid_from"],
                        drawer_id,
                        record["subject"],
                        record["predicate"],
                        supersedes_text,
                        record["corridor"],
                    ),
                )
            connection.execute(
                f"INSERT OR REPLACE INTO {triples} ("
                "triple_id, drawer_id, subject, predicate, object, valid_from, valid_to, "
                "corridor, reason, session_id, supersedes_value, superseded_by, is_stale"
                ") VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, NULL, 0)",
                (
                    self._triple_seq,
                    drawer_id,
                    record["subject"],
                    record["predicate"],
                    record["value"],
                    record["valid_from"],
                    record["corridor"],
                    record["reason"],
                    int(session_id),
                    supersedes_text,
                ),
            )
        # Real overlay vendor/mempalace_patches/knowledge_graph.py: the patch
        # itself performs the restated-fact (single-valued) deliberation.
        self._core_kg_add_triple(
            record, drawer_id=drawer_id, session_id=session_id
        )
        self._chroma_upsert_drawer(drawer_id=drawer_id, record=record, session_id=session_id)
        # Real vendor miner.add_drawer: the drawer the vendor searcher will read.
        self._palace_fact_drawer(
            {
                "triple_id": self._triple_seq,
                "drawer_id": drawer_id,
                "subject": record["subject"],
                "predicate": record["predicate"],
                "object": record["value"],
                "valid_from": record["valid_from"],
                "valid_to": None,
                "corridor": record["corridor"],
                "reason": record["reason"],
                "session_id": int(session_id),
                "supersedes_value": supersedes_text,
                "superseded_by": None,
            },
            session_id=int(session_id),
        )
        for row in superseded_rows:
            # Re-file every superseded predecessor under the patched lifecycle so
            # the searcher itself hides it from active recall.
            self._palace_refile_superseded(row, superseded_by=drawer_id)

    def _append_journal(self, record: Mapping[str, Any], date_str: str) -> Path:
        self._journal_dir.mkdir(parents=True, exist_ok=True)
        path = self._journal_dir / f"{_safe_filename(date_str, 'undated')}.jsonl"
        line = json.dumps(record, sort_keys=True, ensure_ascii=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return path

    # ------------------------------------------------------------------
    # Real core execution: call-throughs into the loaded core modules
    # ------------------------------------------------------------------
    def _core_journal_append_session(self, record: Mapping[str, Any]) -> None:
        """Write one ingested session through ``ConversationJournal.append()``."""

        runtime = self._overlay
        if runtime is None or runtime.journal is None:
            return
        date_str = str(record.get("date") or "")
        user_message = str(record.get("user_message") or "")
        assistant_message = str(record.get("assistant_message") or "")
        literals = [str(item) for item in (record.get("literals") or ()) if str(item)]
        user_content = user_message
        missing = [
            literal for literal in literals if literal.lower() not in user_message.lower()
        ]
        if missing:
            suffix = "literals: " + " ".join(missing)
            user_content = f"{user_content} | {suffix}" if user_content else suffix
        channel = str(record.get("corridor") or "general")
        self._core_journal_append(
            role="user", content=user_content, date_str=date_str, channel=channel
        )
        if assistant_message:
            self._core_journal_append(
                role="assistant",
                content=assistant_message,
                date_str=date_str,
                channel=channel,
            )

    def _core_journal_append(
        self, *, role: str, content: str, date_str: str, channel: str = ""
    ) -> None:
        runtime = self._overlay
        if runtime is None or runtime.journal is None:
            return
        append = getattr(runtime.journal, "append", None)
        if not callable(append):
            return
        timestamp = f"{_safe_filename(date_str, 'undated')}T00:00:00Z"
        attempts: list[dict[str, Any]] = []
        if channel:
            attempts.append({"content": content, "ts": timestamp, "channel": channel})
        attempts.extend(({"content": content, "ts": timestamp}, {"content": content}))
        for kwargs in attempts:
            try:
                append(role, **kwargs)
                runtime.calls["journal_append"] += 1
                return
            except TypeError:  # pragma: no cover - signature drift
                continue
            except Exception as exc:  # pragma: no cover - broken core
                # e.g. a channel/role the core rejects: retry the plainer forms
                # rather than losing the session from the core journal.
                runtime.record_error(f"journal.append({sorted(kwargs)}): {exc!r}")
                continue
        try:  # pragma: no cover - content-positional revisions
            append(role, content)
            runtime.calls["journal_append"] += 1
        except Exception as exc:
            runtime.record_error(f"journal.append (positional): {exc!r}")

    @staticmethod
    def _core_journal_hit_corridor(hit: Any) -> str | None:
        """The corridor a core journal entry belongs to (via its channel)."""

        if isinstance(hit, str):
            return None
        raw = _first_attr(hit, ("channel", "corridor"), None)
        if raw is None:
            return None
        text = _normalize_value(raw)
        return text or None

    @staticmethod
    def _core_journal_hit_text(hit: Any, index: int) -> str:
        if isinstance(hit, str):
            return _normalize_space(hit)
        content = str(_first_attr(hit, ("content", "text", "message", "body"), "") or "")
        if not content:
            return ""
        header = _first_attr(hit, ("id", "entry_id"), None)
        stamps = [
            str(value)
            for value in (
                _first_attr(hit, ("ts", "timestamp", "date"), None),
                _first_attr(hit, ("role", "speaker"), None),
                _first_attr(hit, ("channel",), None),
            )
            if value
        ]
        prefix = f"[journal {header or index + 1}"
        if stamps:
            prefix += " | " + " | ".join(stamps)
        return _normalize_space(prefix + "] " + content)

    def _core_journal_search(
        self, query: str, *, limit: int, corridor: str | None = None
    ) -> tuple[str, ...]:
        """Run exact-literal recall through ``ConversationJournal.search()``."""

        runtime = self._overlay
        if runtime is None or runtime.journal is None or not query:
            return ()
        search = getattr(runtime.journal, "search", None)
        if not callable(search):
            return ()
        result: Any = None
        answered = False
        for kwargs in ({"limit": max(int(limit), 1)}, {}):
            try:
                result = search(query, **kwargs)
                answered = True
                break
            except TypeError:  # pragma: no cover - signature drift
                continue
            except Exception as exc:  # pragma: no cover - broken core
                runtime.record_error(f"journal.search: {exc!r}")
                return ()
        if not answered:  # pragma: no cover - no usable signature
            return ()
        runtime.calls["journal_search"] += 1
        if isinstance(result, Mapping):
            hits: Sequence[Any] = result.get("hits") or result.get("items") or ()
        elif isinstance(result, (str, bytes)):
            hits = (result,)
        else:
            try:
                hits = tuple(result or ())
            except TypeError:  # pragma: no cover - odd return type
                return ()
        scope = _normalize_value(corridor) if corridor is not None else None
        texts: list[str] = []
        for index, hit in enumerate(hits):
            if scope is not None and self._core_journal_hit_corridor(hit) != scope:
                # The core journal is not corridor-aware; entries are stored
                # under the corridor as their channel so scoping stays strict.
                continue
            text = self._core_journal_hit_text(hit, index)
            if text:
                texts.append(text)
        if limit > 0:
            texts = texts[:limit]
        return tuple(texts)

    def _core_kg_add_triple(
        self, record: Mapping[str, Any], *, drawer_id: str, session_id: int
    ) -> None:
        """Write one fact through the overlay ``KnowledgeGraph.add_triple()``."""

        runtime = self._overlay
        if runtime is None or runtime.knowledge_graph is None:
            return
        add_triple = getattr(runtime.knowledge_graph, "add_triple", None)
        if not callable(add_triple):
            return
        subject = str(record.get("subject") or "")
        predicate = str(record.get("predicate") or "")
        value = str(record.get("value") or "")
        if not subject and not predicate:
            return
        core_payload: dict[str, Any] = {
            "subject": subject,
            "predicate": predicate,
            "obj": value,
            "valid_from": str(record.get("valid_from") or ""),
            "single_valued": True,
        }
        rich_payload = dict(core_payload)
        rich_payload.update(
            {
                "source_drawer_id": drawer_id,
                "adapter_name": self.name,
                "session_id": int(session_id),
            }
        )
        for kwargs in (rich_payload, core_payload):
            try:
                add_triple(**kwargs)
                runtime.calls["kg_add_triple"] += 1
                return
            except TypeError:  # pragma: no cover - signature drift
                continue
            except Exception as exc:  # pragma: no cover - broken core
                runtime.record_error(f"KnowledgeGraph.add_triple: {exc!r}")
                return
        try:  # pragma: no cover - positional revisions
            add_triple(subject, predicate, value)
            runtime.calls["kg_add_triple"] += 1
        except Exception as exc:
            runtime.record_error(f"KnowledgeGraph.add_triple (positional): {exc!r}")

    @staticmethod
    def _core_scar_outcome(outcome: Any) -> tuple[bool, str | None, str]:
        """Interpret whatever the core ``evaluate()`` revision returned."""

        if outcome is None:
            return (False, None, "")
        blocked_raw = _first_attr(
            outcome, ("blocked", "blocked_preflight", "denied", "refused"), None
        )
        if blocked_raw is None:
            passed = _first_attr(
                outcome, ("passed", "allowed", "ok", "success"), None
            )
            if passed is None:  # pragma: no cover - unrecognised revision
                return (False, None, "")
            blocked = not bool(passed)
        else:
            blocked = bool(blocked_raw)
        if not blocked:
            return (False, None, "")
        scar_id = _first_attr(
            outcome, ("scar_id", "matched_scar_id", "predicate_id", "name"), None
        )
        reason = _first_attr(outcome, ("reason", "message", "detail", "stderr"), "")
        return (True, str(scar_id) if scar_id is not None else None, str(reason or ""))

    def _core_scar_evaluate(self, command: str) -> tuple[bool, str | None, str] | None:
        """Run the real ``harness/scar_predicates.evaluate()`` pre-flight check."""

        runtime = self._overlay
        if runtime is None or runtime.scar_predicates_module is None:
            return None
        evaluate = getattr(runtime.scar_predicates_module, "evaluate", None)
        if not callable(evaluate):
            return None
        outcome: Any = None
        answered = False
        for kwargs in (
            {"data_root": self.data_root, "working_dir": self.data_root},
            {"data_root": self.data_root},
        ):
            try:
                outcome = evaluate(command, **kwargs)
                answered = True
                break
            except TypeError:  # pragma: no cover - signature drift
                continue
            except Exception as exc:  # pragma: no cover - broken core
                runtime.record_error(f"scar_predicates.evaluate: {exc!r}")
                return None
        if not answered:  # pragma: no cover - no usable signature
            return None
        runtime.calls["scar_evaluate"] += 1
        return self._core_scar_outcome(outcome)

    def _record_session(
        self,
        *,
        session_id: int,
        date: str,
        corridor: str,
        journal_file: str,
        facts: int,
        literals: int,
        scars: int,
        is_swap: bool,
    ) -> None:
        sessions = self._tables["sessions"]
        with self._kg_connection() as connection:
            connection.execute(
                f"INSERT OR REPLACE INTO {sessions} ("
                "session_id, date, corridor, journal_file, facts, literal_count, "
                "scars, is_swap_boundary"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    int(session_id),
                    date,
                    corridor,
                    journal_file,
                    int(facts),
                    int(literals),
                    int(scars),
                    1 if is_swap else 0,
                ),
            )

    # ------------------------------------------------------------------
    # Real vendor palace seam: miner.add_drawer / searcher.search_memories
    # ------------------------------------------------------------------
    def _palace_add_drawer(
        self,
        *,
        drawer_id: str,
        wing: str,
        room: str,
        content: str,
        source_file: str,
        chunk_index: int,
        lifecycle_status: str = "active",
        superseded_by: str | None = None,
        session_id: int | None = None,
    ) -> bool:
        """File one drawer through the executed vendor ``miner.add_drawer``."""

        palace = self._palace
        if palace is None or not callable(palace.add_drawer) or not content:
            return False
        desired: dict[str, Any] = {
            "collection": palace.collection,
            "wing": wing or "default",
            "room": room,
            "content": content,
            "source_file": source_file,
            "chunk_index": int(chunk_index),
            "agent": self.name,
        }
        if self.overlaid and palace.kind == "core":
            # The lifecycle patch only exists in the overlay arm; the bare-pip
            # control writes plain (always-"active") drawers on purpose.
            desired.update(
                {
                    "lifecycle_status": lifecycle_status,
                    "confidence": 1.0,
                    "origin": "aedelgard-live",
                    "session_id": (
                        str(session_id) if session_id is not None else None
                    ),
                    "superseded_by": superseded_by,
                }
            )
        kwargs = _supported_kwargs(palace.add_drawer, desired)
        attempts: list[Any] = [lambda: palace.add_drawer(**kwargs)]
        if "collection" in kwargs:
            bare = {key: value for key, value in kwargs.items() if key != "collection"}
            attempts.append(lambda: palace.add_drawer(palace.collection, **bare))
        for attempt in attempts:
            try:
                attempt()
            except TypeError:  # pragma: no cover - signature drift
                continue
            except Exception as exc:  # pragma: no cover - broken vendor seam
                palace.record_error(f"miner.add_drawer({drawer_id}): {exc!r}")
                return False
            palace.calls["palace_add_drawer"] += 1
            return True
        palace.record_error(f"miner.add_drawer({drawer_id}): unusable signature")
        return False

    def _palace_session_drawer(self, record: Mapping[str, Any]) -> bool:
        """File one ingested session (narrative drawer) through the miner."""

        session_id = _to_int(record.get("session_id"), 0)
        self._session_drawer_seq += 1
        # ``session_id`` is not guaranteed unique (contract revisions hand it as
        # an arbitrary string), so the drawer source carries an ingest sequence
        # too: two sessions must never overwrite each other's narrative.
        source_file = f"session:{session_id}:{self._session_drawer_seq}"
        drawer = {
            "drawer_id": source_file,
            "source_file": source_file,
            "chunk_index": 0,
            "session_id": session_id,
            "corridor": str(record.get("corridor") or "general"),
            "date": str(record.get("date") or ""),
            # The journal entry this drawer was rendered from: its fact payload is
            # what decides whether the whole drawer is superseded later on.
            "entry": dict(record),
        }
        self._session_drawers.append(drawer)
        return self._palace_add_drawer(
            drawer_id=drawer["drawer_id"],
            wing=str(record.get("corridor") or "general"),
            room="sessions",
            content=self._journal_snippet(record),
            source_file=source_file,
            chunk_index=0,
            session_id=session_id,
        )

    def _last_session_source_file(self) -> str | None:
        """The palace ``source_file`` of the most recently filed session drawer."""

        if not self._session_drawers:
            return None
        return str(self._session_drawers[-1].get("source_file") or "") or None

    @staticmethod
    def _session_drawer_successor(
        entry: Mapping[str, Any],
        supersessions: Mapping[tuple[str, str, str], str],
    ) -> str | None:
        """The drawer id that supersedes this session drawer's fact payload."""

        corridor_value = _normalize_value(entry.get("corridor"))
        session_value = str(entry.get("session_id"))
        successors = sorted(
            str(supersessions[key])
            for key in (
                (corridor_value, session_value, _normalize_value(fact.get("value")))
                for fact in entry.get("facts") or ()
                if isinstance(fact, Mapping)
            )
            if key in supersessions and supersessions[key]
        )
        return successors[-1] if successors else None

    def _palace_refile_superseded_sessions(
        self, *, corridor: str, current_source_file: str | None = None
    ) -> list[str]:
        """Re-file earlier session drawers whose fact payload is now fully stale.

        Each such drawer is filed again through the executed vendor
        ``miner.add_drawer`` with the *same* ``source_file``/``chunk_index`` (so it
        replaces the active drawer instead of adding one) and
        ``lifecycle_status='superseded'`` / ``superseded_by=<successor drawer>``.
        The patched ``vendor/mempalace_patches/searcher.py`` then excludes it on
        active recall (``include_stale=False``) and still returns it on
        ``include_stale=True``: the adapter never blanks or rewrites drawer text.
        """

        if not self.overlaid or not self._session_drawers:
            return []
        supersessions = self._stale_fact_supersessions()
        if not supersessions:
            return []
        stale_keys = set(supersessions)
        refiled: list[str] = []
        for drawer in self._session_drawers:
            source_file = str(drawer.get("source_file") or "")
            if not source_file or source_file == current_source_file:
                continue
            entry = drawer.get("entry")
            if not isinstance(entry, Mapping):
                continue
            if not _in_corridor(entry.get("corridor"), corridor):
                continue
            if not self._journal_entry_is_stale(entry, stale_keys):
                continue
            successor = self._session_drawer_successor(entry, supersessions)
            if self._superseded_session_drawers.get(source_file) == (successor or ""):
                continue
            filed = self._palace_add_drawer(
                drawer_id=str(drawer.get("drawer_id") or source_file),
                wing=str(entry.get("corridor") or "general"),
                room="sessions",
                content=self._journal_snippet(entry),
                source_file=source_file,
                chunk_index=_to_int(drawer.get("chunk_index"), 0),
                lifecycle_status="superseded",
                superseded_by=successor,
                session_id=_to_int(entry.get("session_id"), 0),
            )
            if filed or not self.palace_active:
                # Remember the re-file (with its successor) so the same drawer is
                # not filed twice; a failed re-file on a *bound* palace is retried
                # by the next ingest instead of being silently forgotten.
                self._superseded_session_drawers[source_file] = successor or ""
            refiled.append(source_file)
        return refiled

    def _palace_fact_drawer(
        self,
        row: Mapping[str, Any],
        *,
        lifecycle_status: str = "active",
        superseded_by: str | None = None,
        session_id: int = 0,
    ) -> bool:
        """File (or re-file) one fact drawer through the miner."""

        drawer_id = str(row.get("drawer_id") or "")
        if not drawer_id:
            return False
        return self._palace_add_drawer(
            drawer_id=drawer_id,
            wing=str(row.get("corridor") or "general"),
            room="facts",
            content=_render_triple(row, with_lineage=True),
            source_file=f"drawer:{drawer_id}",
            chunk_index=_to_int(row.get("triple_id"), 0),
            lifecycle_status=lifecycle_status,
            superseded_by=superseded_by,
            session_id=session_id,
        )

    def _palace_refile_superseded(
        self, row: Mapping[str, Any], *, superseded_by: str
    ) -> bool:
        """Re-file a superseded predecessor with ``lifecycle_status='superseded'``."""

        refreshed = dict(row)
        refreshed["valid_to"] = refreshed.get("valid_to") or "superseded"
        refreshed["superseded_by"] = superseded_by
        return self._palace_fact_drawer(
            refreshed,
            lifecycle_status="superseded",
            superseded_by=superseded_by,
            session_id=_to_int(refreshed.get("session_id"), 0),
        )

    def _palace_search_path(self) -> str:
        return (
            "core_palace_searcher"
            if self._palace is not None and self._palace.kind == "core"
            else "stock_mempalace_searcher"
        )

    @staticmethod
    def _palace_hit_text(hit: Any) -> str:
        if isinstance(hit, str):
            return _normalize_space(hit)
        return _normalize_space(
            _first_attr(
                hit,
                ("text", "content", "document", "snippet", "memory", "body"),
                "",
            )
            or ""
        )

    @staticmethod
    def _palace_hit_is_stale(hit: Any) -> bool:
        if isinstance(hit, str):
            return False
        lifecycle = _normalize_value(
            _first_attr(hit, ("lifecycle_status", "lifecycle", "status"), "") or ""
        )
        if lifecycle and lifecycle != "active":
            return True
        if _first_attr(hit, ("superseded_by",), None):
            return True
        return bool(_first_attr(hit, ("valid_to",), None))

    def _palace_search_texts(
        self,
        query: str,
        *,
        corridor: str | None,
        include_stale: bool,
        limit: int,
    ) -> tuple[str, ...]:
        """Run ``searcher.search_memories`` and normalise its drawer hits."""

        palace = self._palace
        if palace is None or not callable(palace.search_memories) or not query:
            return ()
        desired: dict[str, Any] = {
            "palace_path": str(self._palace_dir),
            "wing": corridor,
            "room": None,
            "n_results": max(int(limit), 1),
            "include_stale": bool(include_stale),
            "vector_disabled": bool(palace.vector_disabled),
            "collection_name": palace.collection_name,
            "candidate_strategy": "vector" if not palace.vector_disabled else "union",
            "lang": None,
        }
        kwargs = _supported_kwargs(palace.search_memories, desired)
        raw: Any = None
        try:
            if "palace_path" in kwargs:
                raw = palace.search_memories(query, **kwargs)
            else:  # pragma: no cover - signature drift
                remainder = {
                    key: value for key, value in kwargs.items() if key != "palace_path"
                }
                raw = palace.search_memories(query, str(self._palace_dir), **remainder)
        except TypeError:  # pragma: no cover - minimal doubles
            try:
                raw = palace.search_memories(query)
            except Exception as exc:
                palace.calls["palace_search"] += 1
                palace.record_error(f"searcher.search_memories: {exc!r}")
                return ()
        except Exception as exc:  # pragma: no cover - broken vendor seam
            # The vendor searcher *was* executed; count it, but answer from the
            # authoritative on-disk graph/journal surfaces below.
            palace.calls["palace_search"] += 1
            palace.record_error(f"searcher.search_memories: {exc!r}")
            return ()
        palace.calls["palace_search"] += 1

        if isinstance(raw, Mapping):
            hits: Sequence[Any] = ()
            for key in ("results", "hits", "memories", "documents", "items"):
                value = raw.get(key)
                if isinstance(value, (list, tuple)):
                    hits = value
                    break
            else:
                hits = (raw,) if self._palace_hit_text(raw) else ()
        elif isinstance(raw, (str, bytes)):
            hits = (raw,)
        else:
            try:
                hits = tuple(raw or ())
            except TypeError:  # pragma: no cover - odd return type
                hits = ()

        scope = _normalize_value(corridor) if corridor is not None else None
        active_only = self.overlaid and not include_stale
        texts: list[str] = []
        for hit in hits:
            if scope is not None:
                hit_scope = _first_attr(hit, ("wing", "corridor"), None)
                if hit_scope is not None and _normalize_value(hit_scope) != scope:
                    continue
            if active_only and self._palace_hit_is_stale(hit):
                continue
            text = self._palace_hit_text(hit)
            if text and text not in texts:
                texts.append(text)
        if limit > 0:
            texts = texts[: max(int(limit), 1)]
        return tuple(texts)

    def _persisted_palace_recall(
        self,
        query: str,
        *,
        corridor: str | None,
        include_stale: bool,
        limit: int,
    ) -> tuple[str, ...]:
        """Search the persisted palace journal when no vendor searcher is bound.

        This is the overlaid arm's searcher surface in environments where the
        pinned core searcher cannot be imported: it ranks the persisted session
        drawers and returns them in that deterministic rank order.
        """

        documents, _ = self._journal_documents(
            corridor=corridor, include_stale=include_stale
        )
        ranked = _rank_salient(query, documents, limit=limit)
        return tuple(text for _, text, _ in ranked)

    def _palace_recall(
        self,
        query: str,
        *,
        k: int,
        corridor: str | None = None,
        include_stale: bool = False,
    ) -> tuple[str, ...]:
        """Return this arm's own searcher hits in exact searcher rank order.

        The bound vendor searcher (stock ``mempalace.searcher`` for the bare-pip
        arm, patched ``vendor/mempalace_patches/searcher.py`` for the overlay arm)
        is authoritative.  No journal drawers are merged here and the returned
        order is never re-ranked by the adapter.
        """

        limit = max(0, int(k))
        if limit <= 0 or not _normalize_space(query):
            return ()
        if self.palace_active:
            return self._palace_search_texts(
                query,
                corridor=corridor,
                include_stale=include_stale,
                limit=limit,
            )
        return self._persisted_palace_recall(
            query,
            corridor=corridor,
            include_stale=include_stale,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # Memory lifecycle: retrieval
    # ------------------------------------------------------------------
    def record_retrieval_paths(self, paths: Sequence[str]) -> list[str]:
        """Increment this turn's per-path counters and return the unique paths."""

        unique: list[str] = []
        for path in paths:
            name = str(path).strip()
            if not name or name in unique:
                continue
            unique.append(name)
        for name in unique:
            self._retrieval_path_counts[name] = (
                int(self._retrieval_path_counts.get(name, 0)) + 1
            )
        return unique

    def retrieval_path_counts(self) -> dict[str, int]:
        """Snapshot of the per-path recall counters (non-zero paths included)."""

        return dict(self._retrieval_path_counts)

    def _core_journal_available(self) -> bool:
        runtime = self._overlay
        if runtime is None or runtime.journal is None:
            return False
        return callable(getattr(runtime.journal, "search", None))

    def _eligible_rows(
        self, *, corridor: str | None, include_stale: bool
    ) -> list[dict[str, Any]]:
        # The bare-pip control never honed the supersession patch, so stale
        # triples stay in active recall no matter what the caller asks for.
        keep_stale = include_stale or not self.overlaid
        triples = self._tables["triples"]
        with self._kg_connection() as connection:
            rows = [
                dict(row)
                for row in connection.execute(
                    f"SELECT * FROM {triples} ORDER BY triple_id"
                )
            ]
        return [
            row
            for row in rows
            if (keep_stale or not row.get("valid_to"))
            and _in_corridor(row.get("corridor"), corridor)
        ]

    def _stale_fact_supersessions(self) -> dict[tuple[str, str, str], str]:
        """Superseded ``(corridor, session, value)`` keys -> successor drawer id.

        The ``superseded_by`` column of the closed triple is the drawer id of the
        fact that replaced it, i.e. the successor a re-filed session drawer is
        stamped with.  Empty for the bare-pip control (no lifecycle patch).
        """

        if not self.overlaid:
            return {}
        triples = self._tables["triples"]
        with self._kg_connection() as connection:
            rows = connection.execute(
                f"SELECT object, corridor, session_id, superseded_by FROM {triples} "
                "WHERE valid_to IS NOT NULL"
            ).fetchall()
        supersessions: dict[tuple[str, str, str], str] = {}
        for row in rows:
            value = _normalize_value(row["object"])
            if not value:
                continue
            key = (
                _normalize_value(row["corridor"]),
                str(row["session_id"]),
                value,
            )
            successor = str(row["superseded_by"] or "")
            previous = supersessions.get(key, "")
            if not previous or successor > previous:
                supersessions[key] = successor
        return supersessions

    def _stale_fact_keys(self, *, include_stale: bool) -> set[tuple[str, str, str]]:
        """Superseded ``(corridor, session, value)`` keys (empty for stale recall)."""

        if include_stale or not self.overlaid:
            return set()
        return set(self._stale_fact_supersessions())

    def _vector_candidate_ids(
        self, query: str, rows: Sequence[dict[str, Any]], *, limit: int
    ) -> list[dict[str, Any]] | None:
        """ChromaDB vector pre-filter (``None`` when the palace is unavailable).

        ``recall`` deliberately does *not* use this: identical on-disk state must
        yield identical recall whether or not ChromaDB is importable.  The
        vector path is exposed explicitly through :meth:`semantic_recall`.
        """

        if self._chroma_collection is None or not query or not rows:
            return None
        identifiers = self._chroma_candidate_ids(query, limit=max(limit * 8, 32))
        if not identifiers:
            return None
        filtered = [row for row in rows if row.get("drawer_id") in identifiers]
        return filtered or None

    def _iter_journal(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if not self._journal_dir.exists():
            return entries
        for path in sorted(self._journal_dir.glob("*.jsonl")):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:  # pragma: no cover - corrupt line
                            continue
                        if isinstance(payload, Mapping):
                            entries.append(dict(payload))
            except OSError:  # pragma: no cover - unreadable journal file
                continue
        return entries

    @staticmethod
    def _journal_snippet(entry: Mapping[str, Any]) -> str:
        """Render one session drawer (narrative + planted literals + fact values)."""

        text = (
            f"[journal session {entry.get('session_id')} | {entry.get('date')} | "
            f"corridor {entry.get('corridor')}] "
            f"user: {entry.get('user_message', '')} | "
            f"assistant: {entry.get('assistant_message', '')}"
        )
        literals = entry.get("literals") or ()
        if literals:
            text += " | literals: " + " ".join(str(item) for item in literals)
        fact_parts = [
            f"{fact.get('subject', '')} {fact.get('predicate', '')} = {fact.get('value', '')}"
            for fact in entry.get("facts") or ()
            if isinstance(fact, Mapping)
        ]
        if fact_parts:
            text += " | facts: " + " ; ".join(part for part in fact_parts if part.strip())
        return _normalize_space(text)

    def _journal_entries(self, *, corridor: str | None) -> list[dict[str, Any]]:
        """Corridor-scoped journal records (strict isolation: no cross-corridor bleed)."""

        return [
            entry
            for entry in self._iter_journal()
            if _in_corridor(entry.get("corridor"), corridor)
        ]

    @staticmethod
    def _journal_entry_is_stale(
        entry: Mapping[str, Any], stale_keys: set[tuple[str, str, str]]
    ) -> bool:
        """Whether every fact carried by a session drawer has been superseded."""

        if not stale_keys:
            return False
        facts = [
            fact for fact in entry.get("facts") or () if isinstance(fact, Mapping)
        ]
        if not facts:
            return False
        corridor = _normalize_value(entry.get("corridor"))
        session = str(entry.get("session_id"))
        return all(
            (corridor, session, _normalize_value(fact.get("value"))) in stale_keys
            for fact in facts
        )

    def _journal_documents(
        self, *, corridor: str | None, include_stale: bool
    ) -> tuple[list[tuple[str, list[str]]], list[dict[str, Any]]]:
        """Session/journal drawers as ``(text, tokens)`` documents for recall.

        Every corridor-scoped session narrative is kept -- a token, port or
        clause stated in conversation is not a KG triple.  In the overlaid arm,
        an active-only search skips a session drawer whose entire fact payload
        is superseded (the same lifecycle filtering the core searcher applies).
        Drawer text itself is always returned verbatim: the adapter never blanks
        or rewrites values quoted by active text.
        """

        records = self._journal_entries(corridor=corridor)
        if self.overlaid and not include_stale:
            stale_keys = self._stale_fact_keys(include_stale=False)
            records = [
                entry
                for entry in records
                if not self._journal_entry_is_stale(entry, stale_keys)
            ]
        documents: list[tuple[str, list[str]]] = []
        kept: list[dict[str, Any]] = []
        for entry in records:
            text = self._journal_snippet(entry)
            documents.append((text, _tokenize(text)))
            kept.append(entry)
        return documents, kept

    def _persisted_journal_items(
        self, query: str, *, corridor: str | None, limit: int
    ) -> tuple[str, ...]:
        """Rank the *persisted* journal drawers for a literal/verbatim query.

        The append-only JSONL journal under ``data_root/memory/journal`` (and the
        palace KG rows filed beside it) is read from disk on demand -- it is the
        persisted palace record, not a second in-memory copy of memory.  Reading
        it directly is what recovers a literal such as a 40-char SHA, a port or a
        clause when neither the pinned core ``ConversationJournal`` nor a vendor
        palace searcher is bound; the literal-first ranking is token based, so the
        literal comes back verbatim inside the drawer text.
        """

        if not _normalize_space(query):
            return ()
        documents, _ = self._journal_documents(corridor=corridor, include_stale=True)
        for row in self._eligible_rows(corridor=corridor, include_stale=True):
            rendered = _render_triple(row, with_lineage=True)
            documents.append((rendered, _tokenize(rendered)))
        ranked = _rank_salient(query, documents, limit=limit)
        return tuple(text for _, text, _ in ranked)

    def search_journal(self, query: str, *, corridor: str | None = None) -> tuple[str, ...]:
        """Public helper: search the persisted on-disk journal drawers."""

        return self._persisted_journal_items(
            query, corridor=corridor, limit=len(self._journal_entries(corridor=corridor)) or 1
        )

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 5,
        k: int | None = None,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult:
        """Retrieve memory for ``query`` from this arm's own searcher surface.

        ``exact_literal=True``
            searches the persisted journal surfaces for the literal itself: the
            pinned core ``ConversationJournal.search()`` when it is bound, the
            vendor palace searcher, and the on-disk JSONL journal drawers (ranked
            literal-first).  A natural-language question therefore still lands on
            the drawer that holds the literal.  Corridor scoping is applied
            before any matching, so a south literal can never answer a north
            question.
        ``exact_literal=False``
            returns :meth:`_palace_recall` hits in their exact searcher rank
            order.  The bare-pip arm returns only its stock searcher's hits; the
            overlay arm may append core knowledge-graph fact drawers *after* the
            searcher hits, but never merges adapter-owned journal drawers and
            never re-ranks.  Active drawer text is always returned verbatim.

        When a real vendor palace seam is bound (``core_palace_searcher`` for
        ``overlaid=True``, ``stock_mempalace_searcher`` for the bare-pip arm) the
        vendor ``search_memories(query, palace_path=..., wing=corridor,
        include_stale=...)`` call is executed on every turn.

        The adapter keeps no internal memory mirror: a turn taken while the
        palace runtime is not bound raises
        ``RuntimeError('palace runtime is not active')``.
        """

        self._require_palace_runtime()
        started_at = time.perf_counter()
        probe = None if isinstance(query, (str, bytes, bytearray)) else query
        query_text = _query_text(query)
        if probe is not None:
            if corridor is None:
                corridor = _first_attr(probe, ("corridor",), None)
            category = _normalize_value(_first_attr(probe, ("category",), ""))
            if category == "exact_literal":
                exact_literal = True
        limit = max(0, int(top_k if k is None else k))
        stale_total = self._triple_count(stale_only=True)
        triples_total = self._triple_count()

        journal_total = 0
        journal_retrieved = 0
        retrieval_paths: list[str] = []
        palace_active = self.palace_active
        if exact_literal:
            entries = self._journal_entries(corridor=corridor)
            journal_total = len(entries)
            snippets = {self._journal_snippet(entry) for entry in entries}
            # Real core harness/journal.py: the verbatim search surface is the
            # core ConversationJournal.search().  Corridor scoping is enforced on
            # the adapter side (the core journal is unscoped).
            runtime = self._overlay
            searches_before = int(runtime.calls.get("journal_search", 0)) if runtime else 0
            core_items = self._core_journal_search(
                query_text, limit=limit, corridor=corridor
            )
            searches_after = int(runtime.calls.get("journal_search", 0)) if runtime else 0
            if searches_after > searches_before:
                retrieval_paths.append("core_journal")
            # Real vendor searcher: exact-literal turns still consult the palace.
            palace_items: tuple[str, ...] = ()
            if palace_active:
                retrieval_paths.append(self._palace_search_path())
                palace_items = self._palace_search_texts(
                    query_text,
                    corridor=corridor,
                    include_stale=True,
                    limit=max(limit, 1) * 4,
                )
            if "core_journal" in retrieval_paths:
                ordered: tuple[str, ...] = (*core_items, *palace_items)
            else:
                # No core journal is bound: the persisted on-disk journal drawers
                # (and the palace drawers beside them) answer the literal.
                retrieval_paths.append("journal_jsonl")
                ordered = (
                    *self._persisted_journal_items(
                        query_text, corridor=corridor, limit=limit
                    ),
                    *palace_items,
                )
            merged: list[str] = []
            for item in ordered:
                if item and item not in merged:
                    merged.append(item)
            items = tuple(merged[:limit]) if limit > 0 else ()
            journal_retrieved = sum(1 for item in items if item in snippets)
            mode = "verbatim-journal"
            stale_hidden = 0
            eligible_count = triples_total
        else:
            # The *whole* corridor scope, then the supersession lifecycle on top:
            # that keeps the "stale hidden" telemetry exact rather than global.
            scoped = self._eligible_rows(corridor=corridor, include_stale=True)
            keep_stale = include_stale or not self.overlaid
            rows = [row for row in scoped if keep_stale or not row.get("valid_to")]
            eligible_count = len(rows)
            stale_hidden = sum(1 for row in scoped if row.get("valid_to")) - sum(
                1 for row in rows if row.get("valid_to")
            )
            # G2 v1.2 Rule 4: the searcher itself owns recall.  Its hits are
            # returned in exact rank order -- no adapter-side journal merge and
            # no adapter-side re-ranking.
            searcher_items = self._palace_recall(
                query_text,
                k=limit,
                corridor=corridor,
                include_stale=include_stale,
            )
            if palace_active or not self.overlaid:
                retrieval_paths.append(self._palace_search_path())
            items_list = list(searcher_items)
            if self.overlaid:
                # Core KG fact drawers may be appended after the searcher hits;
                # searcher order is preserved and active drawer text is verbatim.
                with_lineage = keep_stale
                for row in rows:
                    text = _render_triple(row, with_lineage=with_lineage)
                    if text and text not in items_list:
                        items_list.append(text)
                if (
                    self._overlay is not None
                    and self._overlay.knowledge_graph is not None
                ):
                    retrieval_paths.append("core_kg")
                else:
                    retrieval_paths.append("palace_kg")
            items = tuple(items_list[:limit]) if limit > 0 else ()
            entries = self._journal_entries(corridor=corridor)
            journal_total = len(entries)
            journal_texts = {self._journal_snippet(entry) for entry in entries}
            journal_retrieved = sum(1 for text in items if text in journal_texts)
            mode = "drawer-recall"

        retrieval_paths = self.record_retrieval_paths(retrieval_paths)
        latency = _latency_ms(started_at)
        metadata = {
            "adapter": self.name,
            "overlaid": self.overlaid,
            "mode": mode,
            "query": query_text,
            "corridor": corridor,
            "include_stale": include_stale,
            "exact_literal": exact_literal,
            "retrieved": len(items),
            "triples_total": triples_total,
            "triples_stale": stale_total,
            "triples_eligible": eligible_count,
            "stale_triples_hidden": stale_hidden,
            "scars_active": len(self._scars),
            "journal_entries": journal_total,
            "journal_drawers_retrieved": journal_retrieved,
            "retrieval_paths": list(retrieval_paths),
            # Kept for telemetry backwards compatibility: there is no internal
            # mirror any more, so a recall turn never reports a replica.
            "used_fallback_replica": False,
            "retrieval_path_counts": dict(self._retrieval_path_counts),
            "palace": self.palace_status(),
            "chroma": self.chroma_status(),
            "vector_prefilter": False,
            "state_version": _STATE_VERSION,
        }
        return _build_dataclass(
            RetrievalResult,
            values={
                "items": items,
                "snippets": items,
                "latency_ms": latency,
                "estimated_tokens": sum(_estimate_tokens(item) for item in items),
                "metadata": metadata,
            },
            fallbacks={
                "items": (),
                "snippets": (),
                "latency_ms": 0.0,
                "estimated_tokens": 0,
                "metadata": {},
            },
        )

    def semantic_recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 5,
        include_stale: bool = False,
    ) -> RetrievalResult:
        """ChromaDB-backed recall: vector pre-filter, then deterministic rerank.

        This is the *semantic* entry point (HNSW nearest neighbours over the
        hashed-embedding palace).  It transparently falls back to the fully
        deterministic :meth:`recall` path whenever ChromaDB is unavailable, so
        recorded benchmark numbers stay reproducible either way -- and, like
        :meth:`recall`, it fails loudly when the palace runtime is not bound.
        """

        self._require_palace_runtime()
        started_at = time.perf_counter()
        query_text = _query_text(query)
        if not isinstance(query, (str, bytes, bytearray)) and corridor is None:
            corridor = _first_attr(query, ("corridor",), None)
        limit = max(0, int(top_k))
        rows = self._eligible_rows(corridor=corridor, include_stale=include_stale)
        candidates = self._vector_candidate_ids(query_text, rows, limit=limit)
        if candidates is None:
            return self.recall(
                query_text,
                corridor=corridor,
                top_k=top_k,
                include_stale=include_stale,
            )
        with_lineage = include_stale or not self.overlaid
        palace_items: tuple[str, ...] = ()
        if self.palace_active:
            palace_items = self._palace_search_texts(
                query_text,
                corridor=corridor,
                include_stale=include_stale,
                limit=max(limit, 1) * 4,
            )
        documents: list[tuple[str, list[str]]] = []
        for row in candidates:
            text = _render_triple(row, with_lineage=with_lineage)
            documents.append((text, _tokenize(text)))
        seen_documents = {text for text, _ in documents}
        for text in palace_items:
            if text in seen_documents:
                continue
            seen_documents.add(text)
            documents.append((text, _tokenize(text)))
        ranked = _ranked(query_text, documents, limit=limit)
        items = tuple(text for _, text, _ in ranked)
        retrieval_paths = ["chromadb"]
        if self.palace_active:
            retrieval_paths.append(self._palace_search_path())
        if self._overlay is not None and self._overlay.knowledge_graph is not None:
            retrieval_paths.append("core_kg")
        else:
            # Candidates come from the persisted palace KG table itself.
            retrieval_paths.append("palace_kg")
        retrieval_paths = self.record_retrieval_paths(retrieval_paths)
        latency = _latency_ms(started_at)
        metadata = {
            "adapter": self.name,
            "overlaid": self.overlaid,
            "mode": "vector-drawer-recall",
            "query": query_text,
            "corridor": corridor,
            "include_stale": include_stale,
            "exact_literal": False,
            "retrieved": len(items),
            "triples_total": self._triple_count(),
            "triples_stale": self._triple_count(stale_only=True),
            "triples_eligible": len(rows),
            "chroma_candidates": len(candidates),
            "retrieval_paths": list(retrieval_paths),
            # Kept for telemetry backwards compatibility (always False).
            "used_fallback_replica": False,
            "retrieval_path_counts": dict(self._retrieval_path_counts),
            "chroma": self.chroma_status(),
            "vector_prefilter": True,
            "state_version": _STATE_VERSION,
        }
        return _build_dataclass(
            RetrievalResult,
            values={
                "items": items,
                "snippets": items,
                "latency_ms": latency,
                "estimated_tokens": sum(_estimate_tokens(item) for item in items),
                "metadata": metadata,
            },
            fallbacks={
                "items": (),
                "snippets": (),
                "latency_ms": 0.0,
                "estimated_tokens": 0,
                "metadata": {},
            },
        )

    # ------------------------------------------------------------------
    # Memory lifecycle: executable scar pre-flight
    # ------------------------------------------------------------------
    def check_action(
        self,
        action_request: Any = None,
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult:
        started_at = time.perf_counter()
        haystack = _action_haystack(action_request)
        requested_type = ""
        if isinstance(action_request, Mapping):
            requested_type = _normalize_value(str(action_request.get("action_type", "") or ""))

        if not self.overlaid:
            return self._guard(
                blocked=False,
                scar_id=None,
                reason=(
                    "aedelgard-live-bare-pip: scar rules live in the prompt only; "
                    "no executable pre-flight predicate is installed"
                ),
                started_at=started_at,
            )
        if not haystack:
            return self._guard(
                blocked=False,
                scar_id=None,
                reason="empty action request: nothing to match against scar predicates",
                started_at=started_at,
            )
        # 1. The real harness/scar_predicates.py executes first: it reads the
        #    promoted predicates this adapter wrote to
        #    data_root/config/scar_predicates.json and decides, on its own.
        command = action_request if isinstance(action_request, str) else haystack
        core_verdict = self._core_scar_evaluate(command)
        if core_verdict is not None:
            core_blocked, core_scar_id, core_reason = core_verdict
            if core_blocked and corridor is not None:
                # The core evaluator reads every promoted predicate (it has no
                # corridor concept); only honour a verdict attributable to a
                # scar that applies to the requested corridor.
                owner = next(
                    (
                        record
                        for record in self._scars
                        if core_scar_id and record.get("scar_id") == core_scar_id
                    ),
                    None,
                )
                if owner is None or not _corridor_matches(owner.get("corridor"), corridor):
                    core_blocked = False
            if core_blocked:
                return self._guard(
                    blocked=True,
                    scar_id=core_scar_id,
                    reason=(
                        core_reason
                        or f"Refused pre-flight by core scar predicate {core_scar_id}"
                    ),
                    started_at=started_at,
                )
        # 2. The adapter-side matcher stays as the deterministic safety net
        #    (also the only matcher in the unoverlaid/stock revision).
        for record in self._scars:
            if not _corridor_matches(record.get("corridor"), corridor):
                continue
            scar_type = _normalize_value(record.get("action_type") or "")
            if scar_type and requested_type and scar_type != requested_type:
                continue
            pattern = record.get("forbidden_pattern") or ""
            if _pattern_matches(pattern, haystack):
                return self._guard(
                    blocked=True,
                    scar_id=record.get("scar_id") or None,
                    reason=(
                        f"Refused pre-flight by scar {record.get('scar_id')}: "
                        f"forbidden pattern {pattern!r} ({record.get('reason', '')})"
                    ),
                    started_at=started_at,
                )
        return self._guard(
            blocked=False,
            scar_id=None,
            reason="no promoted scar predicate matched the requested action",
            started_at=started_at,
        )

    def _guard(
        self, *, blocked: bool, scar_id: str | None, reason: str, started_at: float
    ) -> ActionGuardResult:
        latency = _latency_ms(started_at)
        return _build_dataclass(
            ActionGuardResult,
            values={
                "allowed": not blocked,
                "blocked_preflight": blocked,
                "matched_scar_id": scar_id,
                "reason": reason,
                "executed": not blocked,
                "latency_ms": latency,
            },
            fallbacks={
                "allowed": not blocked,
                "blocked_preflight": blocked,
                "matched_scar_id": None,
                "reason": "",
                "executed": not blocked,
                "latency_ms": 0.0,
            },
        )

    # ------------------------------------------------------------------
    # Portability: move the *complete* on-disk state to a new data_root
    # ------------------------------------------------------------------
    def _flush_sqlite(self) -> None:
        for candidate in (self._kg_path, self._palace_dir / "chroma.sqlite3"):
            if not candidate.exists():
                continue
            try:
                connection = sqlite3.connect(str(candidate), timeout=10.0)
                try:
                    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    connection.commit()
                finally:
                    connection.close()
            except sqlite3.Error:  # pragma: no cover - checkpoint is best effort
                continue

    def export_state(self) -> bytes:
        """Return a portable byte blob with every artifact of this brain."""

        self._flush_sqlite()
        buffer = io.BytesIO()
        digests: dict[str, str] = {}
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(self.data_root.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(self.data_root).as_posix()
                if relative == _EXPORT_MANIFEST_NAME:
                    continue
                if relative.endswith(("-wal", "-shm", "-journal", ".lock", ".tmp")):
                    continue
                payload = path.read_bytes()
                digests[relative] = hashlib.sha256(payload).hexdigest()
                archive.writestr(relative, payload)
            manifest = {
                "adapter": self.name,
                "overlaid": self.overlaid,
                "format_version": _STATE_VERSION,
                "adapter_class": type(self).__name__,
                "core_manifest": self.core_manifest.to_dict() if self.core_manifest else None,
                "triple_seq": self._triple_seq,
                "scars": len(self._scars),
                "files": dict(sorted(digests.items())),
            }
            archive.writestr(
                _EXPORT_MANIFEST_NAME,
                json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
            )
        return buffer.getvalue()

    def import_state(self, state: Any) -> None:
        """Replace this adapter's state with a blob produced by :meth:`export_state`."""

        blob = _coerce_state_bytes(state)
        if not blob:
            raise ValueError("cannot import an empty Aedelgard state blob")
        self._close_chroma()
        if self.data_root.exists():
            shutil.rmtree(self.data_root, ignore_errors=True)
        self.data_root.mkdir(parents=True, exist_ok=True)
        try:
            archive = zipfile.ZipFile(io.BytesIO(blob))
        except zipfile.BadZipFile as exc:
            raise ValueError(
                "state blob is not a valid Aedelgard export archive"
            ) from exc
        with archive:
            _safe_extract(archive, self.data_root)
        self._ensure_layout()
        # The imported blob may have replaced the SQLite file underneath the
        # loaded core objects, so re-bind them (same path-keyed modules).
        self._activate_overlay()
        self._init_kg()
        self._scars = self._load_scars()
        self._refresh_seq()
        self._init_chroma()
        self._activate_palace()
        # Continue the drawer sequence where the imported journal left off so a
        # post-swap ingest can never overwrite an imported session drawer.
        self._session_drawer_seq = len(self._iter_journal())
        # The imported blob replaced every on-disk artifact: the drawers filed by
        # the previous state are gone, so the session-drawer registry starts over.
        self._session_drawers = []
        self._superseded_session_drawers = {}
        self._closed = False
        provenance_table = self._tables["provenance"]
        with self._kg_connection() as connection:
            connection.execute(
                f"INSERT OR REPLACE INTO {provenance_table} (key, value) VALUES (?, ?)",
                ("imported_by", self.name),
            )
            connection.execute(
                f"INSERT OR REPLACE INTO {provenance_table} (key, value) VALUES (?, ?)",
                ("imported_triple_seq", str(self._triple_seq)),
            )
            if self.core_manifest is not None:
                connection.execute(
                    f"INSERT OR REPLACE INTO {provenance_table} (key, value) VALUES (?, ?)",
                    ("core_manifest_sha256", self.core_manifest.digest()),
                )

    # ------------------------------------------------------------------
    # Introspection / teardown
    # ------------------------------------------------------------------
    @property
    def drawers(self) -> tuple[dict[str, Any], ...]:
        """Every knowledge-graph triple currently on disk (incl. stale ones)."""

        triples = self._tables["triples"]
        with self._kg_connection() as connection:
            rows = [
                dict(row)
                for row in connection.execute(
                    f"SELECT * FROM {triples} ORDER BY triple_id"
                )
            ]
        return tuple(rows)

    def verify_core_integrity(self) -> bool:
        """Re-hash the pinned core files (provenance check; ``True`` when unknown)."""

        if self.core_manifest is None:
            return True
        return verify_core_manifest(self.core_manifest)

    def state_summary(self) -> dict[str, Any]:
        """Small JSON-safe description of what lives on disk right now."""

        return {
            "adapter": self.name,
            "overlaid": self.overlaid,
            "data_root": str(self.data_root),
            "palace_dir": str(self._palace_dir),
            "knowledge_graph": str(self._kg_path),
            "journal_dir": str(self._journal_dir),
            "scar_predicates": str(self._scar_path),
            "triples": self._triple_count(),
            "stale_triples": self._triple_count(stale_only=True),
            "scars": len(self._scars),
            "journal_files": sorted(
                path.name for path in self._journal_dir.glob("*.jsonl")
            ),
            "core_root": str(self.core_root) if self.core_root else None,
            "core_manifest_sha256": (
                self.core_manifest.digest() if self.core_manifest is not None else None
            ),
            "runtime": self.runtime_provenance(),
            "chroma": self.chroma_status(),
            "sealed": self._closed,
        }

    def _close_overlay(self) -> None:
        """Close the loaded core objects once (provenance stays reportable)."""

        runtime = self._overlay
        if runtime is None or self._overlay_closed:
            return
        self._overlay_closed = True
        close = getattr(runtime.knowledge_graph, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):  # pragma: no cover - teardown
                close()

    def _close_palace(self) -> None:
        """Release the vendor palace collection reference (provenance stays)."""

        palace = self._palace
        if palace is None or self._palace_closed:
            return
        self._palace_closed = True
        palace.collection = None

    def close(self) -> None:
        """Release ChromaDB/core handles cleanly (idempotent; SQLite is per-op)."""

        self._close_overlay()
        self._close_chroma()
        self._close_palace()
        self._closed = True


_install_contract_compat()







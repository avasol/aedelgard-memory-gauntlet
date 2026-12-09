"""G3 arm worker: one isolated, strace-wrapped subprocess per memory arm.

Each arm (``A1``/``A2``/``A3`` on the pinned ``aedelgard-core`` dispatcher,
``S1``/``S2`` on the untouched ``mempalace==3.8.0`` MCP tools) executes in its
own child process, so two arms never share a ``HOME``/``TMPDIR``/palace, and the
whole process tree is traced to one strace log by the client (§2.3, §5.3.1).

The child speaks JSON lines on stdin/stdout::

    {"id": 1, "cmd": "call_tool", "tool": "palace_add_drawer", "arguments": {...}}
    {"id": 1, "ok": true, "blocked": false, "result": ..., "raw": "..."}

and also serves ``set_probe_mode``, ``snapshot``, ``rollback`` and ``shutdown``.
Runtime chatter is redirected to stderr, so a vendor log line can never be read
as a protocol reply.

Fail-closed guarantees
----------------------
* A dead backend (missing core / missing ``mempalace`` / ``G3_FORCE_BACKEND_INIT_FAIL``)
  makes the child report a fatal init error, which becomes
  :class:`ArmBackendInitError` (``VOID_BACKEND_INIT_FAILED``) -- never a silent zero.
* No ``strace`` binary aborts the arm: an unaudited run is never allowed.
* An empty or 0-syscall strace log is a *failed* audit (never a pass).
* No provider key reaches the child: its environment is reduced to the isolation
  variables (plus ``PATH``/``PYTHONPATH``) and any API-key-shaped name is dropped.
"""

from __future__ import annotations

import base64
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tracks.g3.audit_writes import _strace_argv, audit_strace_log
from tracks.g3.dispatcher import (
    ARM_CWD_READONLY_MODE,
    ARM_CWD_RESTORED_MODE,
    PROBE_WRITE_BLOCKED_PAYLOAD,
    ArmDispatcher,
    DispatcherBackendError,
    MemorySnapshot,
    _child_environment,
    _prepare_arm_layout,
    discover_core_root,
)

__all__ = ["ArmBackendInitError", "ArmSubprocessClient", "main"]

WORKER_CONFIG_ENV = "G3_ARM_WORKER_CONFIG"
FORCE_INIT_FAIL_ENV = "G3_FORCE_BACKEND_INIT_FAIL"
OVERLAY_FILES: tuple[str, ...] = ("miner.py", "searcher.py", "knowledge_graph.py")
#: The installed ``mempalace`` files a stock arm proves against ``dist-info/RECORD``.
RECORD_FILES: tuple[str, ...] = OVERLAY_FILES
#: ``verification_method`` values reported by :func:`_verify_verified_venv`.
VERIFICATION_METHOD_WHEEL_RECORD = "wheel_record"
VERIFICATION_METHOD_OVERLAY = "overlay_sha256"

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_SECRET_ENV_RE = re.compile(
    r"(API[_-]?KEY|ACCESS[_-]?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|(^|_)KEY$)",
    re.I,
)
_ENV_EXACT = frozenset({
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "TZ", "PYTHONPATH",
    "PYTHONNOUSERSITE", "VIRTUAL_ENV", "LD_LIBRARY_PATH",
    "OMP_NUM_THREADS", "SSL_CERT_FILE", "SSL_CERT_DIR",
})
_ENV_PREFIXES = (
    "LC_", "AEDELGARD_", "G3_", "MEMPALACE_", "PALACE_", "XDG_", "PYTHON", "CHROMA_",
)


class ArmBackendInitError(RuntimeError):
    """The arm subprocess could not initialise its real backend (fail closed)."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_tool_result(raw: Any) -> Any:
    """Best-effort JSON decode of a dispatcher result string."""

    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return raw


def _minimal_child_env(env: Mapping[str, str], keep: Iterable[str] = ()) -> dict[str, str]:
    """Reduce the child environment to isolation variables (and drop secrets)."""

    allow = {str(key) for key in keep}
    return {
        str(key): str(value)
        for key, value in env.items()
        if not _SECRET_ENV_RE.search(str(key))
        and (str(key) in _ENV_EXACT or str(key) in allow or str(key).startswith(_ENV_PREFIXES))
    }


def _share_embedding_cache(layout: Mapping[str, Path]) -> Path | None:
    """Link the host's cached ONNX MiniLM weights into the arm's isolated HOME.

    The stock palace embeds with chromadb's ``ONNXMiniLM_L6_V2``, whose weights
    live under ``$HOME/.cache/chroma``; the arm's ``HOME`` must stay inside its
    own root, so the read-only host cache is linked in (as smoke test v2 did).
    Nothing is downloaded or copied.
    """

    target = Path(layout["home"]) / ".cache" / "chroma"
    if target.exists() or target.is_symlink():
        return target
    candidates: list[Path] = []
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        candidates.append(Path(xdg) / "chroma")
    chroma_cache = os.environ.get("CHROMA_CACHE_DIR", "").strip()
    if chroma_cache:
        candidates.extend([Path(chroma_cache), Path(chroma_cache) / "chroma"])
    model_path = os.environ.get("CHROMA_ONNX_MODEL_PATH", "").strip()
    if model_path:
        candidates.append(Path(model_path).parent.parent)
    home = os.environ.get("HOME", "").strip()
    if home:
        candidates.append(Path(home) / ".cache" / "chroma")
    with contextlib.suppress(Exception):
        candidates.append(Path.home() / ".cache" / "chroma")
    for candidate in candidates:
        if (candidate / "onnx_models").is_dir():
            with contextlib.suppress(OSError):
                target.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(candidate, target)
                return target
    return None


def _is_core_arm(arm: str) -> bool:
    return str(arm).upper().startswith("A")


def _is_within(path: Path | str, root: Path | str) -> bool:
    try:
        resolved_path, resolved_root = Path(path).resolve(), Path(root).resolve()
    except OSError:  # pragma: no cover - defensive
        return False
    return resolved_path == resolved_root or resolved_root in resolved_path.parents


def _sha256_b64url_nopad(data: bytes) -> str:
    """``sha256`` of ``data`` as the urlsafe base64 (no padding) ``RECORD`` uses."""

    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _sha256_file_b64url(path: Path) -> str:
    """Streaming ``sha256`` of one file, encoded exactly like ``dist-info/RECORD``."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")


def _mempalace_distribution() -> Any | None:
    """The installed ``mempalace`` distribution (``None`` when it is not installed)."""

    try:
        from importlib import metadata  # noqa: PLC0415 - stdlib, imported on demand
    except ImportError:  # pragma: no cover - stdlib is always present on 3.13
        return None
    try:
        return metadata.distribution("mempalace")
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # pragma: no cover - a corrupt install cannot be verified
        return None


def _distribution_record_path(dist: Any) -> Path | None:
    """On-disk ``dist-info/RECORD`` of one distribution, if it is readable."""

    dist_path = getattr(dist, "_path", None)
    if dist_path is not None and Path(dist_path).is_dir():
        candidate = Path(dist_path) / "RECORD"
        if candidate.is_file():
            return candidate
    for entry in getattr(dist, "files", None) or ():
        text = str(entry).replace("\\", "/")
        if text == "RECORD" or text.endswith("/RECORD"):
            with contextlib.suppress(Exception):
                candidate = Path(dist.locate_file(entry))
                if candidate.is_file():
                    return candidate
    return None


def _record_digests(dist: Any) -> tuple[dict[str, str], str | None]:
    """``{path: sha256 urlsafe-b64 nopad}`` straight out of the wheel's ``RECORD``.

    Each ``RECORD`` line is CSV: ``path,sha256=<b64url_nopad>,<size>``.  Lines
    without a ``sha256`` digest (``RECORD`` itself, directories) are skipped.  When
    the file cannot be read the distribution's own parsed entries are used, so the
    comparison is still made against the wheel's recorded digests.
    """

    digests: dict[str, str] = {}
    record_path = _distribution_record_path(dist)
    if record_path is not None:
        try:
            text = record_path.read_text(encoding="utf-8", errors="replace")
        except OSError:  # pragma: no cover - unreadable install
            text = ""
        for row in csv.reader(io.StringIO(text)):
            if len(row) < 2:
                continue
            relative = str(row[0]).replace("\\", "/")
            algorithm, _, value = str(row[1]).partition("=")
            if algorithm.strip().lower() != "sha256" or not value.strip():
                continue
            digests[relative] = value.strip()
    if digests:
        return digests, str(record_path)
    for entry in getattr(dist, "files", None) or ():
        hashed = getattr(entry, "hash", None)
        mode = str(getattr(hashed, "mode", "") or "").lower()
        value = str(getattr(hashed, "value", "") or "")
        if mode == "sha256" and value:
            digests[str(entry).replace("\\", "/")] = value
    return digests, str(record_path) if record_path is not None else None


def _record_digest_for(digests: Mapping[str, str], name: str) -> tuple[str | None, str | None]:
    """The ``RECORD`` path and digest of ``mempalace/<name>`` (contract match rule)."""

    wanted = f"mempalace/{name}"
    if wanted in digests:
        return wanted, digests[wanted]
    for path, value in digests.items():
        if path == wanted or path.endswith(f"/{wanted}") or path.endswith(wanted):
            return path, value
    return None, None


def _verify_verified_venv(arm: str, core_root: Path | None) -> dict[str, Any]:
    """Check that this interpreter's ``mempalace`` is the contracted install.

    Aedelgard arms (``A1``/``A2``/``A3``) must have the core checkout's
    ``vendor/mempalace_patches/`` files physically copied over ``site-packages``;
    stock arms (``S1``/``S2``) must run the **untouched wheel**, which is proven
    directly against the wheel's own ``dist-info/RECORD`` SHA-256 digests (urlsafe
    base64 without padding) -- no core checkout, and therefore no
    ``AEDELGARD_CORE_ROOT``, is needed to verify a stock venv.

    The report always carries ``verified`` (the verdict), ``verification_method``
    (``"wheel_record"`` for stock arms, ``"overlay_sha256"`` for core arms),
    ``record_checked_files`` (the stock files proven against ``RECORD``) and
    ``errors`` (every reason ``verified`` is ``False``).
    """

    report: dict[str, Any] = {
        "arm": arm, "required": True, "checked": False, "verified": False,
        "verification_method": None, "package_dir": None, "package_version": None,
        "core_root": str(core_root) if core_root else None,
        "overlay_sha256": {}, "overlay_checked_files": [],
        "record_path": None, "record_sha256": {}, "record_checked_files": [],
        "errors": [],
    }
    errors: list[str] = report["errors"]
    spec = importlib.util.find_spec("mempalace")
    locations = list(getattr(spec, "submodule_search_locations", None) or [])
    if spec is None or not locations:
        errors.append("mempalace is not importable; the arm venv cannot be verified")
        return report
    package_dir = Path(locations[0])
    report["package_dir"] = str(package_dir)
    expected: dict[str, str] = {}
    if core_root is not None:
        root = Path(core_root)
        for name in OVERLAY_FILES:
            source = root / "vendor" / "mempalace_patches" / name
            if source.is_file():
                expected[name] = _sha256_file(source)
    report["overlay_sha256"] = dict(expected)

    if _is_core_arm(arm):
        # -- Aedelgard arms: the core overlay must be physically in place ------
        report["verification_method"] = VERIFICATION_METHOD_OVERLAY
        if not expected:
            errors.append("core checkout has no vendor/mempalace_patches; overlay unverifiable")
        checked: list[str] = []
        for name, digest in expected.items():
            installed = package_dir / name
            if not installed.is_file():
                errors.append(f"mempalace/{name} is missing from {package_dir}")
            elif _sha256_file(installed) != digest:
                errors.append(f"overlay not applied: {installed} != core vendor/{name}")
            else:
                checked.append(name)
        report["overlay_checked_files"] = checked
        verified = bool(checked) and set(checked) == set(expected) and not errors
    else:
        # -- Stock arms: prove the untouched wheel from its own RECORD --------
        report["verification_method"] = VERIFICATION_METHOD_WHEEL_RECORD
        if core_root is not None and _is_within(package_dir, Path(core_root)):
            errors.append(f"stock arm resolved mempalace from the core checkout: {package_dir}")
        distribution = _mempalace_distribution()
        if distribution is None:
            errors.append(
                "no installed 'mempalace' distribution metadata: the stock wheel's "
                "dist-info/RECORD is unavailable, so the untouched wheel cannot be proven"
            )
            digests: dict[str, str] = {}
        else:
            report["package_version"] = str(
                getattr(distribution, "version", "") or ""
            ) or None
            digests, record_path = _record_digests(distribution)
            report["record_path"] = record_path
            if not digests:
                errors.append(
                    "mempalace dist-info/RECORD lists no sha256 digests; the stock "
                    "wheel cannot be verified"
                )
        record_sha256: dict[str, str] = {}
        checked = []
        for name in RECORD_FILES:
            record_entry, expected_digest = _record_digest_for(digests, name)
            if expected_digest is None:
                errors.append(
                    f"mempalace dist-info/RECORD lists no mempalace/{name}: "
                    "the stock wheel cannot be verified"
                )
                continue
            record_sha256[name] = expected_digest
            installed = package_dir / name
            if not installed.is_file():
                errors.append(f"mempalace/{name} is missing from {package_dir}")
                continue
            if _sha256_file_b64url(installed) != expected_digest:
                errors.append(
                    f"stock arm's mempalace/{name} does not match the wheel RECORD digest "
                    f"({record_entry}): the stock venv is not the untouched wheel"
                )
                continue
            checked.append(name)
        report["record_sha256"] = record_sha256
        report["record_checked_files"] = checked
        # A stock venv that carries the core overlay is never a stock arm, even if
        # some other file happened to match: the core's own digests catch it too.
        for name, digest in expected.items():
            installed = package_dir / name
            if installed.is_file() and _sha256_file(installed) == digest:
                errors.append(f"stock arm's mempalace/{name} carries the Aedelgard overlay")
        verified = not errors and set(checked) == set(RECORD_FILES)

    report["checked"] = not errors
    report["verified"] = bool(verified)
    return report


# ---------------------------------------------------------------------------
# Child side: the JSON-lines worker
# ---------------------------------------------------------------------------


class _ArmWorker:
    """Runs one real :class:`ArmDispatcher` behind a JSON-lines protocol."""

    def __init__(self, config: Mapping[str, Any], protocol_stream: Any) -> None:
        self.arm = str(config.get("arm") or "").strip().upper()
        data_root = str(config.get("data_root") or "").strip()
        if not data_root:
            raise ArmBackendInitError("worker config carries no data_root")
        self.data_root = Path(data_root)
        core_root = str(config.get("core_root") or "").strip()
        self.core_root = Path(core_root) if core_root and _is_core_arm(self.arm) else None
        self.require_verified_venv = bool(config.get("require_verified_venv"))
        self._stream = protocol_stream
        self._stopping = False
        self._snapshot: MemorySnapshot | None = None
        self.dispatcher: ArmDispatcher | None = None
        self.venv_report: dict[str, Any] = {}

    def emit(self, payload: Mapping[str, Any]) -> None:
        self._stream.write(json.dumps(dict(payload), default=str, ensure_ascii=False) + "\n")
        self._stream.flush()

    def start(self) -> dict[str, Any]:
        if os.environ.get(FORCE_INIT_FAIL_ENV, "").strip().lower() in _TRUTHY:
            raise ArmBackendInitError(
                f"{FORCE_INIT_FAIL_ENV} is set: backend init forced to fail "
                "(VOID_BACKEND_INIT_FAILED)"
            )
        if not self.arm:
            raise ArmBackendInitError("worker config carries no arm")
        try:
            dispatcher = ArmDispatcher(
                self.arm, self.data_root, core_root=self.core_root, dry_run=False
            )
        except Exception as exc:
            raise ArmBackendInitError(
                f"arm {self.arm or '?'} dispatcher construction failed: {exc!r}"
            ) from exc
        if self.require_verified_venv:
            self.venv_report = _verify_verified_venv(self.arm, dispatcher.core_root)
            errors = list(self.venv_report.get("errors") or [])
            if errors or not self.venv_report.get("verified"):
                raise ArmBackendInitError(
                    f"verified-venv check failed for arm {self.arm} "
                    f"({self.venv_report.get('verification_method')}): "
                    + ("; ".join(errors) or "the arm venv is not the contracted install")
                )
        self.dispatcher = dispatcher
        try:
            dispatcher.connect()
        except Exception as exc:
            raise ArmBackendInitError(
                f"arm {self.arm} backend init failed (VOID_BACKEND_INIT_FAILED): "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        return {
            "arm": dispatcher.arm,
            "family": dispatcher.family,
            "data_root": str(dispatcher.data_root),
            "core_root": str(dispatcher.core_root) if dispatcher.core_root else None,
            "core_module_paths": dispatcher.core_module_paths(),
            "stock_module_path": dispatcher.stock_module_path(),
            "mempalace_version": dispatcher._stock.package_version if dispatcher._stock else None,
            "verified_venv": self.venv_report,
        }

    def handle(self, message: Mapping[str, Any]) -> dict[str, Any]:
        reply: dict[str, Any] = {"id": message.get("id")}
        command = str(message.get("cmd") or "")
        try:
            if command == "call_tool":
                reply.update(self._call_tool(message))
            elif command == "set_probe_mode":
                reply.update(self._set_probe_mode(bool(message.get("active"))))
            elif command == "snapshot":
                reply.update(self._snapshot_now())
            elif command == "rollback":
                reply.update(self._rollback())
            elif command == "lookup_filed_drawer":
                reply.update(self._lookup_filed_drawer(str(message.get("filename") or "")))
            elif command == "drawer_status":
                reply.update(self._drawer_status(str(message.get("drawer_id") or "")))
            elif command == "begin_session":
                self._require_dispatcher().begin_session(str(message.get("session_type") or ""))
                reply.update({"ok": True})
            elif command == "record_turn":
                self._require_dispatcher().record_turn(
                    str(message.get("role") or ""), str(message.get("content") or "")
                )
                reply.update({"ok": True})
            elif command == "end_session":
                reply.update({"ok": True, "record": self._require_dispatcher().end_session()})
            elif command == "shutdown":
                self._stopping = True
                reply.update({"ok": True, "event": "bye"})
            else:
                reply.update({"ok": False, "error": f"unknown worker command {command!r}"})
        except DispatcherBackendError as exc:
            reply.update({"ok": False, "backend_error": True, "error": str(exc)})
        except Exception as exc:  # keep the protocol alive; report the failure
            reply.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return reply

    def _call_tool(self, message: Mapping[str, Any]) -> dict[str, Any]:
        dispatcher = self._require_dispatcher()
        name = str(message.get("tool") or message.get("name") or "")
        arguments = message.get("arguments") or {}
        raw = dispatcher.execute_tool(
            name, dict(arguments) if isinstance(arguments, Mapping) else {}
        )
        parsed = _parse_tool_result(raw)
        blocked = isinstance(parsed, Mapping) and dict(parsed) == dict(
            PROBE_WRITE_BLOCKED_PAYLOAD
        )
        return {"ok": True, "blocked": bool(blocked), "result": parsed, "raw": raw,
                "probing": dispatcher.probing}

    def _set_probe_mode(self, active: bool) -> dict[str, Any]:
        dispatcher = self._require_dispatcher()
        dispatcher.set_probing_mode(active)
        return {"ok": True, "probing": dispatcher.probing,
                "probe_write_blocked_count": dispatcher.probe_write_blocked_count,
                "rollback_verified": dispatcher.probe_rollback_verified}

    def _snapshot_now(self) -> dict[str, Any]:
        dispatcher = self._require_dispatcher()
        snapshot = (
            dispatcher.snapshot
            if dispatcher.probing and dispatcher.snapshot is not None
            else MemorySnapshot.capture(dispatcher.data_root)
        )
        self._snapshot = snapshot
        return {"ok": True, "probing": dispatcher.probing, "snapshot": snapshot.to_dict()}

    def _rollback(self) -> dict[str, Any]:
        dispatcher = self._require_dispatcher()
        if dispatcher.probing:
            dispatcher.set_probing_mode(False)
            snapshot, verified = dispatcher.snapshot, dispatcher.probe_rollback_verified
        else:
            snapshot = self._snapshot
            verified = (
                snapshot.verify_and_restore(dispatcher.data_root)
                if snapshot is not None
                else True
            )
        return {"ok": bool(verified), "probing": dispatcher.probing,
                "rollback_verified": verified,
                "mutated_paths": list(snapshot.mutated_paths) if snapshot else [],
                "snapshot": snapshot.to_dict() if snapshot else None}

    def _core_operation_error(self) -> dict[str, Any] | None:
        """Refuse the exact-address lookup ops on anything but a core arm."""

        if not _is_core_arm(self.arm):
            return {"ok": False, "error": "core arms only"}
        return None

    def _drawers_collection(self) -> Any:
        """The live core palace drawer collection for this arm's runtime."""

        dispatcher = self._require_dispatcher()
        runtime = getattr(dispatcher, "_core", None)
        if runtime is None:
            runtime = dispatcher._core_runtime()
        palace_module = getattr(runtime, "palace_module", None)
        if palace_module is None:
            palace_module = getattr(dispatcher, "palace_module", None)
        factory = getattr(palace_module, "_drawers_collection", None)
        if not callable(factory):
            raise ArmBackendInitError(
                f"arm {self.arm} core palace exposes no _drawers_collection(); "
                "exact drawer addressing is unavailable"
            )
        return factory()

    @staticmethod
    def _collection_field(result: Any, name: str) -> Any:
        """Read ``ids`` / ``metadatas`` from either a dict or mempalace ``GetResult``."""

        if isinstance(result, Mapping):
            return result.get(name)
        return getattr(result, name, None)

    def _lookup_filed_drawer(self, filename: str) -> dict[str, Any]:
        """Resolve every drawer whose ``source_file`` is one exact archived file."""

        refused = self._core_operation_error()
        if refused is not None:
            return refused
        dispatcher = self._require_dispatcher()
        with dispatcher._arm_environment():
            collection = self._drawers_collection()
            archive_root = Path(dispatcher.core_data_root) / "archive"
            drawer_ids: list[str] = []
            if filename and archive_root.is_dir():
                for path in archive_root.rglob("*"):
                    if path.name != filename or not path.is_file():
                        continue
                    result = collection.get(where={"source_file": str(path)})
                    for drawer_id in self._collection_field(result, "ids") or ():
                        drawer_ids.append(str(drawer_id))
            return {"ok": True, "drawer_ids": drawer_ids}

    def _drawer_status(self, drawer_id: str) -> dict[str, Any]:
        """Return one drawer's lifecycle status from the core palace collection."""

        refused = self._core_operation_error()
        if refused is not None:
            return refused
        dispatcher = self._require_dispatcher()
        with dispatcher._arm_environment():
            collection = self._drawers_collection()
            result = collection.get(ids=[drawer_id], include=["metadatas"])
            ids = self._collection_field(result, "ids") or ()
            metadatas = self._collection_field(result, "metadatas") or ()
            if not ids or not metadatas:
                return {"ok": True, "found": False, "status": ""}
            metadata = metadatas[0] if isinstance(metadatas[0], Mapping) else {}
            status = str(metadata.get("lifecycle_status") or "active")
            return {"ok": True, "found": True, "status": status}

    def _require_dispatcher(self) -> ArmDispatcher:
        if self.dispatcher is None:  # pragma: no cover - guarded by start()
            raise ArmBackendInitError("arm worker backend is not initialised")
        return self.dispatcher

    def serve(self) -> None:
        while not self._stopping:
            line = sys.stdin.readline()
            if not line:
                return
            text = line.strip()
            if not text:
                continue
            try:
                message = json.loads(text)
            except json.JSONDecodeError:
                self.emit({"id": None, "ok": False, "error": "invalid JSON command"})
                continue
            if not isinstance(message, Mapping):
                self.emit({"id": None, "ok": False, "error": "command must be an object"})
                continue
            self.emit(self.handle(message))

    def close(self) -> None:
        if self.dispatcher is not None:
            with contextlib.suppress(Exception):
                self.dispatcher.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: initialise the real backend, then serve JSON lines."""

    # Preserve the parent's stdout pipe on a private fd before any vendor
    # module (e.g. mempalace.mcp_server) can os.dup2(2, 1) over fd 1.
    try:
        proto_fd = os.dup(sys.stdout.fileno())
        protocol = os.fdopen(proto_fd, "w", buffering=1, encoding="utf-8")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    except (OSError, AttributeError, ValueError):
        protocol = sys.stdout
    sys.stdout = sys.stderr  # vendor/core chatter can never corrupt the protocol
    try:
        config = json.loads(os.environ.get(WORKER_CONFIG_ENV, "{}"))
    except json.JSONDecodeError:
        config = {}
    if not isinstance(config, Mapping):
        config = {}
    worker: _ArmWorker | None = None
    try:
        worker = _ArmWorker(config, protocol)
        info = worker.start()
    except ArmBackendInitError as exc:
        payload = {"event": "error", "fatal": True,
                   "error_type": "ArmBackendInitError", "error": str(exc)}
        if worker is None:  # failed before the protocol writer existed
            protocol.write(json.dumps(payload) + "\n")
            protocol.flush()
        else:
            worker.emit(payload)
            worker.close()
        return 2
    except BaseException as exc:  # pragma: no cover - defensive
        protocol.write(json.dumps(
            {"event": "error", "fatal": True, "error_type": type(exc).__name__,
             "error": repr(exc)}) + "\n"
        )
        protocol.flush()
        return 2
    worker.emit({"event": "ready", "backend_init_ok": True, **info})
    try:
        worker.serve()
    finally:
        worker.close()
    return 0


# ---------------------------------------------------------------------------
# Parent side: the strace-wrapped subprocess client
# ---------------------------------------------------------------------------


class ArmSubprocessClient:
    """Context manager owning one arm's straced, JSON-lines worker process.

    ``data_root`` is the arm's own fresh root (its ``home``/``tmp``/``data``/
    ``arm_cwd`` are created below it and the child runs in a read-only
    ``arm_cwd``); ``other_arm_roots`` are the roots any access to fails the
    syscall audit; ``strace_log`` receives the traced process tree.
    ``require_verified_venv`` enforces the §2.3 overlay check in the child, and
    ``extra_env`` holds explicit overrides (e.g. ``G3_FORCE_BACKEND_INIT_FAIL``).
    """

    def __init__(
        self,
        arm: str,
        data_root: Path | str,
        other_arm_roots: Iterable[Path | str] | None = None,
        strace_log: Path | str | None = None,
        python_executable: str | None = None,
        require_verified_venv: bool = True,
        extra_env: Mapping[str, Any] | None = None,
        core_root: Path | str | None = None,
        init_timeout: float = 180.0,
        call_timeout: float = 300.0,
    ) -> None:
        self.arm = str(arm or "").strip().upper()
        self.data_root = Path(data_root)
        self.other_arm_roots = [Path(root) for root in (other_arm_roots or ())]
        self.strace_log = (
            Path(strace_log) if strace_log is not None
            else self.data_root / "logs" / "strace.log"
        )
        self.python_executable = python_executable or sys.executable
        self.require_verified_venv = bool(require_verified_venv)
        self.extra_env = {str(k): str(v) for k, v in (extra_env or {}).items()}
        self.core_root = Path(core_root) if core_root is not None else None
        self.init_timeout = float(init_timeout)
        self.call_timeout = float(call_timeout)
        self.backend_init_ok = False
        self.telemetry: dict[str, Any] = {}
        self.strace_audit: dict[str, Any] | None = None
        self.returncode: int | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_chunks: list[str] = []
        self._threads: list[threading.Thread] = []
        self._request_id = 0
        self._layout: dict[str, Path] = {}
        self._ro_cwd: Path | None = None
        self._stopped = False
        self._audited = False

    # -- lifecycle ----------------------------------------------------------
    def __enter__(self) -> "ArmSubprocessClient":
        try:
            self._start()
        except ArmBackendInitError:
            self._stop()
            raise
        except BaseException as exc:
            self._stop()
            raise ArmBackendInitError(
                f"arm {self.arm} worker failed to start: {type(exc).__name__}: {exc}"
            ) from exc
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self._stop()
        self._audit_trace()
        return False

    def _start(self) -> None:
        self._layout = _prepare_arm_layout(self.data_root)
        self._ro_cwd = self._layout["ro_cwd"]
        _share_embedding_cache(self._layout)
        strace_bin = shutil.which("strace")
        if strace_bin is None:
            raise ArmBackendInitError(
                f"strace is not installed: refusing to run arm {self.arm} unaudited (VOID_ISOLATION)"
            )
        child_env = self._child_env()
        with contextlib.suppress(OSError):
            os.chmod(self._ro_cwd, ARM_CWD_READONLY_MODE)
        self.strace_log.parent.mkdir(parents=True, exist_ok=True)
        last_error: ArmBackendInitError | None = None
        for annotate_fds in (True, False):
            self._spawn(strace_bin, child_env, annotate_fds)
            try:
                self.telemetry = self._await_ready(self.init_timeout)
                self.backend_init_ok = True
                return
            except ArmBackendInitError as exc:
                last_error = exc
                stderr_text = self._stderr_text().lower()
                retryable = annotate_fds and any(
                    token in stderr_text
                    for token in ("invalid option", "unrecognized option", "unknown option")
                )
                self._stop(graceful=False)
                if not retryable:
                    raise
        raise last_error or ArmBackendInitError(f"arm {self.arm} worker did not start")

    def _spawn(self, strace_bin: str, child_env: Mapping[str, str], annotate_fds: bool) -> None:
        with contextlib.suppress(OSError):
            self.strace_log.unlink()
        repo_root = Path(__file__).resolve().parents[2]
        program = (
            "import sys; "
            f"sys.path.insert(0, {str(repo_root)!r}); "
            "from tracks.g3.arm_worker import main; "
            "raise SystemExit(main())"
        )
        argv = _strace_argv(
            strace_bin, self.strace_log, [self.python_executable, "-B", "-c", program], annotate_fds
        )
        self._proc = subprocess.Popen(
            argv,
            cwd=os.fspath(self._ro_cwd),
            env={str(k): str(v) for k, v in child_env.items()},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._lines = queue.Queue()
        self._stderr_chunks = []
        self._stopped = False
        self._threads = [
            threading.Thread(target=self._pump_stdout, args=(self._proc.stdout,), daemon=True),
            threading.Thread(target=self._pump_stderr, args=(self._proc.stderr,), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _pump_stdout(self, stream: Any) -> None:
        try:
            for line in stream:
                try:
                    payload = json.loads(line.strip())
                except json.JSONDecodeError:
                    continue  # never protocol: ignore stray noise
                if isinstance(payload, Mapping):
                    self._lines.put(dict(payload))
        finally:
            self._lines.put(None)

    def _pump_stderr(self, stream: Any) -> None:
        for line in stream:
            if len(self._stderr_chunks) < 2000:
                self._stderr_chunks.append(line.rstrip())

    def _stderr_text(self) -> str:
        return "\n".join(self._stderr_chunks[-80:])

    # -- environment --------------------------------------------------------
    def _child_core_root(self) -> Path | None:
        if not _is_core_arm(self.arm):
            return None
        if self.core_root is not None:
            return self.core_root
        env_value = os.environ.get("AEDELGARD_CORE_ROOT", "").strip()
        return Path(env_value) if env_value else discover_core_root(data_root=self.data_root)

    def _child_env(self) -> dict[str, str]:
        extra = dict(self.extra_env)
        core_root = self._child_core_root()
        if core_root is not None:
            extra["AEDELGARD_CORE_ROOT"] = str(core_root)
        else:
            extra.pop("AEDELGARD_CORE_ROOT", None)
        extra[WORKER_CONFIG_ENV] = json.dumps(
            {
                "arm": self.arm,
                "data_root": str(self.data_root),
                "core_root": str(core_root) if core_root else None,
                "require_verified_venv": self.require_verified_venv,
            }
        )
        extra["PYTHONDONTWRITEBYTECODE"] = "1"
        extra["PYTHONUNBUFFERED"] = "1"
        return _minimal_child_env(_child_environment(self._layout, extra), keep=extra)

    # -- request / response -------------------------------------------------
    def _read_message(self, timeout: float) -> dict[str, Any] | None:
        try:
            return self._lines.get(timeout=max(0.0, timeout))
        except queue.Empty as exc:
            raise ArmBackendInitError(
                f"arm {self.arm} worker did not answer within {timeout:.0f}s"
            ) from exc

    def _await_ready(self, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ArmBackendInitError(
                    f"arm {self.arm} backend init timed out after {timeout:.0f}s"
                )
            message = self._read_message(remaining)
            if message is None:
                raise ArmBackendInitError(
                    f"arm {self.arm} worker exited before backend init: "
                    + (self._stderr_text() or "no diagnostics")
                )
            if message.get("event") == "ready" and message.get("backend_init_ok"):
                return dict(message)
            if message.get("event") == "error" or message.get("fatal"):
                raise ArmBackendInitError(
                    str(message.get("error") or message.get("message") or message)
                )

    def _request(self, command: str, timeout: float | None = None, **payload: Any) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._stopped:
            raise ArmBackendInitError(f"arm {self.arm} worker is not running")
        self._request_id += 1
        request_id = self._request_id
        message = {"id": request_id, "cmd": command, **payload}
        try:
            self._proc.stdin.write(json.dumps(message, default=str) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise ArmBackendInitError(f"arm {self.arm} worker pipe is dead: {exc}") from exc
        deadline = time.monotonic() + (self.call_timeout if timeout is None else float(timeout))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ArmBackendInitError(f"arm {self.arm} worker command {command!r} timed out")
            reply = self._read_message(remaining)
            if reply is None:
                raise ArmBackendInitError(
                    f"arm {self.arm} worker died during {command!r}: "
                    + (self._stderr_text() or "no diagnostics")
                )
            if reply.get("fatal") or (reply.get("event") == "error" and reply.get("id") is None):
                raise ArmBackendInitError(str(reply.get("error") or reply.get("message") or reply))
            if reply.get("id") == request_id:
                result = dict(reply)
                result.pop("id", None)
                return result

    # -- public arm API -----------------------------------------------------
    def call_tool(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Execute one model tool call through the arm's real runtime."""

        return self._request("call_tool", tool=str(name), arguments=dict(arguments or {}))

    def set_probe_mode(self, active: bool = True) -> dict[str, Any]:
        """Enter/leave read-only probing mode (snapshot + verified rollback)."""

        return self._request("set_probe_mode", active=bool(active))

    def snapshot(self) -> dict[str, Any]:
        """Capture (or report) the arm's byte-exact data-root snapshot."""

        return self._request("snapshot")

    def rollback(self) -> dict[str, Any]:
        """Leave probing mode and verify/restore the pre-probe snapshot."""

        return self._request("rollback")

    # -- exact-address drawer lookup (core arms only) ------------------------
    def lookup_filed_drawer(self, filename: str) -> dict[str, Any]:
        """Resolve every core drawer filed from one exact archive file name."""

        return self._session_request("lookup_filed_drawer", filename=str(filename))

    def drawer_status(self, drawer_id: str) -> dict[str, Any]:
        """Return one core drawer's lifecycle status (``active`` by default)."""

        return self._session_request("drawer_status", drawer_id=str(drawer_id))

    # -- live session lifecycle (§2.2 auto-capture runs inside the arm) ------
    def _session_request(self, command: str, **payload: Any) -> dict[str, Any]:
        reply = self._request(command, **payload)
        if not reply.get("ok"):
            raise RuntimeError(
                f"arm {self.arm} {command} refused: {reply.get('error') or reply}"
            )
        return reply

    def begin_session(self, session_type: str) -> None:
        """Open one live session in the arm's runtime (journal / miner bookkeeping)."""

        self._session_request("begin_session", session_type=str(session_type or ""))

    def record_turn(self, role: str, content: str) -> None:
        """Record one turn: ``A2``/``A3`` append it to the core ConversationJournal."""

        self._session_request("record_turn", role=str(role), content=str(content))

    def end_session(self) -> dict[str, Any]:
        """Close the session; ``A2``/``A3`` mine the journal, ``S2`` runs convo_miner."""

        record = self._session_request("end_session").get("record")
        return dict(record) if isinstance(record, Mapping) else {}

    def shutdown(self) -> None:
        """Ask the worker to exit (idempotent, best effort)."""

        self._stop()

    # -- teardown -----------------------------------------------------------
    def _stop(self, graceful: bool = True) -> None:
        if self._stopped and self._proc is None:
            return
        proc = self._proc
        if proc is not None and proc.poll() is None and graceful:
            with contextlib.suppress(Exception):
                self._request("shutdown", timeout=30.0)
        if proc is not None:
            with contextlib.suppress(Exception):
                if proc.stdin is not None:
                    proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:  # pragma: no cover - stubborn child
                    with contextlib.suppress(Exception):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=10)
            self.returncode = proc.returncode
        for thread in self._threads:
            with contextlib.suppress(Exception):
                thread.join(timeout=5)
        self._stopped = True
        self._proc = None
        if self._ro_cwd is not None:
            with contextlib.suppress(OSError):
                os.chmod(self._ro_cwd, ARM_CWD_RESTORED_MODE)

    def _readonly_allowlist(self) -> list[Path]:
        entries = [Path(sys.prefix), Path(sys.base_prefix)]
        with contextlib.suppress(OSError):
            entries.append(Path(sys.executable).resolve().parent.parent)
        unique: list[Path] = []
        for entry in entries:
            if entry not in unique:
                unique.append(entry)
        return unique

    def _audit_trace(self) -> None:
        if self._audited:
            return
        self._audited = True
        try:
            log_text = self.strace_log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log_text = ""
        violations: list[str] = []
        parsed = 0
        if not log_text.strip():
            passed = False
            violations.append("empty strace log: the arm process was not audited (fail closed)")
        else:
            result = audit_strace_log(
                log_text,
                self.data_root,
                list(self.other_arm_roots),
                self._readonly_allowlist(),
                cwd=self._ro_cwd,
            )
            parsed = int(result.syscalls_parsed)
            violations = list(result.violations)
            passed = bool(result.passed) and parsed > 0
            if parsed <= 0:
                violations.append(
                    "strace log parsed 0 syscalls: audit inconclusive (fail closed)"
                )
        self.strace_audit = {
            "arm": self.arm,
            "traced": True,
            "passed": bool(passed),
            "total_syscalls": parsed,
            "syscalls_parsed": parsed,
            "violations": violations,
            "strace_log": str(self.strace_log),
            "returncode": self.returncode,
        }


if __name__ == "__main__":  # pragma: no cover - exercised via the client
    raise SystemExit(main())

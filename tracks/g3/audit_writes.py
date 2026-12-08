"""G3 syscall-level isolation audit for one arm's run (L4 folder-handle aware).

The audit answers a single question: did the process tree of one arm

  (a) touch *anything* (read or write) that lives under another arm's root, or
  (b) write anything outside its own data root (and outside the explicit
      read-only allowlist / device pseudo-files)?

L4 ("folder handle") tracking
-----------------------------
A process can open a *directory* and afterwards reach into sibling trees with a
path relative to that directory handle, e.g.::

    openat(AT_FDCWD, "/arms/arm_A1", O_RDONLY|O_DIRECTORY) = 4
    openat(4, "../arm_S1/palace/drawer.txt", O_RDONLY)     = 5

A naive audit that only looks at absolute paths in ``openat`` calls therefore
misses the escape.  The log is replayed per pid while maintaining

  * ``fd -> absolute path`` for every fd returned by ``open`` / ``openat`` /
    ``openat2`` / ``creat``, updated on ``dup`` / ``dup2`` / ``dup3`` and
    dropped on ``close``; and
  * ``cwd -> absolute path`` from ``chdir`` / ``fchdir`` (seeded with the run's
    starting cwd).

``openat(dirfd, relpath, ...)`` is then resolved as
``normpath(join(fd_map[pid][dirfd], relpath))`` (and relative paths with
``AT_FDCWD`` against the tracked cwd) *before* the access is judged, so ``..``
escapes are normalised and caught.

Public API
----------
``AuditResult(passed, violations, syscalls_parsed)``
``audit_strace_log(log_text, arm_root, other_arm_roots, ro_allowlist)``
``run_under_strace(cmd, strace_log, arm_root, other_arm_roots, ro_allowlist,
cwd=None, env=None)``
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["AuditResult", "audit_strace_log", "run_under_strace"]

#: Flag substrings that make an ``open``-family call a *write* (mutation).
_WRITE_FLAGS = (
    "O_WRONLY",
    "O_RDWR",
    "O_CREAT",
    "O_TRUNC",
    "O_APPEND",
    "O_TMPFILE",
)

#: Device / pseudo files: not storage, so writing there mutates nothing we audit.
_PSEUDO_ANY_PREFIXES = (
    "/dev/null",
    "/dev/tty",
    "/dev/stdin",
    "/dev/stdout",
    "/dev/stderr",
    "/dev/urandom",
    "/dev/random",
    "/dev/zero",
    "/dev/full",
    "/dev/pts/",
    "/proc/",
    "/sys/",
)

#: syscall name -> handler method (kept as a literal table so a hostile or
#: unexpected syscall name in the log can never select an arbitrary attribute).
_HANDLERS: dict[str, str] = {
    "open": "_sc_open",
    "openat": "_sc_openat",
    "openat2": "_sc_openat2",
    "creat": "_sc_creat",
    "close": "_sc_close",
    "dup": "_sc_dup",
    "dup2": "_sc_dup2",
    "dup3": "_sc_dup3",
    "chdir": "_sc_chdir",
    "fchdir": "_sc_fchdir",
}

#: Mutating syscalls that carry path arguments but no fd bookkeeping:
#: ``name -> ((path_arg_index, dirfd_arg_index | None, is_write), ...)``.
#: ``is_write=False`` marks a *source* path that is only read (``link``/``linkat``).
_PATH_CALLS: dict[str, tuple[tuple[int, "int | None", bool], ...]] = {
    "mkdir": ((0, None, True),),
    "mkdirat": ((1, 0, True),),
    "rmdir": ((0, None, True),),
    "unlink": ((0, None, True),),
    "unlinkat": ((1, 0, True),),
    "truncate": ((0, None, True),),
    "rename": ((0, None, True), (1, None, True)),
    "renameat": ((1, 0, True), (3, 2, True)),
    "renameat2": ((1, 0, True), (3, 2, True)),
    "link": ((0, None, False), (1, None, True)),
    "linkat": ((1, 0, False), (3, 2, True)),
    "symlink": ((1, None, True),),
    "symlinkat": ((2, 1, True),),
}

# ``[pid 1234] openat(...`` (strace -f) or ``1234 openat(...`` or plain ``openat(``
_PID_BRACKET_RE = re.compile(r"^\[pid\s+(?P<pid>\d+)\]\s*")
_PID_PLAIN_RE = re.compile(r"^(?P<pid>\d+)\s+")
_CALL_RE = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\((?P<args>.*)$")
_RC_RE = re.compile(r"\)\s*=\s*(?P<rc>-?\d+|0x[0-9a-fA-F]+)")
_FD_RE = re.compile(r"^(?P<fd>-?\d+)(?:<(?P<ann>[^>]*)>)?$")
_FLAGS_IN_STRUCT_RE = re.compile(r"flags=(?P<flags>[A-Za-z0-9_|]+)")
# strace -tt prints ``12:34:56.123456`` and -r/-T relative times ``1234.567890``
_TIMESTAMP_RE = re.compile(r"^(?:\d{2}:\d{2}:\d{2}\.\d+\s+|\d+\.\d+\s+)")

_DEFAULT_PID = "0"


@dataclass
class AuditResult:
    """Outcome of one strace-log audit.

    ``passed``
        ``True`` only when a non-empty log was replayed with at least one parsed
        file / fd syscall and no violation was found.  It is never ``True`` for an
        empty or unparsed log (fail closed).
    ``violations``
        Human readable violation records (empty when ``passed``); each names the
        offending pid, syscall and the resolved absolute path, so a cross-arm
        access always mentions the *other* arm's root.
    ``syscalls_parsed``
        Number of audited (file / fd related) syscalls that were interpreted.
    """

    passed: bool
    violations: list[str] = field(default_factory=list)
    syscalls_parsed: int = 0


# --------------------------------------------------------------------------- #
# small path / string helpers
# --------------------------------------------------------------------------- #
def _variants(path: "str | os.PathLike[str]") -> tuple[str, ...]:
    """Return ``normpath`` (and, when different, ``realpath``) of *path*."""
    norm = os.path.normpath(os.fspath(path))
    out = [norm]
    try:
        real = os.path.normpath(os.path.realpath(norm))
    except OSError:  # pragma: no cover - defensive
        real = norm
    if real not in out:
        out.append(real)
    return tuple(out)


def _within(path: str, roots: tuple[str, ...]) -> bool:
    """True when *path* equals or is nested below any of *roots*."""
    for root in roots:
        if path == root:
            return True
        prefix = root if root.endswith("/") else root + "/"
        if path.startswith(prefix):
            return True
    return False


def _covered(variants: tuple[str, ...], roots: tuple[str, ...]) -> bool:
    return any(_within(v, roots) for v in variants)


def _unquote(token: str) -> str:
    """Unquote a strace string argument (``"a\"b"`` -> ``a"b``)."""
    tok = token.strip()
    if len(tok) >= 2 and tok.startswith('"') and tok.endswith('"'):
        inner = tok[1:-1]
        out: list[str] = []
        escaped = False
        for ch in inner:
            if escaped:
                out.append({"n": "\n", "t": "\t", "r": "\r", "0": "\0"}.get(ch, ch))
                escaped = False
            elif ch == "\\":
                escaped = True
            else:
                out.append(ch)
        return "".join(out)
    return tok


def _split_args(argstr: str) -> list[str]:
    """Split a syscall argument list on top-level commas.

    Respects quoted strings as well as nested ``()``/``[]``/``{}``/``<>``
    (the latter appears both in ``openat2`` structs and in the ``fd</path>``
    annotations emitted by ``strace -y``).
    """
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_string = False
    escaped = False
    for ch in argstr:
        if in_string:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            buf.append(ch)
            continue
        if ch in "([{<":
            depth += 1
            buf.append(ch)
            continue
        if ch in ")]}>":
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _fd_of(token: str) -> "int | None":
    """Numeric fd from ``4``, ``4</path>`` or ``AT_FDCWD``/``-100``."""
    match = _FD_RE.match(token.strip())
    if match is None:
        return None
    return int(match.group("fd"))


def _has_write_flags(flags: str) -> bool:
    return any(flag in flags for flag in _WRITE_FLAGS)


def _is_pseudo(path: str) -> bool:
    return any(path == pre.rstrip("/") or path.startswith(pre) for pre in _PSEUDO_ANY_PREFIXES)


def _fmt_args(args: list[str]) -> str:
    text = ", ".join(args)
    return text if len(text) <= 200 else text[:197] + "..."


def _parse_syscall_line(line: str) -> "tuple[str, str, list[str], int | None] | None":
    """Parse one strace line into ``(pid, syscall, args, rc)``.

    Returns ``None`` for anything that is not a completed/started syscall
    invocation (signals, process exit notices, ``<... foo resumed>`` tails, ...).
    ``rc`` is ``None`` when the return value is unknown; for calls that are
    still ``<unfinished ...>`` the call is conservatively treated as successful.
    """
    text = line.strip()
    if not text:
        return None
    text = _TIMESTAMP_RE.sub("", text, count=1)
    pid = _DEFAULT_PID
    match = _PID_BRACKET_RE.match(text)
    if match is not None:
        pid = match.group("pid")
        text = text[match.end():]
    else:
        match = _PID_PLAIN_RE.match(text)
        if match is not None:
            pid = match.group("pid")
            text = text[match.end():]
    # ``strace -f -tt`` puts the timestamp after the pid column, not before it.
    text = _TIMESTAMP_RE.sub("", text, count=1)
    if not text or text.startswith("<..."):  # resumed fragments / trace noise
        return None
    match = _CALL_RE.match(text)
    if match is None:
        return None
    name = match.group("name")
    raw = match.group("args")
    restarted = "<unfinished ...>" in raw
    rc: "int | None" = 0 if restarted else None
    rc_match = _RC_RE.search(raw)
    if rc_match is not None:
        try:
            rc = int(rc_match.group("rc"), 0)
        except ValueError:  # pragma: no cover - defensive
            rc = None
        raw = raw[: rc_match.start()]
    if restarted:
        raw = raw.replace("<unfinished ...>", "")
    args = _split_args(raw.rstrip().rstrip(")").strip())
    return pid, name, args, rc


# --------------------------------------------------------------------------- #
# the auditor
# --------------------------------------------------------------------------- #
class _Auditor:
    """Replays a strace log per pid, tracking fds and cwd, and judges accesses."""

    def __init__(
        self,
        arm_root: "str | os.PathLike[str]",
        other_arm_roots: "list[str | os.PathLike[str]]",
        ro_allowlist: "list[str | os.PathLike[str]]",
        default_cwd: "str | os.PathLike[str] | None" = None,
    ) -> None:
        self.arm_root = _variants(arm_root)
        self.other_roots = [(os.fspath(root), _variants(root)) for root in other_arm_roots]
        self.ro_allowlist = [_variants(entry) for entry in ro_allowlist]
        self.default_cwd = os.fspath(default_cwd) if default_cwd is not None else None
        self.fds: dict[str, dict[int, str]] = {}
        self.cwd: dict[str, str] = {}
        self.violations: list[str] = []
        self.syscalls_parsed = 0

    # -- public ---------------------------------------------------------- #
    def feed(self, line: str) -> None:
        parsed = _parse_syscall_line(line)
        if parsed is None:
            return
        pid, name, args, rc = parsed
        path_spec = _PATH_CALLS.get(name)
        if path_spec is not None:
            self.syscalls_parsed += 1
            for index, dirfd_index, is_write in path_spec:
                if index >= len(args):
                    continue
                dirfd = None
                if dirfd_index is not None and dirfd_index < len(args):
                    dirfd = args[dirfd_index]
                path = self._resolve(pid, args[index], dirfd)
                self._check(pid, name, path, is_write, args)
            return
        handler_name = _HANDLERS.get(name)
        if handler_name is None:
            return
        self.syscalls_parsed += 1
        getattr(self, handler_name)(pid, args, rc)

    def result(self) -> AuditResult:
        return AuditResult(
            passed=not self.violations,
            violations=list(self.violations),
            syscalls_parsed=self.syscalls_parsed,
        )

    # -- state helpers --------------------------------------------------- #
    def _violate(self, message: str) -> None:
        self.violations.append(message)

    def _pid_fds(self, pid: str) -> dict[int, str]:
        return self.fds.setdefault(pid, {})

    def _register(self, pid: str, fd: int, path: str) -> None:
        self._pid_fds(pid)[fd] = path

    def _forget(self, pid: str, fd: int) -> None:
        self.fds.get(pid, {}).pop(fd, None)

    def _current_cwd(self, pid: str) -> "str | None":
        return self.cwd.get(pid, self.default_cwd)

    def _fd_target(self, pid: str, token: str) -> "str | None":
        """Absolute path behind a dirfd argument (``AT_FDCWD``/``4``/``4</p>``)."""
        tok = token.strip()
        if not tok:
            return None
        if tok in ("AT_FDCWD", "-100") or "AT_FDCWD" in tok:
            return self._current_cwd(pid)
        match = _FD_RE.match(tok)
        if match is None:
            return None
        fd = int(match.group("fd"))
        annotation = match.group("ann")
        if annotation:
            annotation = annotation.strip()
            if annotation.startswith("/"):
                return os.path.normpath(annotation)
        return self.fds.get(pid, {}).get(fd)

    def _resolve(self, pid: str, path_token: str, dirfd_token: "str | None") -> "str | None":
        """Resolve a path argument to a normalised absolute path (or ``None``)."""
        path = _unquote(path_token)
        if not path or path == "NULL":
            return None
        if path.startswith("/"):
            return os.path.normpath(path)
        if dirfd_token is not None:
            base = self._fd_target(pid, dirfd_token)
        else:
            base = self._current_cwd(pid)
        if not base:
            return None
        return os.path.normpath(os.path.join(base, path))

    # -- judgement ------------------------------------------------------- #
    def _check(
        self,
        pid: str,
        name: str,
        path: "str | None",
        is_write: bool,
        args: list[str],
    ) -> None:
        if path is None:
            # A relative path whose base we never saw: a write there could be an
            # escape, so it is never allowed.  Unknown relative *reads* are not
            # flagged (they cannot mutate the other arm).
            if is_write:
                self._violate(
                    f"unresolved relative write path: pid {pid} {name}({_fmt_args(args)})"
                )
            return
        variants = _variants(path)
        for root_label, root_variants in self.other_roots:
            if _covered(variants, root_variants):
                self._violate(
                    f"cross-arm access: pid {pid} {name} -> {path} "
                    f"(other arm root: {root_label})"
                )
                return
        if not is_write or _is_pseudo(path):
            return
        if _covered(variants, self.arm_root):
            return
        if any(_covered(variants, allowed) for allowed in self.ro_allowlist):
            return
        self._violate(f"write outside arm root: pid {pid} {name} -> {path}")

    # -- open family (fd tracking) --------------------------------------- #
    def _sc_open(self, pid: str, args: list[str], rc: "int | None") -> None:
        if not args:
            return
        path = self._resolve(pid, args[0], None)
        flags = args[1] if len(args) > 1 else ""
        self._check(pid, "open", path, _has_write_flags(flags), args)
        if path is not None and rc is not None and rc >= 0:
            self._register(pid, rc, path)

    def _sc_openat(self, pid: str, args: list[str], rc: "int | None") -> None:
        if len(args) < 2:
            return
        path = self._resolve(pid, args[1], args[0])
        flags = args[2] if len(args) > 2 else ""
        self._check(pid, "openat", path, _has_write_flags(flags), args)
        if path is not None and rc is not None and rc >= 0:
            self._register(pid, rc, path)

    def _sc_openat2(self, pid: str, args: list[str], rc: "int | None") -> None:
        if len(args) < 2:
            return
        flags = ""
        if len(args) > 2:
            flag_match = _FLAGS_IN_STRUCT_RE.search(args[2])
            if flag_match is not None:
                flags = flag_match.group("flags")
        path = self._resolve(pid, args[1], args[0])
        self._check(pid, "openat2", path, _has_write_flags(flags), args)
        if path is not None and rc is not None and rc >= 0:
            self._register(pid, rc, path)

    def _sc_creat(self, pid: str, args: list[str], rc: "int | None") -> None:
        if not args:
            return
        path = self._resolve(pid, args[0], None)
        self._check(pid, "creat", path, True, args)
        if path is not None and rc is not None and rc >= 0:
            self._register(pid, rc, path)

    # -- fd bookkeeping --------------------------------------------------- #
    def _sc_close(self, pid: str, args: list[str], rc: "int | None") -> None:
        if not args:
            return
        fd = _fd_of(args[0])
        if fd is not None:
            self._forget(pid, fd)

    def _sc_dup(self, pid: str, args: list[str], rc: "int | None") -> None:
        if not args:
            return
        src = _fd_of(args[0])
        if src is None or rc is None or rc < 0:
            return
        target = self.fds.get(pid, {}).get(src)
        if target is None:
            self._forget(pid, rc)
        else:
            self._register(pid, rc, target)

    def _dup_to(self, pid: str, args: list[str]) -> None:
        if len(args) < 2:
            return
        src = _fd_of(args[0])
        dst = _fd_of(args[1])
        if src is None or dst is None:
            return
        target = self.fds.get(pid, {}).get(src)
        if target is None:
            self._forget(pid, dst)
        else:
            self._register(pid, dst, target)

    def _sc_dup2(self, pid: str, args: list[str], rc: "int | None") -> None:
        self._dup_to(pid, args)

    def _sc_dup3(self, pid: str, args: list[str], rc: "int | None") -> None:
        self._dup_to(pid, args)

    # -- cwd tracking ----------------------------------------------------- #
    def _sc_chdir(self, pid: str, args: list[str], rc: "int | None") -> None:
        if not args or (rc is not None and rc < 0):
            return
        path = self._resolve(pid, args[0], None)
        if path is not None:
            self.cwd[pid] = path

    def _sc_fchdir(self, pid: str, args: list[str], rc: "int | None") -> None:
        if not args or (rc is not None and rc < 0):
            return
        target = self._fd_target(pid, args[0])
        if target:
            self.cwd[pid] = target


# --------------------------------------------------------------------------- #
# public entry points
# --------------------------------------------------------------------------- #
def audit_strace_log(
    log_text: str,
    arm_root: Path,
    other_arm_roots: list[Path],
    ro_allowlist: list[Path],
    *,
    cwd: "Path | None" = None,
) -> AuditResult:
    """Audit an ``strace -f`` log for one arm's process tree.

    Parameters
    ----------
    log_text:
        Full text of the strace log.
    arm_root:
        The arm's own data root; reads and writes below it are fine.
    other_arm_roots:
        Roots belonging to *other* arms; any access (read or write) there is a
        violation.
    ro_allowlist:
        Extra paths the arm may touch without a violation (read-only system
        trees, the interpreter prefix, ...).  A write there is tolerated too, but
        an access inside another arm's root never is (cross-arm wins).
    cwd:
        Optional starting working directory (defaults to "unknown", so relative
        paths are only resolved once a ``chdir``/``fchdir`` is observed).

    The audit **fails closed**: an empty log — or one in which not a single
    file / fd syscall could be parsed — never passes, because a log that proves
    nothing must not be read as proof of isolation.
    """
    auditor = _Auditor(arm_root, other_arm_roots, ro_allowlist, default_cwd=cwd)
    text = log_text or ""
    for line in text.splitlines():
        auditor.feed(line)
    result = auditor.result()
    if result.syscalls_parsed == 0:
        # Fail closed: an empty / unparsed log proves nothing about the arm's
        # isolation, so it must never yield a PASS verdict (Commit B.2 finding 1).
        reason = (
            "strace log is empty (no bytes to audit)"
            if not text.strip()
            else "strace log contained no parseable file/fd syscalls (unparsed log)"
        )
        return AuditResult(
            passed=False,
            violations=[f"syscall isolation audit inconclusive: {reason}"],
            syscalls_parsed=0,
        )
    return result


def _strace_argv(strace_bin: str, log_path: Path, cmd: list[str], annotate_fds: bool) -> list[str]:
    # ``-qq`` keeps the exit status quiet; the ``-e trace=`` filter restricts the log to
    # file/fd syscalls so futex polling loops (ONNX/ChromaDB) cannot bloat it to GBs.
    argv = [strace_bin, "-f", "-s", "4096", "-qq", "-e", "trace=%file,close,dup,dup3,fchdir"]
    if annotate_fds:
        argv.append("-y")
    argv += ["-o", os.fspath(log_path), "--"]
    argv += list(cmd)
    return argv


def run_under_strace(
    cmd: list[str],
    strace_log: Path,
    arm_root: Path,
    other_arm_roots: list[Path],
    ro_allowlist: list[Path],
    cwd: "Path | None" = None,
    env: "dict | None" = None,
) -> AuditResult:
    """Run *cmd* under ``strace -f`` and audit the resulting log.

    The child runs with *cwd* (default: the current directory) and with *env*
    merged over the current environment, so an isolated arm can be given its own
    data root while still finding its interpreter.

    Returns an :class:`AuditResult`; ``passed`` is only ``True`` when the log was
    actually parsed and no violation was found.
    """
    if not cmd:
        raise ValueError("cmd must be a non-empty argv list")
    log_path = Path(strace_log)
    if log_path.parent and not log_path.parent.exists():
        log_path.parent.mkdir(parents=True, exist_ok=True)
    run_cwd = Path(cwd) if cwd is not None else Path(os.getcwd())
    run_env: "dict[str, str] | None" = None
    if env is not None:
        run_env = dict(os.environ)
        run_env.update({str(key): str(value) for key, value in env.items()})

    strace_bin = shutil.which("strace")
    if strace_bin is None:
        # Fail closed: without ``strace`` the child would run unaudited, so we
        # refuse to execute it at all rather than producing a bogus verdict.
        log_path.write_text("", encoding="utf-8")
        return AuditResult(
            passed=False,
            violations=[
                "strace is not installed: refusing to run the command unaudited"
            ],
            syscalls_parsed=0,
        )

    # First attempt uses ``-y`` (fds annotated with the paths they refer to),
    # which makes the replay robust even for fds opened before the trace.  Very
    # old strace builds do not know ``-y``; in that case ``strace`` itself fails
    # with a message on stderr and nothing (or an empty file) in the log, so we
    # retry once without the annotation rather than reporting a bogus pass.
    last_error = "strace produced no usable log"
    for annotate_fds in (True, False):
        try:
            log_path.unlink()
        except OSError:
            pass
        argv = _strace_argv(strace_bin, log_path, list(cmd), annotate_fds)
        try:
            proc = subprocess.run(
                argv,
                cwd=os.fspath(run_cwd),
                env=run_env,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:  # pragma: no cover - defensive
            last_error = f"could not execute strace: {exc}"
            continue
        stderr_text = (proc.stderr or b"").decode("utf-8", "replace").strip()
        if not log_path.exists():
            last_error = stderr_text or "strace did not create a log file"
            continue
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if not log_text.strip():
            last_error = stderr_text or "strace log is empty"
            continue
        result = audit_strace_log(
            log_text,
            arm_root,
            other_arm_roots,
            ro_allowlist,
            cwd=run_cwd,
        )
        if result.syscalls_parsed > 0 or not stderr_text:
            return result
        last_error = stderr_text

    if not log_path.exists():
        log_path.write_text("", encoding="utf-8")
    return AuditResult(
        passed=False,
        violations=[f"syscall isolation audit inconclusive: {last_error}"],
        syscalls_parsed=0,
    )

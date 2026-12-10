"""G3 run-record completeness & never-overwrite invariants (PREREGISTRATION_G3 §7).

Every G3 run writes into a *brand new* folder and stamps a run record carrying all
§7 provenance fields.  A run missing any field, or carrying a value that violates a
hard invariant, is ``VOID_PROVENANCE`` — the validator in this module fails closed:
anything absent, unexpected, or malformed produces at least one error string.

Exports
-------
``PINNED_CORE_SHA``        the pinned ``aedelgard-core`` commit (``v1.28.173-mind``).
``PINNED_MEMPALACE_VERSION`` the pinned MemPalace release (``3.8.0``).
``REQUIRED_RECORD_FIELDS`` the 33 §7 run-record fields.
``RUN_OK_FILENAME``        name of the sentinel written last.
``create_unique_run_dir``  create a fresh run folder; refuse to reuse an existing one.
``write_run_ok_sentinel``  write the ``RUN_OK`` sentinel into a run folder.
``validate_run_record``    return the list of ``VOID_PROVENANCE`` errors (empty == pass).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

#: Pinned ``aedelgard-core`` commit (``v1.28.173-mind``, §0/§7/§20).
PINNED_CORE_SHA = "6c3033db6e283e1a12f581e9b42eda5e148618af"

#: Pinned MemPalace release (§2.1/§7).
PINNED_MEMPALACE_VERSION = "3.8.0"

#: The G3 design fixes ``k = 5`` seeds (§7).
REQUIRED_K = 5

#: Run-record field required by §7 of the preregistration.
REQUIRED_RECORD_FIELDS: tuple[str, ...] = (
    "gauntlet_commit_sha",
    "gauntlet_tree_clean",
    "core_commit_sha",
    "mempalace_version",
    "mempalace_wheel_sha256",
    "lockfile_matches",
    "started_at_utc",
    "finished_at_utc",
    "seed",
    "k",
    "condition",
    "chain",
    "arm",
    "ollama_image_digest",
    "overlaid_files_sha256",
    "gate_rules_sha256",
    "embedding_model",
    "embedding_device",
    "embedding_runtime_versions",
    "embedding_model_files_sha256",
    "per_arm_paths",
    "syscall_audit_verdict",
    "strace_log_sha256",
    "corrections_only_in_memory_log",
    "turn_cap_hits",
    "probe_write_blocked_count",
    "prompt_sha256",
    "judge_prompt_sha256",
    "judge_served_model",
    "used_fallback_replica",
    "per_call_served_models",
    "raw_log_paths",
    "run_ok_sentinel",
)

#: Sentinel file written last, after ``finished_at_utc`` (§7).
RUN_OK_FILENAME = "RUN_OK"

#: The four per-arm isolation paths that must be recorded for every arm process.
_REQUIRED_PER_ARM_PATH_KEYS: tuple[str, ...] = ("data_root", "HOME", "TMPDIR", "cwd")

#: Accepted syscall-audit verdict (§2.3): anything other than PASS voids isolation.
_SYSCALL_AUDIT_PASS = "PASS"

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")


# ---------------------------------------------------------------------------
# small type predicates
# ---------------------------------------------------------------------------
def _is_int(value: Any) -> bool:
    """True for a real integer (``bool`` is an ``int`` subclass and is rejected)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256(value: Any) -> bool:
    """True for a lowercase 64-hex SHA-256 digest."""
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _is_commit_sha(value: Any) -> bool:
    """True for a lowercase 40-hex git commit SHA."""
    return isinstance(value, str) and bool(_COMMIT_RE.fullmatch(value))


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_iso_utc(value: Any) -> datetime | None:
    """Parse a timezone-aware ISO-8601 UTC timestamp (``...Z`` or ``+00:00``)."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        return None
    return parsed


def _error(field: str, reason: str) -> str:
    """Render one ``VOID_PROVENANCE`` error line."""
    return f"VOID_PROVENANCE: {field} {reason}"


# ---------------------------------------------------------------------------
# run folder helpers (never overwrite)
# ---------------------------------------------------------------------------
def create_unique_run_dir(runs_root: Path, run_name: str) -> Path:
    """Create ``runs_root/run_name`` and return it; never reuse an existing folder.

    ``runs_root`` is created if absent.  The run folder itself is created with
    ``exist_ok=False`` so that a second attempt with the same name raises
    :class:`FileExistsError` instead of overwriting a previous run (§7).
    """
    root = Path(runs_root)
    if not _is_nonempty_str(run_name):
        raise ValueError("run_name must be a non-empty string")

    name = run_name.strip()
    candidate = Path(name)
    # A run folder is a single directory name: no path separators, no escapes.
    if name in {".", ".."} or candidate.is_absolute() or candidate.name != name:
        raise ValueError(f"run_name must be a single directory name, got {run_name!r}")

    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / name
    run_dir.mkdir(exist_ok=False)  # raises FileExistsError if the run already exists
    return run_dir


def write_run_ok_sentinel(run_dir: Path) -> Path:
    """Write the ``RUN_OK`` sentinel into ``run_dir`` and return its path.

    The sentinel is written *last*: its presence is what :func:`validate_run_record`
    requires when a ``run_dir`` is supplied.
    """
    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / RUN_OK_FILENAME
    payload = {
        "run_ok": True,
        "written_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# run-record validation (fail closed)
# ---------------------------------------------------------------------------
def _check_record_structure(record: dict) -> list[str]:
    """Validate the structural (non-identity) §7 fields."""
    errors: list[str] = []

    def present(field: str) -> bool:
        return field in record

    # -- git / gauntlet identity -------------------------------------------
    if present("gauntlet_commit_sha") and not _is_commit_sha(record["gauntlet_commit_sha"]):
        errors.append(_error("gauntlet_commit_sha", "must be a 40-hex commit SHA"))
    if present("gauntlet_tree_clean") and record["gauntlet_tree_clean"] is not True:
        errors.append(_error("gauntlet_tree_clean", "must be true"))
    if present("core_commit_sha") and record["core_commit_sha"] != PINNED_CORE_SHA:
        errors.append(
            _error(
                "core_commit_sha",
                f"must equal the pinned core SHA {PINNED_CORE_SHA!r} "
                f"(got {record['core_commit_sha']!r})",
            )
        )

    # -- mempalace install / lockfile --------------------------------------
    if present("mempalace_version") and record["mempalace_version"] != PINNED_MEMPALACE_VERSION:
        errors.append(
            _error(
                "mempalace_version",
                f"must equal {PINNED_MEMPALACE_VERSION!r} "
                f"(got {record['mempalace_version']!r})",
            )
        )
    if present("mempalace_wheel_sha256") and not _is_sha256(record["mempalace_wheel_sha256"]):
        errors.append(_error("mempalace_wheel_sha256", "must be a 64-hex SHA-256 digest"))
    if present("lockfile_matches") and record["lockfile_matches"] is not True:
        errors.append(_error("lockfile_matches", "must be true"))

    # -- timing ------------------------------------------------------------
    started = record.get("started_at_utc")
    finished = record.get("finished_at_utc")
    started_dt = _parse_iso_utc(started)
    finished_dt = _parse_iso_utc(finished)
    if present("started_at_utc") and started_dt is None:
        errors.append(_error("started_at_utc", "must be an ISO-8601 UTC timestamp"))
    if present("finished_at_utc") and finished_dt is None:
        errors.append(_error("finished_at_utc", "must be an ISO-8601 UTC timestamp"))
    if started_dt is not None and finished_dt is not None and finished_dt < started_dt:
        errors.append(_error("finished_at_utc", "must not precede started_at_utc"))

    # -- design cells ------------------------------------------------------
    if present("seed") and not (_is_nonempty_str(record["seed"]) or _is_int(record["seed"])):
        errors.append(_error("seed", "must be a non-empty string or an integer"))
    if present("k"):
        if not _is_int(record["k"]) or record["k"] != REQUIRED_K:
            errors.append(_error("k", f"must equal {REQUIRED_K} (got {record['k']!r})"))
    for field in ("condition", "chain", "arm"):
        if present(field) and not _is_nonempty_str(record[field]):
            errors.append(_error(field, "must be a non-empty string"))

    # -- images / overlaid core files --------------------------------------
    if present("ollama_image_digest"):
        value = record["ollama_image_digest"]
        if value is not None and not _is_nonempty_str(value):
            errors.append(_error("ollama_image_digest", "must be null or a non-empty string"))
    overlaid = record.get("overlaid_files_sha256")
    if present("overlaid_files_sha256"):
        if not isinstance(overlaid, dict) or not overlaid:
            errors.append(_error("overlaid_files_sha256", "must be a non-empty mapping"))
        else:
            for name, digest in overlaid.items():
                if not _is_nonempty_str(name) or not _is_sha256(digest):
                    errors.append(
                        _error(
                            "overlaid_files_sha256",
                            f"entry {name!r} must map a file name to a 64-hex SHA-256 digest",
                        )
                    )
    if present("gate_rules_sha256") and not _is_sha256(record["gate_rules_sha256"]):
        errors.append(_error("gate_rules_sha256", "must be a 64-hex SHA-256 digest"))

    # -- embedding runtime (§2.5) ------------------------------------------
    if present("embedding_model") and not _is_nonempty_str(record["embedding_model"]):
        errors.append(_error("embedding_model", "must be a non-empty string"))
    if present("embedding_device") and not _is_nonempty_str(record["embedding_device"]):
        errors.append(_error("embedding_device", "must be a non-empty string"))
    runtime_versions = record.get("embedding_runtime_versions")
    if present("embedding_runtime_versions"):
        if not isinstance(runtime_versions, dict) or not runtime_versions:
            errors.append(_error("embedding_runtime_versions", "must be a non-empty mapping"))
        else:
            for name, version in runtime_versions.items():
                if not _is_nonempty_str(name) or not _is_nonempty_str(version):
                    errors.append(
                        _error(
                            "embedding_runtime_versions",
                            f"entry {name!r} must map a package to a non-empty version string",
                        )
                    )
    model_files = record.get("embedding_model_files_sha256")
    if present("embedding_model_files_sha256"):
        if not isinstance(model_files, dict) or not model_files:
            errors.append(_error("embedding_model_files_sha256", "must be a non-empty mapping"))
        else:
            for name, digest in model_files.items():
                if not _is_nonempty_str(name) or not _is_sha256(digest):
                    errors.append(
                        _error(
                            "embedding_model_files_sha256",
                            f"entry {name!r} must map a model file to a 64-hex SHA-256 digest",
                        )
                    )

    # -- per-arm isolation paths (§2.3) ------------------------------------
    per_arm_paths = record.get("per_arm_paths")
    if present("per_arm_paths"):
        if not isinstance(per_arm_paths, dict) or not per_arm_paths:
            errors.append(_error("per_arm_paths", "must be a non-empty mapping"))
        else:
            for key in _REQUIRED_PER_ARM_PATH_KEYS:
                if key not in per_arm_paths:
                    errors.append(_error("per_arm_paths", f"missing {key!r}"))
                elif not _is_nonempty_str(per_arm_paths[key]):
                    errors.append(_error("per_arm_paths", f"{key!r} must be a non-empty path string"))

    # -- syscall audit (§2.3) ----------------------------------------------
    if present("syscall_audit_verdict") and record["syscall_audit_verdict"] != _SYSCALL_AUDIT_PASS:
        errors.append(
            _error(
                "syscall_audit_verdict",
                f"must be {_SYSCALL_AUDIT_PASS!r} (got {record['syscall_audit_verdict']!r})",
            )
        )
    if present("strace_log_sha256") and not _is_sha256(record["strace_log_sha256"]):
        errors.append(_error("strace_log_sha256", "must be a 64-hex SHA-256 digest"))

    # -- writer / probe counters -------------------------------------------
    for field in ("corrections_only_in_memory_log", "probe_write_blocked_count"):
        if present(field):
            value = record[field]
            if not _is_int(value) or value < 0:
                errors.append(_error(field, "must be a non-negative integer"))
    turn_cap_hits = record.get("turn_cap_hits")
    if present("turn_cap_hits"):
        if not isinstance(turn_cap_hits, dict):
            errors.append(_error("turn_cap_hits", "must be a mapping of phase to hit count"))
        else:
            for phase, hits in turn_cap_hits.items():
                if not _is_nonempty_str(phase) or not _is_int(hits) or hits < 0:
                    errors.append(
                        _error(
                            "turn_cap_hits",
                            f"entry {phase!r} must map a phase to a non-negative integer",
                        )
                    )

    # -- prompts / judge ---------------------------------------------------
    for field in ("prompt_sha256", "judge_prompt_sha256"):
        if present(field) and not _is_sha256(record[field]):
            errors.append(_error(field, "must be a 64-hex SHA-256 digest"))
    if present("judge_served_model") and not _is_nonempty_str(record["judge_served_model"]):
        errors.append(_error("judge_served_model", "must be a non-empty string"))

    # -- fallback replica: fail closed, False only -------------------------
    if present("used_fallback_replica") and record["used_fallback_replica"] is not False:
        errors.append(
            _error(
                "used_fallback_replica",
                f"must be False (got {record['used_fallback_replica']!r})",
            )
        )

    # -- per-call served models / raw logs --------------------------------
    per_call = record.get("per_call_served_models")
    if present("per_call_served_models"):
        if not isinstance(per_call, dict) or not per_call:
            errors.append(_error("per_call_served_models", "must be a non-empty mapping"))
        else:
            for requested, served in per_call.items():
                if not _is_nonempty_str(requested) or not isinstance(served, (list, tuple)):
                    errors.append(
                        _error(
                            "per_call_served_models",
                            f"entry {requested!r} must map a model to a list of served models",
                        )
                    )
                elif not served or not all(_is_nonempty_str(model) for model in served):
                    errors.append(
                        _error(
                            "per_call_served_models",
                            f"entry {requested!r} must list at least one non-empty served model",
                        )
                    )
    raw_logs = record.get("raw_log_paths")
    if present("raw_log_paths"):
        if not isinstance(raw_logs, (list, tuple)) or not raw_logs:
            errors.append(_error("raw_log_paths", "must be a non-empty list of log paths"))
        elif not all(_is_nonempty_str(path) for path in raw_logs):
            errors.append(_error("raw_log_paths", "every entry must be a non-empty path string"))

    # -- RUN_OK sentinel flag ---------------------------------------------
    if present("run_ok_sentinel") and record["run_ok_sentinel"] is not True:
        errors.append(_error("run_ok_sentinel", "must be true"))

    return errors


def validate_run_record(record: dict, run_dir: Path | None = None) -> list[str]:
    """Return every ``VOID_PROVENANCE`` violation in ``record`` (empty list == valid).

    Checks, fail closed:

    * all :data:`REQUIRED_RECORD_FIELDS` are present (an absent field is an error even
      when its legitimate value would be ``None``);
    * every field is well formed (hashes are 64-hex, commit SHAs 40-hex, timestamps
      are ISO-8601 UTC and ordered, mappings/lists are non-empty as required);
    * the hard §7 invariants: ``gauntlet_tree_clean is True``,
      ``lockfile_matches is True``, ``core_commit_sha == PINNED_CORE_SHA``,
      ``mempalace_version == '3.8.0'``, ``k == 5``,
      ``used_fallback_replica is False`` (never ``True``/``None``),
      ``syscall_audit_verdict == 'PASS'`` and ``run_ok_sentinel is True``;
    * when ``run_dir`` is supplied, the ``RUN_OK`` sentinel file exists inside it.
    """
    if not isinstance(record, dict):
        return [_error("<record>", f"must be a mapping, got {type(record).__name__}")]

    errors: list[str] = []

    for field in REQUIRED_RECORD_FIELDS:
        if field not in record:
            errors.append(_error(field, "missing from the §7 run record"))

    errors.extend(_check_record_structure(record))

    if run_dir is not None:
        sentinel = Path(run_dir) / RUN_OK_FILENAME
        if not sentinel.is_file():
            errors.append(
                _error(RUN_OK_FILENAME, f"sentinel missing from run folder {str(Path(run_dir))!r}")
            )

    return errors

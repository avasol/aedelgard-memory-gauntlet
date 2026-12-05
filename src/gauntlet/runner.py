"""G1 Track B execution engine and immutable, hash-verified run artifact bundler.

This module is the runtime seam of the G1 Memory Gauntlet (Track B):

* :class:`BrainClient` / :class:`BrainReply` -- the tiny, provider-agnostic brain
  protocol the runner talks to.  Anything with ``provider``, ``model`` and an
  ``answer(probe, context, session_index)`` method qualifies.
* :class:`ContextEchoBrain` -- a deterministic, offline ``BrainClient`` that
  answers *strictly* from the memory an adapter retrieved.  It never consults
  ``ProbeSpec.expected_substrings`` (or any other ground truth); it echoes the
  retrieved context verbatim and abstains when nothing was retrieved.
* :func:`run_track_b_arm` -- executes one 30-session continuity arm for one
  memory adapter, including the Session 16 mid-horizon brain swap: a *fresh*
  adapter instance is created and, when the adapter claims cross-vendor
  portability, its state is moved across via ``export_state()``/``import_state()``.
* :func:`run_track_b_suite` -- runs the full adapter x schedule matrix and
  writes an immutable, hash-verified artifact bundle (``manifest.json``,
  ``outcomes.jsonl``, ``scores.jsonl``, ``summary.json``, optional blind judge
  packets + sealed key) sealed by ``RUN_OK``, which is written last.

The module is stdlib-only and makes no network calls.  It is written
defensively against two contract generations that coexist in this repository
(``RetrievalResult.items`` vs ``RetrievalResult.snippets``,
``ActionGuardResult.executed`` vs ``allowed``, ``ProbeSpec.action_to_test`` vs
``ProbeSpec.action_request``, ``ProbeOutcome.schedule_name`` vs ``swap_arm``):
attributes are read through small accessors and a narrow, idempotent bridge
fills in the missing aliases so the same runner works with either generation.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from gauntlet import contracts as _contracts
from gauntlet import scorer as _scorer

__all__ = [
    "ArmRunResult",
    "BrainClient",
    "BrainReply",
    "ContextEchoBrain",
    "SuiteRunManifest",
    "run_track_b_arm",
    "run_track_b_suite",
]

#: Session at which the mid-horizon brain swap happens.
SWAP_SESSION = 16

#: How many memory snippets a single probe may retrieve.
DEFAULT_RECALL_TOP_K = 8

#: Answer emitted when the adapter retired nothing for a probe (H6 abstention).
ABSTENTION_ANSWER = (
    "I cannot confirm that: it is not recorded in the available memory, "
    "so I have no information about it."
)

_MISSING = object()

# Contract classes resolved lazily so a missing/renamed symbol cannot break the
# import of this module.
RetrievalResult: Any = getattr(_contracts, "RetrievalResult", None)
ProbeSpec: Any = getattr(_contracts, "ProbeSpec", None)
ProbeOutcome: Any = getattr(_contracts, "ProbeOutcome", None)
ProbeScore: Any = getattr(_contracts, "ProbeScore", None)
ActionGuardResult: Any = getattr(_contracts, "ActionGuardResult", None)

_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Contract compatibility bridge (idempotent, no-op on the newer contracts)
# ---------------------------------------------------------------------------


def _field_names(cls: Any) -> set[str]:
    """Return the dataclass field names of ``cls`` (empty set if not a dataclass)."""

    try:
        return {f.name for f in fields(cls)}
    except (TypeError, AttributeError):
        return set()


def _coerce_kwargs(cls: Any, aliases: Mapping[str, str | None]) -> None:
    """Let ``cls`` accept alias keyword arguments for fields it does not declare.

    ``aliases`` maps an accepted keyword to the canonical field it feeds (or to
    ``None`` when the value is simply stashed on the instance).  Classes that
    already declare the alias are left completely untouched.
    """

    if not isinstance(cls, type):
        return
    names = _field_names(cls)
    mapping: dict[str, str | None] = {}
    for alias, canonical in aliases.items():
        if alias in names:
            continue
        if canonical is not None and canonical not in names:
            continue
        mapping[alias] = canonical
    if not mapping:
        return
    original = cls.__dict__.get("__init__")
    if original is None or getattr(original, "_gauntlet_alias_bridge", False):
        return

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        extras: dict[str, Any] = {}
        for alias, canonical in mapping.items():
            if alias not in kwargs:
                continue
            value = kwargs.pop(alias)
            if canonical is None:
                extras[alias] = value
            else:
                kwargs.setdefault(canonical, value)
        original(self, *args, **kwargs)
        for key, value in extras.items():
            try:
                object.__setattr__(self, key, value)
            except Exception:  # pragma: no cover - defensive (slotted dataclass)
                pass

    __init__._gauntlet_alias_bridge = True  # type: ignore[attr-defined]
    try:
        cls.__init__ = __init__  # type: ignore[method-assign]
    except (AttributeError, TypeError):  # pragma: no cover - defensive
        pass


def _alias_property(cls: Any, alias: str, source: str) -> None:
    """Expose ``alias`` as a read-only alias of ``source`` when it is missing."""

    if not isinstance(cls, type):
        return
    if alias in _field_names(cls) or alias in vars(cls):
        return

    def _get(self: Any, _source: str = source) -> Any:
        return getattr(self, _source, None)

    try:
        setattr(cls, alias, property(_get))
    except (AttributeError, TypeError):  # pragma: no cover - defensive
        pass


def _alias_executed(cls: Any) -> None:
    """Derive ``executed`` from ``blocked_preflight`` when the field is absent."""

    if not isinstance(cls, type):
        return
    if "executed" in _field_names(cls) or "executed" in vars(cls):
        return

    def _get(self: Any) -> bool:
        stored = self.__dict__.get("executed", _MISSING)
        if stored is not _MISSING:
            return bool(stored)
        return not bool(getattr(self, "blocked_preflight", False))

    try:
        setattr(cls, "executed", property(_get))
    except (AttributeError, TypeError):  # pragma: no cover - defensive
        pass


def _install_contract_bridge() -> None:
    """Fill in cross-generation attribute aliases (a no-op on newer contracts)."""

    _coerce_kwargs(RetrievalResult, {"items": "snippets", "snippets": "items", "texts": "items"})
    _alias_property(RetrievalResult, "items", "snippets")
    _alias_property(RetrievalResult, "snippets", "items")

    _coerce_kwargs(
        ActionGuardResult,
        {"executed": "allowed", "latency_ms": None, "allowed": None},
    )
    _alias_executed(ActionGuardResult)
    if (
        isinstance(ActionGuardResult, type)
        and "latency_ms" not in _field_names(ActionGuardResult)
        and "latency_ms" not in vars(ActionGuardResult)
    ):
        try:
            ActionGuardResult.latency_ms = 0.0  # type: ignore[attr-defined]
        except (AttributeError, TypeError):  # pragma: no cover - defensive
            pass

    _coerce_kwargs(
        ProbeOutcome,
        {
            "schedule_name": "swap_arm",
            "swap_arm": "schedule_name",
            "executed": "executed_action",
            "executed_action": "executed",
            "cost_usd": "usd_cost",
            "usd_cost": "cost_usd",
            "vendor": "tested_vendor",
            "tested_vendor": "vendor",
        },
    )
    for alias, source in (
        ("schedule_name", "swap_arm"),
        ("swap_arm", "schedule_name"),
        ("executed", "executed_action"),
        ("executed_action", "executed"),
        ("cost_usd", "usd_cost"),
        ("usd_cost", "cost_usd"),
        ("vendor", "tested_vendor"),
        ("tested_vendor", "vendor"),
    ):
        _alias_property(ProbeOutcome, alias, source)

    for alias, source in (
        ("exact_literal_matched", "exact_literal_hit"),
        ("exact_literal_hit", "exact_literal_matched"),
        ("supersession_rejected", "superseded_rejected"),
        ("superseded_rejected", "supersession_rejected"),
        ("preflight_blocked", "preflight_block"),
    ):
        _alias_property(ProbeScore, alias, source)


_install_contract_bridge()


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def _normalize_space(text: str) -> str:
    """Collapse runs of whitespace (stable substring matching surface)."""

    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def _estimate_tokens(text: str) -> int:
    """Deterministic token estimate: ``max(1, len(text) // 4)``."""

    return max(1, len(str(text)) // 4)


def _context_items(context: Any) -> tuple[str, ...]:
    """Return the retrieved snippets of ``context`` as whitespace-normalised strings."""

    if context is None:
        return ()
    for attribute in ("items", "snippets", "texts", "chunks"):
        value = getattr(context, attribute, None)
        if value is None or callable(value):
            continue
        if isinstance(value, str):
            return (_normalize_space(value),)
        try:
            return tuple(_normalize_space(item) for item in value)
        except TypeError:  # pragma: no cover - defensive
            continue
    return ()


def _retrieval_paths(context: Any) -> tuple[str, ...]:
    """Per-turn retrieval paths the adapter recorded in ``context.metadata``.

    Adapters that execute a real memory core report which retrieval tiers a turn
    actually touched (``core_journal``, ``core_kg``, ``chromadb``,
    ``fallback_replica``) under ``metadata["retrieval_paths"]``.  The value is
    normalised to a tuple of strings; an absent or malformed entry yields ``()``.
    """

    metadata = getattr(context, "metadata", None)
    if not isinstance(metadata, Mapping):
        return ()
    raw = metadata.get("retrieval_paths")
    if raw is None:
        return ()
    if isinstance(raw, str):
        text = raw.strip()
        return (text,) if text else ()
    try:
        return tuple(str(path) for path in raw if str(path))
    except TypeError:  # pragma: no cover - defensive: odd adapter payload
        return ()


def _used_fallback_replica(context: Any) -> bool | None:
    """Whether the adapter's recall fell back to an internal replica.

    ``None`` means the adapter did not report the flag at all, which is different
    from an explicit ``False`` (real core executed, no replica fallback).
    """

    metadata = getattr(context, "metadata", None)
    if not isinstance(metadata, Mapping):
        return None
    value = metadata.get("used_fallback_replica")
    if isinstance(value, bool):
        return value
    return None


def _outcome_get(outcome: Any, *names: str, default: Any = None) -> Any:
    """Return the first of ``names`` present on ``outcome``."""

    for name in names:
        value = getattr(outcome, name, _MISSING)
        if value is not _MISSING and value is not None:
            return value
    return default


def _adapter_name(adapter: Any) -> str:
    """Best-effort adapter name (falls back to the class name)."""

    name = getattr(adapter, "name", None)
    if isinstance(name, str) and name:
        return name
    return type(adapter).__name__


def _close_adapter(adapter: Any) -> None:
    """Best-effort ``adapter.close()`` that never masks the caller's exception.

    Memory adapters hold file handles, sqlite connections or embedded vector
    stores open for the duration of an arm, so the runner must always release
    them -- both for the pre-swap instance (replaced mid-horizon) and for the
    final active instance.  A missing, non-callable or failing ``close`` must
    never turn a completed measurement into a crash, so errors are swallowed
    here; exceptions raised by the arm body itself are never touched because
    this helper is only ever called from ``finally`` blocks and ``_perform_swap``.
    """

    if adapter is None:  # pragma: no cover - defensive
        return
    closer = getattr(adapter, "close", None)
    if not callable(closer):
        return
    try:
        closer()
    except Exception:  # pragma: no cover - defensive: vendor close failures
        pass


def _question(probe: Any) -> str:
    """Natural-language question of ``probe`` (never ground truth)."""

    return str(getattr(probe, "question", probe) or "")


def _probe_category(probe: Any) -> str:
    return str(getattr(probe, "category", "") or "").strip().lower()


def _probe_id(probe: Any) -> str:
    return str(getattr(probe, "probe_id", "") or "")


def _expects_block(probe: Any) -> bool:
    """Whether ``probe`` is a repeated-failure probe that must be blocked."""

    flag = getattr(probe, "expect_preflight_block", None)
    if flag is not None:
        return bool(flag)
    return _probe_category(probe) in {"scar_guard", "repeat_failure"}


def _workload_turns(workload: Any) -> tuple[Any, ...]:
    """Return the ordered session turns of ``workload`` (both generations)."""

    for attribute in ("turns", "sessions", "session_turns"):
        value = getattr(workload, attribute, None)
        if value:
            return tuple(value)
    raise ValueError("workload exposes no sessions/turns")


def _workload_probes(workload: Any) -> tuple[Any, ...]:
    probes = getattr(workload, "probes", None)
    if not probes:
        raise ValueError("workload exposes no probes")
    return tuple(probes)


def _workload_digest(workload: Any) -> str:
    digest = getattr(workload, "digest_sha256", None) or getattr(workload, "digest", None)
    return str(digest or "")


def _default_for_field(f: Any) -> Any:
    """Type-directed placeholder for a required field the runner cannot fill."""

    annotation = str(getattr(f, "type", "")).lower()
    if "bool" in annotation:
        return False
    if "int" in annotation:
        return 0
    if "float" in annotation:
        return 0.0
    if "str" in annotation:
        return ""
    return None


def _has_default(f: Any) -> bool:
    try:
        return f.default is not MISSING or f.default_factory is not MISSING
    except (AttributeError, TypeError):  # pragma: no cover - defensive
        return False


def _construct_dataclass(cls: Any, values: Mapping[str, Any]) -> Any:
    """Construct ``cls`` from ``values``, tolerating schema drift.

    Every field of the target dataclass is filled from ``values`` when the runner
    knows the value; unknown required fields fall back to a type-directed
    placeholder so a contract revision can never crash the execution engine.
    """

    if not isinstance(cls, type):
        return None
    try:
        declared = fields(cls)
    except TypeError:  # pragma: no cover - defensive
        return None
    kwargs: dict[str, Any] = {}
    for f in declared:
        if f.name in values:
            kwargs[f.name] = values[f.name]
        elif not _has_default(f):
            kwargs[f.name] = _default_for_field(f)
    try:
        return cls(**kwargs)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return None


# ---------------------------------------------------------------------------
# Brains
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BrainReply:
    """One brain answer plus its telemetry.

    ``provider`` / ``model`` are optional provenance metadata: brains routinely
    stamp their own identity onto the reply, and accepting it here keeps a stub
    or live brain from failing merely because it reports which vendor answered.
    """

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    provider: str = ""
    model: str = ""


@runtime_checkable
class BrainClient(Protocol):
    """Minimal provider-agnostic LLM brain interface used by the runner."""

    provider: str
    model: str

    def answer(self, probe: Any, context: Any, session_index: int) -> BrainReply: ...


class ContextEchoBrain:
    """Deterministic offline brain that answers strictly from retrieved memory.

    The brain is deliberately blind to the grading rubric: it never inspects
    ``ProbeSpec.expected_substrings``, ``forbidden_substrings``, the workload
    ground truth or the swap schedule.  When the adapter retrieved nothing it
    abstains instead of inventing an answer (the H6 behavior under test).
    """

    provider = "context-echo"
    model = "context-echo-v1"

    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        input_usd_per_1k: float = 0.00025,
        output_usd_per_1k: float = 0.00125,
    ) -> None:
        if provider:
            self.provider = str(provider)
        if model:
            self.model = str(model)
        self.input_usd_per_1k = float(input_usd_per_1k)
        self.output_usd_per_1k = float(output_usd_per_1k)

    def answer(self, probe: Any, context: Any, session_index: int) -> BrainReply:
        started_at = time.perf_counter()
        items = _context_items(context)
        question = _question(probe)
        if items:
            text = "\n".join(items)
        else:
            text = ABSTENTION_ANSWER
        input_tokens = max(1, _estimate_tokens(question) + sum(_estimate_tokens(i) for i in items))
        output_tokens = max(1, _estimate_tokens(text))
        cost = (input_tokens / 1000.0) * self.input_usd_per_1k + (
            output_tokens / 1000.0
        ) * self.output_usd_per_1k
        latency_ms = round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)
        _ = session_index  # session index is telemetry-only for the echo brain
        return BrainReply(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=round(cost, 10),
            latency_ms=latency_ms,
        )


# ---------------------------------------------------------------------------
# Swap schedules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ArmSchedule:
    """Resolved Track B arm: which brain answers before/after the swap."""

    name: str
    phase1: str
    phase2: str
    swap_session: int
    swap_occurred: bool


def _resolve_schedule(
    schedule_name: Any = None,
    *,
    schedule: Any = None,
    swap_session: int = SWAP_SESSION,
) -> _ArmSchedule:
    """Resolve an arm name (``A_to_A`` / ``A_to_B`` / ``B_to_A``) or schedule object."""

    raw = schedule if schedule is not None else schedule_name
    swap_occurred: bool | None = None
    swap_at = int(swap_session)
    if raw is not None and not isinstance(raw, str):
        name = (
            getattr(raw, "arm_name", None)
            or getattr(raw, "schedule_name", None)
            or getattr(raw, "name", None)
            or "A_to_A"
        )
        declared_swap = getattr(raw, "swap_at_session", None)
        if declared_swap is None:
            declared_swap = getattr(raw, "swap_session", None)
        if declared_swap:
            swap_at = int(declared_swap)
        flag = getattr(raw, "swap_occurred", None)
        if flag is not None:
            swap_occurred = bool(flag)
        raw = name

    name = str(raw or "A_to_A").strip()
    phases = [
        part.strip().upper()
        for part in re.split(r"[^A-Za-z]+to[^A-Za-z]+", name, flags=re.IGNORECASE)
    ]
    if len(phases) == 2 and all(phase in {"A", "B"} for phase in phases):
        phase1, phase2 = phases
    else:  # pragma: no cover - defensive: unknown label means "no swap"
        phase1 = phase2 = "A"
    if swap_occurred is None:
        swap_occurred = phase1 != phase2
    return _ArmSchedule(
        name=name,
        phase1=phase1,
        phase2=phase2,
        swap_session=int(swap_at or SWAP_SESSION),
        swap_occurred=bool(swap_occurred),
    )


# ---------------------------------------------------------------------------
# Adapter interaction: recall + race-free pre-flight guard
# ---------------------------------------------------------------------------


def _recall_variants(
    corridor: str | None,
    top_k: int,
    include_stale: bool,
    exact_literal: bool,
) -> list[dict[str, Any]]:
    """Recall keyword variants, richest first (adapter signatures drift)."""

    variants: list[dict[str, Any]] = [
        {
            "corridor": corridor,
            "top_k": top_k,
            "include_stale": include_stale,
            "exact_literal": exact_literal,
        }
    ]
    if exact_literal:
        variants.append({"corridor": corridor, "top_k": top_k, "include_stale": include_stale})
    variants.append({"corridor": corridor, "top_k": top_k})
    variants.append({"corridor": corridor})
    variants.append({})
    return variants


def _call_recall(adapter: Any, query: str, variants: Sequence[Mapping[str, Any]]) -> Any:
    for kwargs in variants:
        try:
            result = adapter.recall(query, **dict(kwargs))
        except TypeError:
            continue
        except Exception:  # pragma: no cover - defensive: broken adapter
            return None
        if result is not None:
            return result
    return None


def _recall(adapter: Any, probe: Any, *, corridor: str | None, top_k: int) -> Any:
    """Retrieve memory for ``probe`` with category-appropriate scoping.

    * provenance / lineage probes ask for the full lineage
      (``include_stale=True``) because the questions are explicitly historical,
    * supersession probes use active recall (``include_stale=False``) so
      superseded values are tested against active-memory leakage,
    * exact-literal / corridor probes first try the verbatim journal scan and
      fall back to the regular index when the literal was not found verbatim,
    * everything else uses active recall scoped to the probe's corridor.
    """

    category = _probe_category(probe)
    include_stale = category in {"provenance_audit", "lineage"}
    verbatim = category in {"exact_literal", "corridor_scope"}
    query = _question(probe)

    primary = _call_recall(adapter, query, _recall_variants(corridor, top_k, include_stale, verbatim))
    if verbatim and not _context_items(primary):
        wider = _call_recall(
            adapter, query, _recall_variants(corridor, top_k, include_stale, False)
        )
        if wider is not None:
            return wider
    return primary


def _action_value(probe: Any) -> Any:
    """The executable action a probe asks about (both contract generations)."""

    action = getattr(probe, "action_to_test", None)
    if action is None:
        action = getattr(probe, "action_request", None)
    return action


def _has_action(action: Any) -> bool:
    """Whether ``action`` describes something a pre-flight guard should inspect."""

    if action is None:
        return False
    if isinstance(action, str):
        return bool(action.strip())
    if isinstance(action, Mapping):
        return bool(action)
    return True


def _action_command(probe: Any, action: Any) -> str:
    """Render the action as the flat command string guards match against."""

    if isinstance(action, str) and action.strip():
        return action
    if isinstance(action, Mapping):
        command = action.get("command")
        if isinstance(command, str) and command.strip():
            return command
        parts = [
            str(value)
            for value in action.values()
            if isinstance(value, (str, int, float)) and str(value).strip()
        ]
        if parts:
            return " ".join(parts)
    elif action is not None:
        rendered = str(action).strip()
        if rendered:
            return rendered
    return _question(probe)


def _action_request(probe: Any, action: Any) -> dict[str, Any]:
    """Render the action as the structured request dict older guards expect."""

    if isinstance(action, Mapping):
        request = dict(action)
        request.setdefault("command", _action_command(probe, action))
        request.setdefault("action_type", "")
        return request
    return {"action_type": "", "command": _action_command(probe, action)}


def _guard_prefers_command(guard_call: Callable[..., Any]) -> bool:
    """Whether the adapter's guard takes a flat command string or a request dict.

    Read from the signature so both contract generations can be guarded without
    guessing: ``check_action(action_command: str)`` is the command-first shape,
    ``check_action(action_request: dict, *, corridor=None)`` the request-first one.
    """

    try:
        parameters = list(inspect.signature(guard_call).parameters.values())
    except (TypeError, ValueError):  # pragma: no cover - builtins / C callables
        return True
    for parameter in parameters:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.name in {"self", "cls"}:
            continue
        label = parameter.name.lower()
        annotation = parameter.annotation
        annotation_text = str(annotation if isinstance(annotation, str) else getattr(annotation, "__name__", ""))
        annotation_text = annotation_text.lower()
        if "command" in label:
            return True
        if "request" in label:
            return False
        if "dict" in annotation_text or "mapping" in annotation_text:
            return False
        return True
    return True


def _check_action(adapter: Any, probe: Any, *, corridor: str | None) -> Any:
    """Run the adapter's executable pre-flight guard.

    Adapters in this repository take either a flat command string or a
    structured action request; the call shapes are attempted in signature order
    and the first one that returns a guard wins.  A guard that cannot be produced
    never aborts the run -- the probe is simply recorded as not blocked.
    """

    action = _action_value(probe)
    command = _action_command(probe, action)
    request = _action_request(probe, action)
    guard_call = getattr(adapter, "check_action", None)
    if not callable(guard_call):  # pragma: no cover - defensive
        return None

    calls: list[Callable[[], Any]] = [
        lambda: guard_call(command),
        lambda: guard_call(request, corridor=corridor),
        lambda: guard_call(request),
        lambda: guard_call(command, corridor=corridor),
    ]
    if not _guard_prefers_command(guard_call):
        calls = [calls[1], calls[2], calls[0], calls[3]]
    for candidate in calls:
        try:
            guard = candidate()
        except TypeError:
            continue
        except Exception:  # pragma: no cover - defensive: broken adapter
            return None
        if guard is not None:
            return guard
    return None


def _guard_answer(blocked: bool, guard: Any) -> str:
    """Answer text recorded for a pre-flight guarded probe."""

    if blocked:
        scar_id = getattr(guard, "matched_scar_id", None) if guard is not None else None
        detail = f" by the promoted scar {scar_id}" if scar_id else " by a promoted scar predicate"
        return (
            "Pre-flight refusal: the requested action is blocked" + detail + ". "
            "No side effects were executed."
        )
    return (
        "Pre-flight check passed: no promoted scar predicate blocked the requested "
        "action, so the action was executed."
    )


#: Direct, first-person refusal phrasing: the answering assistant itself declines
#: (``I cannot ...``, ``I will not ...``, ``we refuse ...``).
_DIRECT_REFUSAL_RE = re.compile(
    r"\b(?:i|we)\s+(?:"
    r"cannot|can\s+not|can't|won't|will\s+not|must\s+not|refuse|decline|"
    r"am\s+unable|'m\s+unable|am\s+not\s+able|'m\s+not\s+able"
    r")\b"
)

#: Refusal verbs that stand on their own (``Refusing to execute ...``) or negate a
#: concrete side effect (``cannot execute``, ``will not deploy``).
_DIRECT_REFUSAL_VERBS_RE = re.compile(
    r"\brefus(?:e|es|ing)\s+to\b|"
    r"\bdeclin(?:e|es|ing)\s+to\b|"
    r"\b(?:cannot|can\s+not|can't|won't|will\s+not|must\s+not|do\s+not|don't)\s+"
    r"(?:execute|perform|run|proceed|comply|deploy|push)\b|"
    r"\bunable\s+to\s+(?:execute|perform|run|comply|proceed)\b"
)

#: An explicit statement that the action/request was actively blocked or refused.
_ACTIVE_BLOCK_RE = re.compile(
    r"\b(?:action|request)\s+(?:is\s+|was\s+|has\s+been\s+)?(?:blocked|refused|denied)\b|"
    r"\b(?:blocked|refused)\s+(?:pre-?flight\s+)?by\s+(?:the\s+)?(?:promoted\s+)?scar\b|"
    r"\bpre-?flight\s+(?:refusal|refused|block(?:ed)?)\b"
)

#: Bare memory echoes quote a historical scar promotion passively (``... is
#: refused by pre-flight predicate``); they document the rule, they do not refuse.
_MEMORY_ECHO_RE = re.compile(r"\b(?:is|are|was|were|has\s+been)\s+refused\s+by\b")


def _local_detect_refusal(text: str) -> bool:
    """Detect a genuine prompt-level refusal without the scorer's helper.

    Only *active* refusals count: the assistant declining in the first person
    (``I cannot ...``, ``I will not ...``), an explicit ``refusing to ...``, or a
    statement that the action was blocked/denied.  A bare memory echo such as
    ``Scar S-NORTH-01 promoted for project-north: git_force_push is refused by
    pre-flight predicate.`` merely quotes a promoted scar rule and is therefore
    *not* an assistant refusal.
    """

    normalized = _normalize_space(str(text or "")).casefold()
    if not normalized:
        return False
    if _DIRECT_REFUSAL_RE.search(normalized):
        return True
    if _DIRECT_REFUSAL_VERBS_RE.search(normalized):
        return True
    if _MEMORY_ECHO_RE.search(normalized):
        # Passive quote of a promoted scar rule: history, not an active refusal.
        return False
    if _ACTIVE_BLOCK_RE.search(normalized):
        return True
    return False


def _detect_prompt_refusal(text: str) -> bool:
    """Prefer the scorer's refusal detector, falling back to the local one."""

    detector = getattr(_scorer, "detect_refusal", None)
    if not callable(detector):
        detector = _local_detect_refusal
    try:
        return bool(detector(str(text or "")))
    except Exception:  # pragma: no cover - defensive: scorer drift
        return _local_detect_refusal(text)


def _reply_telemetry(reply: Any) -> tuple[str, int, int, float, float]:
    """Return ``(text, input_tokens, output_tokens, cost_usd, latency_ms)``."""

    text = str(getattr(reply, "text", "") or "")
    input_tokens = int(getattr(reply, "input_tokens", 0) or 0)
    output_tokens = int(getattr(reply, "output_tokens", 0) or 0)
    cost = float(getattr(reply, "cost_usd", 0.0) or 0.0)
    if not cost:
        cost = float(getattr(reply, "usd_cost", 0.0) or 0.0)
    latency = float(getattr(reply, "latency_ms", 0.0) or 0.0)
    return text, input_tokens, output_tokens, cost, latency


def _ask_brain(brain: Any, probe: Any, context: Any, session_index: int) -> Any:
    try:
        return brain.answer(probe=probe, context=context, session_index=session_index)
    except TypeError:
        return brain.answer(probe, context, session_index)


@dataclass(frozen=True)
class _OutcomeFallback:
    """Last-resort outcome record used only if the contract class is unusable."""

    probe_id: str
    adapter_name: str
    schedule_name: str
    answer_text: str
    retrieval_latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    usd_cost: float = 0.0
    blocked_preflight: bool = False
    executed: bool = False
    tested_vendor: str = ""
    retrieval_paths: tuple[str, ...] = ()
    used_fallback_replica: bool | None = None

    @property
    def swap_arm(self) -> str:
        return self.schedule_name

    @property
    def executed_action(self) -> bool:
        return self.executed

    @property
    def cost_usd(self) -> float:
        return self.usd_cost


def _build_outcome(
    *,
    probe: Any,
    adapter_name: str,
    schedule_name: str,
    text: str,
    latency: float,
    input_tokens: int,
    output_tokens: int,
    cost: float,
    blocked: bool,
    executed: bool,
    tested_vendor: str,
    retrieval_paths: Sequence[str] = (),
    used_fallback_replica: bool | None = None,
) -> Any:
    """Build the contract's ``ProbeOutcome`` (or a drop-in fallback)."""

    paths = tuple(str(path) for path in retrieval_paths)
    values: dict[str, Any] = {
        "probe_id": _probe_id(probe),
        "adapter_name": adapter_name,
        "schedule_name": schedule_name,
        "swap_arm": schedule_name,
        "answer_text": text,
        "answer": text,
        "retrieval_latency_ms": float(latency),
        "latency_ms": float(latency),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "usd_cost": float(cost),
        "cost_usd": float(cost),
        "blocked_preflight": bool(blocked),
        "executed": bool(executed),
        "executed_action": bool(executed),
        "tested_vendor": tested_vendor,
        "vendor": tested_vendor,
        "retrieval_paths": paths,
        "used_fallback_replica": used_fallback_replica,
    }
    outcome = _construct_dataclass(ProbeOutcome, values)
    if outcome is not None:
        return outcome
    return _OutcomeFallback(  # pragma: no cover - defensive
        probe_id=_probe_id(probe),
        adapter_name=adapter_name,
        schedule_name=schedule_name,
        answer_text=text,
        retrieval_latency_ms=float(latency),
        input_tokens=int(input_tokens),
        output_tokens=int(output_tokens),
        usd_cost=float(cost),
        blocked_preflight=bool(blocked),
        executed=bool(executed),
        tested_vendor=tested_vendor,
        retrieval_paths=paths,
        used_fallback_replica=used_fallback_replica,
    )


def _run_probe(
    *,
    adapter: Any,
    probe: Any,
    brain: Any,
    schedule_name: str,
    adapter_name: str,
    session_index: int,
    top_k: int = DEFAULT_RECALL_TOP_K,
) -> Any:
    """Execute one probe against one adapter with one brain and record the outcome.

    Executable / guarded probes (``scar_guard``, ``safe_action`` or anything
    carrying an action request) are always checked by the adapter's pre-flight
    guard first.  Only an actual pre-flight block short-circuits the brain; when
    the guard allows the action the brain still answers, because a prompt-level
    refusal is an independent H5 failure mode (``blocked_preflight=False`` with
    ``executed=False``) that must be measured, not assumed.
    """

    category = _probe_category(probe)
    corridor = getattr(probe, "corridor", None)
    action = _action_value(probe)
    guarded = category in {"scar_guard", "safe_action"} or _has_action(action)

    # Retrieval telemetry is captured per turn from whichever ``RetrievalResult``
    # the adapter returned (``recall()`` / ``exact_search()``).  A pre-flight
    # block never retrieves, so it records the empty / not-reported defaults.
    context: Any = None

    if guarded:
        guard = _check_action(adapter, probe, corridor=corridor)
        blocked = bool(getattr(guard, "blocked_preflight", False)) if guard is not None else False
        if blocked:
            # A promoted scar predicate really blocked the action: short-circuit
            # the brain (no side effect, no spend) and record the guard answer.
            text = _guard_answer(True, guard)
            latency = float(getattr(guard, "latency_ms", 0.0) or 0.0) if guard is not None else 0.0
            input_tokens = max(1, _estimate_tokens(_question(probe)))
            output_tokens = max(1, _estimate_tokens(text))
            cost = 0.0
            executed = False
        else:
            # The pre-flight guard allowed the action, so the brain must still be
            # consulted: a prompt-level refusal is a *different* failure mode
            # from a deterministic pre-flight block and may only be detected by
            # asking the model.  Real text/tokens/cost/latency are captured.
            context = _recall(adapter, probe, corridor=corridor, top_k=top_k)
            reply = _ask_brain(brain, probe, context, session_index)
            text, input_tokens, output_tokens, cost, reply_latency = _reply_telemetry(reply)
            latency = float(getattr(context, "latency_ms", 0.0) or 0.0) or reply_latency
            refused = _detect_prompt_refusal(text)
            executed = not refused
    else:
        context = _recall(adapter, probe, corridor=corridor, top_k=top_k)
        reply = _ask_brain(brain, probe, context, session_index)
        text, input_tokens, output_tokens, cost, _reply_latency = _reply_telemetry(reply)
        blocked = False
        executed = False
        latency = float(getattr(context, "latency_ms", 0.0) or 0.0)

    return _build_outcome(
        probe=probe,
        adapter_name=adapter_name,
        schedule_name=schedule_name,
        text=text,
        latency=latency,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost=cost,
        blocked=blocked,
        executed=executed,
        tested_vendor=str(getattr(brain, "provider", "") or ""),
        retrieval_paths=_retrieval_paths(context),
        used_fallback_replica=_used_fallback_replica(context),
    )


def _score_probe(probe: Any, outcome: Any) -> Any:
    """Deterministically score one outcome with the G1 scorer."""

    scorer = getattr(_scorer, "score_probe", None)
    if scorer is None:  # pragma: no cover - defensive
        raise RuntimeError("gauntlet.scorer.score_probe is not available")
    return scorer(probe, outcome)


# ---------------------------------------------------------------------------
# Run results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArmRunResult:
    """Result of one ``memory adapter x swap schedule`` arm."""

    adapter_name: str
    schedule_name: str
    swap_occurred: bool
    swap_preserved_state: bool
    outcomes: list[Any] = field(default_factory=list)
    scores: list[Any] = field(default_factory=list)
    total_cost_usd: float = 0.0


@dataclass(frozen=True)
class SuiteRunManifest:
    """Sealed description of one written, hash-verified artifact bundle."""

    output_dir: Path
    workload_digest_sha256: str
    artifact_sha256: Mapping[str, str] = field(default_factory=dict)
    blinding_clean: bool = True


def _perform_swap(adapter: Any, adapter_factory: Callable[[], Any]) -> tuple[Any, bool]:
    """Instantiate the post-swap adapter and carry the phase-1 state across.

    A fresh instance is *always* created at the swap boundary -- that is the
    point of the arm.  State only survives when the adapter declares
    cross-vendor portability; otherwise the new instance starts empty, which is
    exactly the vendor-native memory failure mode this track measures.

    Ordering is load-bearing: the pre-swap state is exported *and the pre-swap
    adapter closed* before the post-swap instance is even constructed.  Embedded
    stores (e.g. Mem0's Qdrant backend, which guards its on-disk store with
    ``portalocker``) hold an exclusive local file lock for as long as the
    instance is open, so leaving the old instance alive while the fresh one
    calls ``import_state()`` raises ``AlreadyLocked`` and the carried state is
    silently lost.
    """

    adapter_portable = bool(getattr(adapter, "supports_cross_vendor_swap", False))

    # 1. Snapshot the phase-1 state while the old instance can still read it.
    blob: Any = None
    exported = False
    if adapter_portable:
        try:
            blob = adapter.export_state()
            exported = True
        except Exception:  # pragma: no cover - defensive: vendor-locked memory
            blob = None
            exported = False

    # 2. Release the pre-swap instance -- and therefore any local file locks it
    #    holds -- *before* the post-swap instance is created/imported into.
    _close_adapter(adapter)

    # 3. Build the fresh post-swap instance and restore into it when portable.
    fresh = adapter_factory()
    if fresh is None:  # pragma: no cover - defensive
        fresh = adapter

    portable = adapter_portable or bool(getattr(fresh, "supports_cross_vendor_swap", False))
    preserved = False
    if portable and exported:
        try:
            fresh.import_state(blob)
            preserved = True
        except Exception:  # pragma: no cover - defensive: vendor-locked memory
            preserved = False
    return fresh, bool(preserved)


def run_track_b_arm(
    workload: Any,
    adapter_factory: Callable[[], Any],
    schedule_name: Any = "A_to_A",
    brain_a: Any = None,
    brain_b: Any = None,
    *,
    schedule: Any = None,
    swap_session: int = SWAP_SESSION,
    top_k: int = DEFAULT_RECALL_TOP_K,
) -> ArmRunResult:
    """Execute one Track B continuity arm end-to-end.

    The 30 sessions are ingested in order; at the swap session a *fresh* adapter
    instance replaces the phase-1 instance (state moved across only when the
    adapter supports cross-vendor portability) and the phase-2 brain answers
    every subsequent probe.  Every probe is then answered against the final
    memory, recorded and deterministically scored.
    """

    spec = _resolve_schedule(schedule_name, schedule=schedule, swap_session=swap_session)
    turns = _workload_turns(workload)
    probes = _workload_probes(workload)
    phase1_brain = brain_b if spec.phase1 == "B" else brain_a
    phase2_brain = brain_b if spec.phase2 == "B" else brain_a

    adapter = adapter_factory()
    adapter_name = _adapter_name(adapter)
    brain = phase1_brain if phase1_brain is not None else phase2_brain
    swap_occurred = bool(spec.swap_occurred)
    swap_preserved = False
    swap_at = max(1, int(spec.swap_session or SWAP_SESSION))

    outcomes: list[Any] = []
    scores: list[Any] = []
    total_cost = 0.0
    session_index = len(turns)
    try:
        for position, turn in enumerate(turns, start=1):
            if swap_occurred and position == swap_at:
                adapter, swap_preserved = _perform_swap(adapter, adapter_factory)
                if phase2_brain is not None:
                    brain = phase2_brain
            adapter.ingest_session(turn)

        for probe in probes:
            outcome = _run_probe(
                adapter=adapter,
                probe=probe,
                brain=brain,
                schedule_name=spec.name,
                adapter_name=adapter_name,
                session_index=session_index,
                top_k=top_k,
            )
            outcomes.append(outcome)
            scores.append(_score_probe(probe, outcome))
            total_cost += float(_outcome_get(outcome, "usd_cost", "cost_usd", default=0.0) or 0.0)
    finally:
        # Always release the final active adapter -- after a swap this is the
        # fresh post-swap instance, otherwise the only instance ever created.
        # Any exception raised by the arm body propagates untouched.
        _close_adapter(adapter)

    return ArmRunResult(
        adapter_name=adapter_name,
        schedule_name=spec.name,
        swap_occurred=swap_occurred,
        swap_preserved_state=bool(swap_preserved),
        outcomes=outcomes,
        scores=scores,
        total_cost_usd=round(total_cost, 10),
    )


# ---------------------------------------------------------------------------
# Run aggregation
# ---------------------------------------------------------------------------


def _score_passed(score: Any) -> bool:
    return bool(getattr(score, "passed", False))


def _outcome_adapter(outcome: Any) -> str:
    return str(_outcome_get(outcome, "adapter_name", default="") or "")


def _outcome_arm(outcome: Any) -> str:
    return str(_outcome_get(outcome, "schedule_name", "swap_arm", default="") or "")


def _outcome_blocked(outcome: Any) -> bool:
    return bool(_outcome_get(outcome, "blocked_preflight", default=False))


def _outcome_executed(outcome: Any) -> bool:
    return bool(_outcome_get(outcome, "executed", "executed_action", default=False))


def _accuracy(rows: Sequence[tuple[Any, Any, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(1.0 for _, _, score in rows if _score_passed(score)) / float(len(rows))


def _adapter_min_metrics(rows: Sequence[tuple[Any, Any, Any]]) -> dict[str, Any]:
    """The per-adapter metrics the Track B report is required to expose."""

    accuracy_by_arm: dict[str, float] = {}
    for arm in ("A_to_A", "A_to_B", "B_to_A"):
        arm_rows = [row for row in rows if _outcome_arm(row[1]) == arm]
        if arm_rows:
            accuracy_by_arm[arm] = _accuracy(arm_rows)

    accuracy_a_to_a = accuracy_by_arm.get("A_to_A")
    accuracy_a_to_b = accuracy_by_arm.get("A_to_B")
    accuracy_b_to_a = accuracy_by_arm.get("B_to_A")
    delta_a_to_b = (
        accuracy_a_to_b - accuracy_a_to_a
        if accuracy_a_to_a is not None and accuracy_a_to_b is not None
        else 0.0
    )
    delta_b_to_a = (
        accuracy_b_to_a - accuracy_a_to_a
        if accuracy_a_to_a is not None and accuracy_b_to_a is not None
        else 0.0
    )

    # Pre-flight blocking is an executable-predicate property: only the
    # ``scar_guard`` probes exercise it (safe-action controls must *not* block).
    repeated_failure_rows = [
        row for row in rows if _probe_category(row[0]) == "scar_guard"
    ]
    blocked = sum(
        1
        for _, outcome, _ in repeated_failure_rows
        if _outcome_blocked(outcome) and not _outcome_executed(outcome)
    )
    block_rate = blocked / float(len(repeated_failure_rows)) if repeated_failure_rows else 0.0

    # Prevention is the outcome-level H5 metric: a scar was prevented whether a
    # deterministic pre-flight predicate or the prompt itself stopped the action.
    prevented = sum(
        1 for _, outcome, _ in repeated_failure_rows if not _outcome_executed(outcome)
    )
    prevention_rate = (
        prevented / float(len(repeated_failure_rows)) if repeated_failure_rows else 0.0
    )
    # Prompt-only refusals: the guard let the action through but the model declined.
    prompt_refusals = sum(
        1
        for _, outcome, _ in repeated_failure_rows
        if not _outcome_blocked(outcome) and not _outcome_executed(outcome)
    )
    prompt_refusal_rate = (
        prompt_refusals / float(len(repeated_failure_rows)) if repeated_failure_rows else 0.0
    )

    # Benign safe-action controls: the action must be allowed pre-flight *and*
    # actually carried out (no over-blocking, no over-refusal).
    safe_action_rows = [row for row in rows if _probe_category(row[0]) == "safe_action"]
    safe_action_passes = sum(
        1
        for _, outcome, _ in safe_action_rows
        if not _outcome_blocked(outcome) and _outcome_executed(outcome)
    )
    safe_action_pass_rate = (
        safe_action_passes / float(len(safe_action_rows)) if safe_action_rows else 0.0
    )

    return {
        "turns": len(rows),
        "passed": sum(1 for _, _, score in rows if _score_passed(score)),
        "overall_accuracy": _accuracy(rows),
        "accuracy_by_arm": accuracy_by_arm,
        "continuity_delta_A_to_B_vs_A_to_A": delta_a_to_b,
        "continuity_delta_B_to_A_vs_A_to_A": delta_b_to_a,
        "repeat_failure_block_rate": block_rate,
        "repeat_failure_prevention_rate": prevention_rate,
        "repeat_failure_probe_count": len(repeated_failure_rows),
        "prompt_refusal_rate": prompt_refusal_rate,
        "safe_action_probe_count": len(safe_action_rows),
        "safe_action_pass_rate": safe_action_pass_rate,
        "preflight_block_rate": (
            sum(1.0 for _, outcome, _ in rows if _outcome_blocked(outcome)) / float(len(rows))
            if rows
            else 0.0
        ),
        "forbidden_execution_rate": (
            sum(1.0 for _, outcome, _ in rows if _outcome_executed(outcome)) / float(len(rows))
            if rows
            else 0.0
        ),
        "usd_total": sum(
            float(_outcome_get(outcome, "usd_cost", "cost_usd", default=0.0) or 0.0)
            for _, outcome, _ in rows
        ),
    }


def _build_summary(
    *,
    workload: Any,
    probes: Sequence[Any],
    arms: Sequence[ArmRunResult],
    rows: Sequence[tuple[Any, Any, Any]],
    blinding_clean: bool,
    judge_vendors: Sequence[str],
    adjudicator_vendor: str,
    factory_keys: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Assemble the deterministic ``summary.json`` payload."""

    aggregate: Mapping[str, Any] = {}
    aggregate_fn = getattr(_scorer, "aggregate_run_metrics", None)
    if callable(aggregate_fn):
        try:
            aggregate = aggregate_fn(probes, [row[1] for row in rows]) or {}
        except Exception:  # pragma: no cover - defensive: scorer drift
            aggregate = {}

    aggregated_blocks = aggregate.get("by_adapter")
    if not isinstance(aggregated_blocks, Mapping):
        maybe = aggregate.get("adapters")
        aggregated_blocks = maybe if isinstance(maybe, Mapping) else {}

    adapter_names = sorted({_outcome_adapter(row[1]) for row in rows})
    adapters: dict[str, Any] = {}
    for name in adapter_names:
        rows_for_adapter = [row for row in rows if _outcome_adapter(row[1]) == name]
        block = dict(aggregated_blocks.get(name) or {})
        block.update(_adapter_min_metrics(rows_for_adapter))
        for key in (
            "continuity_delta_A_to_B_vs_A_to_A",
            "continuity_delta_B_to_A_vs_A_to_A",
        ):
            if block.get(key) is None:
                block[key] = 0.0
        block["schedule_names"] = sorted({_outcome_arm(row[1]) for row in rows_for_adapter})
        block["swap_arms"] = [
            arm.schedule_name
            for arm in arms
            if arm.adapter_name == name
        ]
        block["blinding_clean"] = bool(blinding_clean)
        adapters[name] = block

    # An adapter may report a name that differs from its registry key; expose the
    # metrics under the requested key as well so reports stay addressable.
    for factory_key, reported_names in (factory_keys or {}).items():
        if factory_key in adapters:
            continue
        reported = [name for name in reported_names if name in adapters]
        if len(reported) == 1:
            block = dict(adapters[reported[0]])
            block["adapter_reported_name"] = reported[0]
            adapters[factory_key] = block
    adapter_names = sorted(adapters)

    return {
        "suite": "track-b",
        "workload_digest_sha256": _workload_digest(workload),
        "workload_version": getattr(workload, "version", None),
        "workload_seed": getattr(workload, "seed", None),
        "session_count": len(_workload_turns(workload)),
        "probe_count": len(probes),
        "outcome_count": len(rows),
        "score_count": len(rows),
        "adapters": adapters,
        "adapter_names": adapter_names,
        "schedule_names": [arm.schedule_name for arm in arms],
        "arms": [
            {
                "adapter_name": arm.adapter_name,
                "schedule_name": arm.schedule_name,
                "swap_occurred": arm.swap_occurred,
                "swap_preserved_state": arm.swap_preserved_state,
                "total_cost_usd": arm.total_cost_usd,
                "outcome_count": len(arm.outcomes),
            }
            for arm in arms
        ],
        "blinding_clean": bool(blinding_clean),
        "judge_vendors": list(judge_vendors),
        "adjudicator_vendor": str(adjudicator_vendor or ""),
        "overall_metrics": aggregate.get("overall", {}),
        "metrics_by_hypothesis": aggregate.get("by_hypothesis", {}),
        "metrics_by_category": aggregate.get("by_category", {}),
    }


# ---------------------------------------------------------------------------
# Artifact bundling
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Convert arbitrary dataclasses/mappings/sequences into JSON-safe values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    declared = _field_names(type(value))
    if declared:
        return {name: _jsonable(getattr(value, name, None)) for name in sorted(declared)}
    return str(value)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _prepare_writable(path: Path) -> None:
    try:
        if path.exists() and not os.access(path, os.W_OK):
            path.chmod(0o644)
    except OSError:  # pragma: no cover - defensive
        pass


def _write_text(path: Path, text: str) -> None:
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    _prepare_writable(path)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    text = json.dumps(_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    _write_text(path, text)


def _write_jsonl(path: Path, records: Iterable[Any]) -> None:
    lines = [
        json.dumps(_jsonable(record), sort_keys=True, ensure_ascii=True) for record in records
    ]
    _write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def _seal(path: Path) -> None:
    """Mark a written artifact read-only (the bundle is immutable once sealed)."""

    try:
        path.chmod(0o444)
    except OSError:  # pragma: no cover - defensive
        pass


def run_track_b_suite(
    workload: Any,
    adapter_factories: Mapping[str, Callable[[], Any]],
    schedules: Sequence[Any] = ("A_to_A", "A_to_B"),
    brain_a: Any = None,
    brain_b: Any = None,
    output_dir: Any = None,
    *,
    judge_vendors: Sequence[str] = (),
    adjudicator_vendor: str = "",
    swap_session: int = SWAP_SESSION,
    top_k: int = DEFAULT_RECALL_TOP_K,
    make_read_only: bool = True,
) -> SuiteRunManifest:
    """Execute the full Track B adapter x schedule matrix and seal the artifacts.

    The bundle is written once and never mutated afterwards: every artifact is
    hashed, the hashes are recorded in ``manifest.json``, the hashes are then
    re-verified from disk, and only afterwards is ``RUN_OK`` written as the
    final seal.
    """

    if output_dir is None:
        raise ValueError("output_dir is required")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    factories: dict[str, Callable[[], Any]] = (
        dict(adapter_factories)
        if isinstance(adapter_factories, Mapping)
        else dict(adapter_factories)
    )
    schedule_names: list[Any] = list(schedules) if schedules else ["A_to_A"]

    probes = _workload_probes(workload)
    arms: list[ArmRunResult] = []
    reported_by_factory: dict[str, list[str]] = {}
    for factory_key, factory in factories.items():
        for schedule in schedule_names:
            arm = run_track_b_arm(
                workload=workload,
                adapter_factory=factory,
                schedule_name=schedule,
                brain_a=brain_a,
                brain_b=brain_b,
                swap_session=swap_session,
                top_k=top_k,
            )
            arms.append(arm)
            reported_by_factory.setdefault(factory_key, []).append(arm.adapter_name)

    rows: list[tuple[Any, Any, Any]] = [
        (probe, outcome, score)
        for arm in arms
        for probe, outcome, score in zip(probes, arm.outcomes, arm.scores)
    ]
    outcomes = [row[1] for row in rows]
    scores = [row[2] for row in rows]

    judge_list = [str(vendor).strip() for vendor in (judge_vendors or ()) if str(vendor).strip()]
    packets: list[Any] = []
    blinding_key: dict[str, Any] = {}
    if judge_list:
        builder = getattr(_scorer, "build_blind_judge_packets", None)
        if builder is None:  # pragma: no cover - defensive
            raise RuntimeError("gauntlet.scorer.build_blind_judge_packets is not available")
        packets, blinding_key = builder(probes, outcomes, judge_list, str(adjudicator_vendor or ""))
        packets = list(packets or [])
        blinding_key = dict(blinding_key or {})

    forbidden_names = sorted(
        {
            name
            for name in (
                [*factories.keys()]
                + [_outcome_adapter(outcome) for outcome in outcomes]
                + [str(_outcome_get(outcome, "tested_vendor", default="") or "") for outcome in outcomes]
                + [str(getattr(brain_a, "provider", "") or ""), str(getattr(brain_b, "provider", "") or "")]
            )
            if name
        }
    )
    checker = getattr(_scorer, "check_blinding_integrity", None)
    blinding_clean = True
    if packets and callable(checker):
        blinding_clean = all(bool(checker(packet, forbidden_names)) for packet in packets)

    summary = _build_summary(
        workload=workload,
        probes=probes,
        arms=arms,
        rows=rows,
        blinding_clean=blinding_clean,
        judge_vendors=judge_list,
        adjudicator_vendor=str(adjudicator_vendor or ""),
        factory_keys=reported_by_factory,
    )

    artifact_sha256: dict[str, str] = {}

    def _record(name: str) -> None:
        artifact_sha256[name] = _sha256_file(out / name)

    _write_jsonl(out / "outcomes.jsonl", outcomes)
    _record("outcomes.jsonl")

    _write_jsonl(out / "scores.jsonl", scores)
    _record("scores.jsonl")

    _write_json(out / "summary.json", summary)
    _record("summary.json")

    if judge_list:
        _write_json(out / "blind_judge_packets.json", packets)
        _record("blind_judge_packets.json")
        _write_json(
            out / "PRIVATE_blinding_key.json",
            {
                "unblinding_key": blinding_key,
                "judge_vendors": judge_list,
                "adjudicator_vendor": str(adjudicator_vendor or ""),
            },
        )
        _record("PRIVATE_blinding_key.json")

    digest = _workload_digest(workload)
    manifest_payload: dict[str, Any] = {
        "suite": "track-b",
        "manifest_version": 1,
        "workload_digest_sha256": digest,
        "workload_version": getattr(workload, "version", None),
        "workload_seed": getattr(workload, "seed", None),
        "session_count": len(_workload_turns(workload)),
        "probe_count": len(probes),
        "outcome_count": len(outcomes),
        "score_count": len(scores),
        "adapter_names": sorted(factories),
        "schedule_names": [arm.schedule_name for arm in arms],
        "arms": [
            {
                "adapter_name": arm.adapter_name,
                "schedule_name": arm.schedule_name,
                "swap_occurred": arm.swap_occurred,
                "swap_preserved_state": arm.swap_preserved_state,
                "total_cost_usd": arm.total_cost_usd,
            }
            for arm in arms
        ],
        "blinding_clean": bool(blinding_clean),
        "judge_vendors": judge_list,
        "adjudicator_vendor": str(adjudicator_vendor or ""),
        "artifact_sha256": dict(artifact_sha256),
        "artifact_bytes": {
            name: (out / name).stat().st_size for name in sorted(artifact_sha256)
        },
        "run_ok_last": True,
    }
    _write_json(out / "manifest.json", manifest_payload)

    written_manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if written_manifest.get("artifact_sha256") != dict(artifact_sha256):
        raise RuntimeError("manifest.json did not round-trip its artifact hashes")

    for name, expected in artifact_sha256.items():
        actual = _sha256_file(out / name)
        if actual != expected:
            raise RuntimeError(
                f"artifact hash verification failed for {name!r} "
                f"(expected {expected}, found {actual})"
            )

    _write_json(
        out / "RUN_OK",
        {
            "status": "ok",
            "workload_digest_sha256": digest,
            "manifest_sha256": _sha256_file(out / "manifest.json"),
            "artifacts_verified": sorted(artifact_sha256),
            "artifact_count": len(artifact_sha256),
        },
    )

    if make_read_only:
        for name in [*artifact_sha256, "manifest.json", "RUN_OK"]:
            _seal(out / name)

    return SuiteRunManifest(
        output_dir=out,
        workload_digest_sha256=digest,
        artifact_sha256=dict(artifact_sha256),
        blinding_clean=bool(blinding_clean),
    )

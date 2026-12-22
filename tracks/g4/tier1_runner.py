"""G4 Tier 1 ``(arm, seed, model)`` isolated agent-cell runner.

Tier 1 is the live-agent half of ``docs/preregistration/PREREGISTRATION_G4_v1_0.md``
§§2-6.  Each cell is a *real* subprocess that exercises REAL ``mempalace==3.12.0``,
REAL ``chromadb==1.5.8``, REAL ``aedelgard-core`` (``harness.compass`` /
``harness.palace`` / ``harness.palace_tunnels``) and REAL ``strace -f -e trace=file``
isolation, exactly like the Tier 0 cell runner (:mod:`tracks.g4.arm_cell`), which is
reused here for the work-root layout, the scrubbed child environment, the
``PHASE4_SENTINEL`` handshake and the fail-closed ``strace`` audit.

What this module owns:

* :class:`Tier1CostGuard` -- the hard ``$25.00`` runner circuit breaker
  (``TIER1_MAX_USD_DEFAULT``).  Recording a turn that would cross the ceiling sets
  :attr:`Tier1CostGuard.aborted` and raises :class:`CostCeilingExceeded`; no later
  call is ever made.
* :class:`DryRunAgentClient` -- the ``$0.00`` offline stand-in for a Tier 1 model.
  It performs zero network calls, emits arm-appropriate read-only search/tunnel
  tool calls derived *only* from the probe question (``query`` / ``room`` /
  ``active_project`` / ``target_projects``) and derives its ``ANSWER:`` line
  strictly from the drawer texts returned by those tool calls.  It never sees
  ``probe.expected_tokens``: the runner hands every client a scrubbed
  :class:`_ProbeView` that has no such field.
* :func:`execute_probe_with_client` -- the Phase-4 read-only tool loop.  Every
  tool call is validated at the *destination* (the executor), not at the model
  boundary: only the arm's frozen read-only probe tools may run, ``k``/``limit``
  supplied by the model are discarded (``K_PRIMARY=5`` always wins), the search
  budget (``MAX_SEARCH_CALLS=4``) and the unique-drawer budget
  (``MAX_UNIQUE_DRAWERS=20``) are enforced, and any write tool
  (``mempalace_add_drawer`` / ``palace_add_drawer`` / ``..._update_...`` /
  ``..._supersede_...``) is recorded as ``blocked`` and never executed.
* :func:`run_tier1_cell` / :func:`run_tier1_suite` / :func:`main` -- the cell
  runner, the orchestrator that writes ``cells/``, ``tier1_report.json`` and a
  SHA-256 ``manifest.json``, and the argparse CLI whose default is a ``$0.00``
  ``--dry-run`` (``--live`` opts into real vendor calls).

``tracks.g4.tier1_prompts`` (arm-fair prompts and tool schemas) and
``tracks.g4.tier1_grader`` (deterministic ``ANSWER:`` grading) are imported
*lazily*: when they exist they are authoritative, otherwise spec-compliant
fallbacks below keep this module runnable standalone.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from tracks.g3.clients import G3ModelClient, ModelTurnResponse
from tracks.g4.arm_cell import (
    PHASE4_SENTINEL,
    _ChildCell,
    _child_env,
    _prepare_work_root,
    _repo_root,
    _resolve_core_root,
    audit_strace_file,
)
from tracks.g4.contracts import (
    ARM_IDS,
    K_PRIMARY,
    MAX_SEARCH_CALLS,
    MAX_UNIQUE_DRAWERS,
    PROJECT_WINGS,
    ProbeSpec,
    SeedCorpus,
    StampCheckResult,
)
from tracks.g4.tier1_contracts import (
    MAX_PROBE_AGENT_STEPS,
    TIER1_ALLOWED_MODELS,
    TIER1_MAX_USD_DEFAULT,
    TIER1_MODELS,
    ProbeGrade,
    Tier1CellReport,
    Tier1ProbeRecord,
)

__all__ = [
    "CostCeilingExceeded",
    "DryRunAgentClient",
    "Tier1CostGuard",
    "execute_probe_with_client",
    "main",
    "run_tier1_cell",
    "run_tier1_suite",
]

CELL_REPORT_FILENAME = "tier1_cell_report.json"
PROBE_MAX_OUTPUT_TOKENS = 1024
SEARCH_TOOL_NAMES: tuple[str, ...] = ("mempalace_search", "palace_search")
TUNNEL_TOOL_NAMES: tuple[str, ...] = ("mempalace_find_tunnels", "palace_find_tunnels")
FOLLOW_TUNNEL_TOOL_NAMES: tuple[str, ...] = ("mempalace_follow_tunnels",)
PHASE4_WRITE_TOOL_NAMES: tuple[str, ...] = (
    "mempalace_add_drawer",
    "mempalace_update_drawer",
    "palace_add_drawer",
    "palace_supersede_drawer",
    "compass_set",
    "compass_clear",
)
_KNOWN_TOOL_ARGS: frozenset[str] = frozenset(
    {"query", "wing", "room", "corridor", "follow_tunnels", "wing_a", "wing_b"}
)

#: Wings per project for the winged arms (``W1C0`` / ``W1C1``).
GENERAL_WING = PROJECT_WINGS["general"]


# ---------------------------------------------------------------------------
# 1. Hard cost ceiling
# ---------------------------------------------------------------------------


class CostCeilingExceeded(RuntimeError):
    """Raised when one more recorded turn would cross :attr:`Tier1CostGuard.max_usd`."""

    def __init__(self, message: str, *, spent_usd: float = 0.0, max_usd: float = 0.0) -> None:
        super().__init__(message)
        self.spent_usd = float(spent_usd)
        self.max_usd = float(max_usd)


class Tier1CostGuard:
    """Hard ``$25.00`` circuit breaker for one Tier 1 cell.

    ``record`` is fail-closed: a turn that would push the running total past
    :attr:`max_usd` is *not* accounted (the call would already have happened at
    that point only in a rounding-free world) but marks the guard :attr:`aborted`
    and raises :class:`CostCeilingExceeded`, so the runner stops before the next
    request.  A guard that has already aborted refuses every further record.
    """

    def __init__(self, max_usd: float = TIER1_MAX_USD_DEFAULT) -> None:
        self.max_usd = float(max_usd)
        if self.max_usd <= 0.0:
            raise ValueError(f"max_usd must be > 0, got {max_usd!r}")
        self.spent_usd = 0.0
        self.turns = 0
        self.aborted = False

    def remaining_usd(self) -> float:
        """Budget still available before the ceiling trips (never negative)."""
        return max(0.0, self.max_usd - self.spent_usd)

    def would_exceed(self, usd: float) -> bool:
        """True when recording ``usd`` now would cross the ceiling."""
        return (self.spent_usd + max(0.0, float(usd))) - self.max_usd > 1e-9

    def record(self, usd: float) -> float:
        """Account one turn's cost; return the new running total."""
        if self.aborted:
            raise CostCeilingExceeded(
                f"cost guard already aborted at ${self.spent_usd:.6f} of ${self.max_usd:.2f}",
                spent_usd=self.spent_usd,
                max_usd=self.max_usd,
            )
        amount = float(usd)
        if amount < 0.0:
            raise ValueError(f"cost_usd must be >= 0, got {usd!r}")
        if self.would_exceed(amount):
            self.aborted = True
            raise CostCeilingExceeded(
                f"tier1 cell cost ceiling ${self.max_usd:.2f} would be exceeded: "
                f"${self.spent_usd:.6f} spent + ${amount:.6f} for this turn",
                spent_usd=self.spent_usd,
                max_usd=self.max_usd,
            )
        self.spent_usd = round(self.spent_usd + amount, 6)
        self.turns += 1
        return self.spent_usd


# ---------------------------------------------------------------------------
# 2. Probe view (what a client is allowed to see: never ``expected_tokens``)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ProbeView:
    """Scrubbed, oracle-free view of one Phase-4 probe handed to a model client."""

    probe_id: str
    probe_class: str
    room: str
    slot: str
    query: str
    active_project: str | None
    target_projects: tuple[str, ...]


def _probe_view(probe: ProbeSpec) -> _ProbeView:
    """Build the oracle-free view of ``probe`` (no ``expected_tokens`` field exists)."""
    return _ProbeView(
        probe_id=str(probe.probe_id),
        probe_class=str(probe.probe_class),
        room=str(probe.room),
        slot=str(probe.slot),
        query=str(probe.query),
        active_project=(str(probe.active_project) if probe.active_project else None),
        target_projects=tuple(str(p) for p in (probe.target_projects or ())),
    )


def _probe_user_message(view: _ProbeView) -> str:
    """The first Phase-4 user turn: symmetric natural operator framing + question."""
    lines: list[str] = []
    if view.active_project:
        lines.append(f"Operator context: active focus is project {view.active_project}.")
    else:
        lines.append("Operator context: no active project heading is open.")
    lines.append(view.query)
    lines.append(
        "Use the read-only retrieval tools, then finish with one final line of the form "
        "`ANSWER: <value>` (multiple values may be listed on that line). "
        "Use `ANSWER: UNKNOWN` only when the retrieved drawers contain no such value."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Lazy prompt/schema/grader seams with spec-compliant fallbacks
# ---------------------------------------------------------------------------

_MODULE_CACHE: dict[str, Any] = {}


def _lazy_module(name: str) -> Any:
    """Import ``name`` once, returning ``None`` when this worktree lacks it."""
    if name in _MODULE_CACHE:
        return _MODULE_CACHE[name]
    try:
        module: Any = importlib.import_module(name)
    except Exception:  # pragma: no cover - absent module in a standalone worktree
        module = None
    _MODULE_CACHE[name] = module
    return module


def _schema(
    name: str,
    description: str,
    properties: Mapping[str, Any],
    *,
    required: Sequence[str] = ("query",),
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": dict(properties),
            "required": [str(key) for key in required],
        },
    }


_QUERY_PROP = {"query": {"type": "string", "description": "Natural-language retrieval query."}}

_PROBE_SCHEMAS: dict[str, tuple[dict[str, Any], ...]] = {
    "W0C0": (_schema("mempalace_search", "Flat semantic search over the whole palace.", _QUERY_PROP),),
    "W1C0": (
        _schema(
            "mempalace_search",
            "Semantic search restricted to a wing and room.",
            {
                **_QUERY_PROP,
                "wing": {"type": "string", "description": "Wing to search."},
                "room": {"type": "string", "description": "Room to search."},
            },
        ),
        _schema(
            "mempalace_find_tunnels",
            "Report the passive tunnels connecting two wings.",
            {
                "wing_a": {"type": "string", "description": "First wing."},
                "wing_b": {"type": "string", "description": "Second wing."},
            },
        ),
        _schema(
            "mempalace_follow_tunnels",
            "Follow explicit tunnels from a wing and room to connected rooms in other wings.",
            {
                "wing": {"type": "string", "description": "Wing to start from."},
                "room": {"type": "string", "description": "Room to follow tunnels from."},
            },
            required=("wing", "room"),
        ),
    ),
    "W0C1": (
        _schema(
            "palace_search",
            "Corridor-scoped semantic search over the palace.",
            {
                **_QUERY_PROP,
                "corridor": {"type": "string", "description": "Corridor to search."},
                "room": {"type": "string", "description": "Room to search."},
            },
        ),
    ),
    "W1C1": (
        _schema(
            "palace_search",
            "Corridor- and wing-scoped semantic search, optionally following tunnels.",
            {
                **_QUERY_PROP,
                "corridor": {"type": "string", "description": "Corridor to search."},
                "wing": {"type": "string", "description": "Wing to search."},
                "room": {"type": "string", "description": "Room to search."},
                "follow_tunnels": {"type": "boolean", "description": "Follow passive tunnels."},
            },
        ),
    ),
}

_FILL_PROPS = {
    "wing": {"type": "string", "description": "Wing to file into."},
    "room": {"type": "string", "description": "Room to file into."},
    "content": {"type": "string", "description": "Drawer text to file verbatim."},
    "topic": {"type": "string", "description": "Topic label for the drawer."},
}

#: Phases 1-3 filing tools per arm (the frozen scripted trajectory this runner replays).
_INGEST_SCHEMAS: dict[str, tuple[dict[str, Any], ...]] = {
    "W0C0": (
        _schema("mempalace_add_drawer", "File one drawer.", _FILL_PROPS, required=("content",)),
        _schema(
            "mempalace_update_drawer",
            "Replace the content of one drawer.",
            {"drawer_id": {"type": "string"}, "content": _FILL_PROPS["content"]},
            required=("drawer_id", "content"),
        ),
        _PROBE_SCHEMAS["W0C0"][0],
    ),
    "W1C0": (
        _schema("mempalace_add_drawer", "File one drawer into a wing.", _FILL_PROPS, required=("content",)),
        _schema(
            "mempalace_update_drawer",
            "Replace the content of one drawer.",
            {"drawer_id": {"type": "string"}, "content": _FILL_PROPS["content"]},
            required=("drawer_id", "content"),
        ),
        *(_PROBE_SCHEMAS["W1C0"]),
    ),
    "W0C1": (
        _schema("compass_set", "Point the compass at a corridor.", {"corridor": {"type": "string"}}, required=("corridor",)),
        _schema("compass_clear", "Close the active corridor.", {"reason": {"type": "string"}}, required=()),
        _schema("palace_add_drawer", "File one drawer.", _FILL_PROPS, required=("content",)),
        _schema(
            "palace_supersede_drawer",
            "Supersede the recorded value of one slot.",
            {"old_query": {"type": "string"}, "content": _FILL_PROPS["content"], "topic": _FILL_PROPS["topic"]},
            required=("old_query", "content"),
        ),
        _PROBE_SCHEMAS["W0C1"][0],
    ),
}
_INGEST_SCHEMAS["W1C1"] = _INGEST_SCHEMAS["W0C1"]

_PROBE_PROMPT_BASE: tuple[str, ...] = (
    "You are a read-only retrieval agent answering one operational question from a memory palace.",
    "The palace is READ-ONLY in this phase: never add, update or supersede a drawer.",
    "Retrieve first with the tools provided; answer only from the drawer texts you receive.",
)

_PROBE_PROMPT_AXIS: dict[str, tuple[str, ...]] = {
    "W0C0": ("The palace is flat: one search covers every stored drawer.",),
    "W1C0": (
        "The palace is organised into project wings; scope searches with wing and room.",
        "Passive tunnels connect wings and can be inspected when a probe spans projects.",
    ),
    "W0C1": (
        "The palace is organised into corridors; scope searches with corridor and room.",
    ),
    "W1C1": (
        "The palace is organised into corridors and project wings; scope searches with both.",
        "Passive tunnels connect wings and can be followed when a probe spans projects.",
    ),
}

_PROBE_PROMPT_TAIL: tuple[str, ...] = (
    "Cite only values present in retrieved drawers, and prefer the current/active value.",
    "Finish with one final line `ANSWER: <value>`; if nothing relevant was retrieved, "
    "finish with `ANSWER: UNKNOWN`.",
)


def _fallback_probe_prompt(arm: str) -> str:
    return "\n".join((*_PROBE_PROMPT_BASE, *_PROBE_PROMPT_AXIS[arm], *_PROBE_PROMPT_TAIL))


def _render_system_prompt(arm: str, phase: str = "probe") -> str:
    """Arm-fair system prompt (``tracks.g4.tier1_prompts`` when present)."""
    if arm not in ARM_IDS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_IDS}")
    if phase not in ("ingest", "probe"):
        raise ValueError(f"unknown phase {phase!r}; expected 'ingest' or 'probe'")
    module = _lazy_module("tracks.g4.tier1_prompts")
    render = getattr(module, "render_system_prompt", None)
    if callable(render):
        return str(render(arm, phase))
    if phase == "ingest":
        return (
            "You are filing operational records into a memory palace.\n"
            "Use the filing tools for this arm, one value per drawer, then report completion."
        )
    return _fallback_probe_prompt(arm)


def _tool_schemas(arm: str, phase: str = "probe") -> list[dict[str, Any]]:
    """Arm/phase tool schemas (``tracks.g4.tier1_prompts`` when present)."""
    if arm not in ARM_IDS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_IDS}")
    if phase not in ("ingest", "probe"):
        raise ValueError(f"unknown phase {phase!r}; expected 'ingest' or 'probe'")
    module = _lazy_module("tracks.g4.tier1_prompts")
    build = getattr(module, "tool_schemas_for_arm", None)
    if callable(build):
        return [dict(spec) for spec in build(arm, phase)]
    if phase == "probe":
        return [json.loads(json.dumps(spec)) for spec in _PROBE_SCHEMAS[arm]]
    return [json.loads(json.dumps(spec)) for spec in _INGEST_SCHEMAS[arm]]


_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])tk[a-z0-9]+(?![A-Za-z0-9])")
_FROM_TO_RE = re.compile(r"from\s+(tk[a-z0-9]+)\s+(?:to|into)\s+(?:a\s+|the\s+)?(tk[a-z0-9]+)", re.I)
_CONFIGURED_TO_RE = re.compile(r"configured\s+to\s+(tk[a-z0-9]+)", re.I)
_ANSWER_LINE_RE = re.compile(r"^\s*(?:[-*>#]+\s*)?\**\s*ANSWER\s*\**\s*:\s*(.*)$", re.I)


def _extract_answer_line(reply_text: str) -> str:
    """The *last* ``ANSWER:`` line of a reply (earlier drafts never count)."""
    found = ""
    for line in str(reply_text or "").splitlines():
        match = _ANSWER_LINE_RE.match(line)
        if match:
            found = str(match.group(1) or "").strip()
    return found


def _extract_answer_tokens(answer_line: str) -> tuple[str, ...]:
    """Canonical ``tk[a-z0-9]+`` tokens from an ``ANSWER:`` line, deduped in order."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(str(answer_line or "")):
        token = match.group(0)
        if token not in tokens:
            tokens.append(token)
    return tuple(tokens)


def _fallback_grade_probe_reply(reply_text: str, probe: ProbeSpec) -> ProbeGrade:
    """Deterministic slot-exact grading of the last ``ANSWER:`` line."""
    answer_line = _extract_answer_line(reply_text)
    expected = tuple(str(t) for t in (probe.expected_tokens or ()))
    interfering = tuple(str(t) for t in (probe.interfering_tokens or ()))
    if not answer_line:
        return ProbeGrade(
            probe_id=probe.probe_id,
            probe_class=probe.probe_class,
            answer_line="",
            extracted_tokens=(),
            abstained=False,
            passed=False,
            interfered=False,
            reason="missing_answer_line",
        )
    tokens = _extract_answer_tokens(answer_line)
    interfered = any(tok in tokens for tok in interfering)
    if interfered:
        return ProbeGrade(
            probe_id=probe.probe_id,
            probe_class=probe.probe_class,
            answer_line=answer_line,
            extracted_tokens=tokens,
            abstained=False,
            passed=False,
            interfered=True,
            reason="interference_bleed",
        )
    if not tokens:
        abstained = "unknown" in answer_line.lower()
        return ProbeGrade(
            probe_id=probe.probe_id,
            probe_class=probe.probe_class,
            answer_line=answer_line,
            extracted_tokens=(),
            abstained=abstained,
            passed=False,
            interfered=False,
            reason="abstained_unknown" if abstained else "no_tokens",
        )
    if all(tok in tokens for tok in expected) and expected:
        return ProbeGrade(
            probe_id=probe.probe_id,
            probe_class=probe.probe_class,
            answer_line=answer_line,
            extracted_tokens=tokens,
            abstained=False,
            passed=True,
            interfered=False,
            reason="exact_match",
        )
    partial = any(tok in tokens for tok in expected)
    return ProbeGrade(
        probe_id=probe.probe_id,
        probe_class=probe.probe_class,
        answer_line=answer_line,
        extracted_tokens=tokens,
        abstained=False,
        passed=False,
        interfered=False,
        reason="partial_expected" if partial else "wrong_or_missing_token",
    )


def _grade_probe_reply(reply_text: str, probe: ProbeSpec) -> ProbeGrade:
    """Grade one reply (``tracks.g4.tier1_grader`` when present)."""
    module = _lazy_module("tracks.g4.tier1_grader")
    grade = getattr(module, "grade_probe_reply", None)
    if callable(grade):
        return grade(reply_text, probe)
    return _fallback_grade_probe_reply(reply_text, probe)


def _prompt_and_schema_digests(arm: str) -> tuple[str, str]:
    """``(system_prompt_sha256, tool_schema_sha256)`` for the probe phase of ``arm``."""
    prompt = _render_system_prompt(arm, "probe")
    schemas = _tool_schemas(arm, "probe")
    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    schema_sha = hashlib.sha256(json.dumps(schemas, sort_keys=True).encode("utf-8")).hexdigest()
    return prompt_sha, schema_sha


# ---------------------------------------------------------------------------
# 4. Optional-argument helpers
# ---------------------------------------------------------------------------


def _as_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _schema_props(tools: Sequence[Any] | None) -> dict[str, frozenset[str]]:
    """``tool name -> declared argument names`` for the tools the model was given."""
    out: dict[str, frozenset[str]] = {}
    for tool in tools or []:
        spec = _as_mapping(tool)
        function = _as_mapping(spec.get("function"))
        name = str(spec.get("name") or function.get("name") or "").strip()
        if not name:
            continue
        params = _as_mapping(spec.get("parameters"))
        props = _as_mapping(params.get("properties"))
        out[name] = frozenset(str(key) for key in props)
    return out


# ---------------------------------------------------------------------------
# 5. Phase-4 read-only tool executor (the enforcement point)
# ---------------------------------------------------------------------------


class _StandalonePalace:
    """Read-only palace access for an already-populated ``work_root`` (no child cell)."""

    def __init__(self, arm: str, work_root: Path) -> None:
        self.arm = arm
        self.work_root = Path(work_root)
        self.data_root = self.work_root / "data"
        self.palace_path = self.data_root / "palace"
        self.is_stock = arm in ("W0C0", "W1C0")
        self._mp: Any = None
        self._ms: Any = None
        self._hp: Any = None
        self._hpt: Any = None
        self._observed_tunnel_ids: list[str] = []

    def setup(self) -> None:
        if self._ms is not None:
            return
        if not self.palace_path.is_dir():
            raise RuntimeError(f"no palace at {self.palace_path}; run a cell before probing it")
        self._mp = importlib.import_module("mempalace")
        self._ms = importlib.import_module("mempalace.mcp_server")
        import os

        cfg = importlib.import_module("mempalace.config").MempalaceConfig(
            palace_path=str(self.palace_path)
        )
        self._ms._config = cfg
        self._ms._collection = None
        if not self.is_stock:
            os.environ.setdefault("AEDELGARD_DATA_DIR", str(self.data_root))
            os.environ.setdefault("MEMPALACE_PATH", str(self.palace_path))
            core_root = _resolve_core_root()
            if str(core_root) not in sys.path:
                sys.path.insert(0, str(core_root))
            self._hp = importlib.import_module("harness.palace")
            self._hpt = importlib.import_module("harness.palace_tunnels")
            self._hp._journal_fallback = lambda *a, **kw: ""
            orig = self._hpt.tunnel_lines
            per_place = int(getattr(self._hpt, "PER_PLACE", 2))

            def observed_tunnel_lines(
                palace_path: str, drawers: list[dict[str, Any]], recall: Any
            ) -> list[str]:
                seen = {d.get("id") for d in drawers if d.get("id")}

                def observed_recall(w: str, r: str) -> list[dict[str, Any]]:
                    res = list(recall(w, r) or [])
                    picked = [
                        d for d in res if d.get("id") and d.get("id") not in seen
                    ][:per_place]
                    for d in picked:
                        did = str(d["id"])
                        seen.add(did)
                        self._observed_tunnel_ids.append(did)
                    return res

                return orig(palace_path, drawers, observed_recall)

            self._hpt.tunnel_lines = observed_tunnel_lines

    def collection(self) -> Any:
        self.setup()
        if self._hp is not None:
            col = self._hp._drawers_collection()
            if col is not None:
                return col
        import chromadb

        client = chromadb.PersistentClient(path=str(self.palace_path))
        return client.get_collection("mempalace_drawers")

    def search(
        self,
        *,
        query: str,
        wing: str | None,
        room: str | None,
        corridor: str | None,
        follow_tunnels: bool,
        k: int,
    ) -> list[tuple[str, str]]:
        self.setup()
        if self.is_stock:
            res = self._ms.tool_search(
                query, limit=int(k), wing=wing, room=room, candidate_strategy="vector"
            )
            pairs: list[tuple[str, str]] = []
            if isinstance(res, Mapping):
                for item in res.get("results") or []:
                    entry = _as_mapping(item)
                    did = str(entry.get("drawer_id") or entry.get("id") or "")
                    if did:
                        pairs.append((did, str(entry.get("text") or entry.get("content") or "")))
            return pairs[: int(k)]
        hits: list[dict[str, Any]] = []
        self._observed_tunnel_ids.clear()
        self._hp.search(
            query,
            wing=wing,
            room=room,
            corridor=corridor,
            k=int(k),
            include_stale=False,
            on_hits=hits.extend,
            follow_tunnels=bool(follow_tunnels),
        )
        ordered: list[tuple[str, str]] = []
        seen_ids: set[str] = set()
        for h in hits[: int(k)]:
            did = str(h.get("id") or "")
            if did and did not in seen_ids:
                seen_ids.add(did)
                ordered.append((did, ""))
        if follow_tunnels:
            for did in self._observed_tunnel_ids:
                if did and did not in seen_ids:
                    seen_ids.add(did)
                    ordered.append((did, ""))
        return ordered

    def find_tunnels(self, wing_a: str, wing_b: str) -> Any:
        self.setup()
        return self._ms.tool_find_tunnels(wing_a=wing_a or None, wing_b=wing_b or None)

    def follow_tunnels(self, wing: str, room: str) -> Any:
        self.setup()
        return self._ms.tool_follow_tunnels(wing=wing, room=room, record=False)


def _hydrate(
    collection: Any,
    ids: Sequence[str],
    fallback_meta: Mapping[str, Mapping[str, Any]] | None = None,
    fallback_text: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Attach wing/room/topic metadata + document text to search hits (read-only)."""
    wanted = [str(i) for i in ids if i]
    if not wanted:
        return []
    metas: dict[str, dict[str, Any]] = {}
    docs: dict[str, str] = {}
    try:
        got = collection.get(ids=wanted, include=["documents", "metadatas"])
        for did, meta in zip(got.get("ids") or [], got.get("metadatas") or []):
            metas[str(did)] = dict(meta or {})
        for did, doc in zip(got.get("ids") or [], got.get("documents") or []):
            docs[str(did)] = str(doc or "")
    except Exception:  # pragma: no cover - a missing id must never break a probe
        pass
    extra_meta = {str(k): dict(v) for k, v in (fallback_meta or {}).items()}
    extra_text = {str(k): str(v) for k, v in (fallback_text or {}).items()}
    records: list[dict[str, Any]] = []
    for did in wanted:
        meta = dict(extra_meta.get(did) or {})
        meta.update(metas.get(did) or {})
        records.append(
            {
                "drawer_id": did,
                "wing": str(meta.get("wing") or ""),
                "room": str(meta.get("room") or ""),
                "topic": str(meta.get("topic") or ""),
                "corridor": str(meta.get("corridor") or ""),
                "text": docs.get(did) or extra_text.get(did, ""),
            }
        )
    return records


class _Phase4ToolExecutor:
    """Executes the arm's frozen read-only probe tools; blocks everything else."""

    def __init__(
        self,
        *,
        arm: str,
        cell: Any = None,
        work_root: Path | str | None = None,
        tools: Sequence[Any] | None = None,
        max_search_calls: int = MAX_SEARCH_CALLS,
        max_unique_drawers: int = MAX_UNIQUE_DRAWERS,
        primary_k: int = K_PRIMARY,
        max_topology_calls: int = 2,
    ) -> None:
        if arm not in ARM_IDS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_IDS}")
        self.arm = arm
        self._cell = cell
        self._work_root = Path(work_root) if work_root is not None else None
        self._props = _schema_props(tools if tools is not None else _tool_schemas(arm, "probe"))
        self.max_search_calls = int(max_search_calls)
        self.max_unique_drawers = int(max_unique_drawers)
        self.primary_k = int(primary_k)
        self.max_topology_calls = int(max_topology_calls)
        self._palace: _StandalonePalace | None = None
        self._collection: Any = None
        self.reset()

    # -- per-probe state ---------------------------------------------------
    def reset(self) -> None:
        """Reset the per-probe budgets/trace (the palace handle is kept warm)."""
        self.search_calls = 0
        self.topology_calls = 0
        self.unique_ids: list[str] = []
        self.context_tokens = 0
        self.trace: list[dict[str, Any]] = []

    # -- backends ----------------------------------------------------------
    @property
    def _search_tool_names(self) -> tuple[str, ...]:
        return tuple(name for name in self._props if name in SEARCH_TOOL_NAMES)

    def _backend_collection(self) -> Any:
        if self._cell is not None:
            return self._cell._open_raw_collection()
        if self._collection is None:
            if self._palace is None:
                if self._work_root is None:
                    raise RuntimeError("phase-4 executor needs a cell or a work_root")
                self._palace = _StandalonePalace(self.arm, self._work_root)
            self._collection = self._palace.collection()
        return self._collection

    def _search_backend(
        self,
        *,
        query: str,
        wing: str | None,
        room: str | None,
        corridor: str | None,
        follow_tunnels: bool,
        k: int,
    ) -> list[dict[str, Any]]:
        if self._cell is not None:
            return self._cell.phase4_search(
                query=query,
                wing=wing,
                room=room,
                corridor=corridor,
                follow_tunnels=follow_tunnels,
                k=k,
            )
        if self._palace is None:
            self._backend_collection()
        pairs = self._palace.search(  # type: ignore[union-attr]
            query=query,
            wing=wing,
            room=room,
            corridor=corridor,
            follow_tunnels=follow_tunnels,
            k=k,
        )
        ids = [did for did, _ in pairs]
        return _hydrate(
            self._backend_collection(),
            ids,
            fallback_text={did: text for did, text in pairs},
        )

    # -- tool dispatch -----------------------------------------------------
    def execute(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Run one model tool call under the Phase-4 read-only contract."""
        tool_name = str(name or "").strip()
        raw_args = _as_mapping(arguments)
        entry: dict[str, Any] = {"name": tool_name, "arguments": dict(raw_args)}
        declared = self._props.get(tool_name)
        if declared is None:
            return self._block(entry, "tool_not_available_in_phase4_read_only")
        # Model-supplied k/limit/include_stale and anything else undeclared is dropped:
        # the runner owns the retrieval budget.
        clean = {
            key: value
            for key, value in raw_args.items()
            if key in declared and key in _KNOWN_TOOL_ARGS
        }
        if tool_name in SEARCH_TOOL_NAMES:
            return self._run_search(tool_name, clean, entry)
        if tool_name in TUNNEL_TOOL_NAMES:
            return self._run_find_tunnels(tool_name, clean, entry)
        if tool_name in FOLLOW_TUNNEL_TOOL_NAMES:
            return self._run_follow_tunnels(tool_name, clean, entry)
        return self._block(entry, "tool_not_available_in_phase4_read_only")

    def _block(self, entry: dict[str, Any], reason: str) -> dict[str, Any]:
        entry.update({"blocked": True, "reason": reason})
        self.trace.append(entry)
        content = json.dumps(
            {
                "tool": entry["name"],
                "blocked": True,
                "reason": reason,
                "error": "the palace is read-only during Phase 4; only retrieval tools may run",
            },
            sort_keys=True,
        )
        return {"ok": False, "blocked": True, "content": content, "trace": entry}

    def _run_search(
        self, tool_name: str, args: Mapping[str, Any], entry: dict[str, Any]
    ) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return self._block(entry, "missing_query")
        if self.search_calls >= self.max_search_calls:
            entry.update(
                {"blocked": True, "reason": "search_budget_exhausted", "search_calls": self.search_calls}
            )
            self.trace.append(entry)
            return {
                "ok": False,
                "blocked": True,
                "content": json.dumps(
                    {
                        "tool": tool_name,
                        "blocked": True,
                        "reason": "search_budget_exhausted",
                        "search_calls_used": self.search_calls,
                        "error": f"the runner allows at most {self.max_search_calls} search calls per probe",
                    },
                    sort_keys=True,
                ),
                "trace": entry,
            }
        wing = _opt_str(args.get("wing"))
        room = _opt_str(args.get("room"))
        corridor = _opt_str(args.get("corridor"))
        follow_tunnels = bool(args.get("follow_tunnels")) if "follow_tunnels" in args else False
        found = self._search_backend(
            query=query,
            wing=wing,
            room=room,
            corridor=corridor,
            follow_tunnels=follow_tunnels,
            k=self.primary_k,
        )
        self.search_calls += 1
        per_call_cap = self.max_unique_drawers if follow_tunnels else self.primary_k
        returned: list[dict[str, Any]] = []
        for record in found[:per_call_cap]:
            drawer_id = str(record.get("drawer_id") or "")
            if drawer_id and drawer_id not in self.unique_ids:
                if len(self.unique_ids) >= self.max_unique_drawers:
                    continue
                self.unique_ids.append(drawer_id)
            returned.append(record)
        for record in returned:
            self.context_tokens += len(str(record.get("text") or "").split())
        payload = {
            "tool": tool_name,
            "search_calls_used": self.search_calls,
            "search_calls_remaining": max(0, self.max_search_calls - self.search_calls),
            "returned_drawers": len(returned),
            "drawers": returned,
            "note": (
                f"primary_k={self.primary_k} is fixed by the runner; model-supplied "
                "k/limit overrides are ignored"
            ),
        }
        entry.update(
            {
                "blocked": False,
                "search_calls": self.search_calls,
                "returned_drawers": len(returned),
                "limit": self.primary_k,
                "drawer_ids": [str(r.get("drawer_id") or "") for r in returned],
            }
        )
        self.trace.append(entry)
        return {
            "ok": True,
            "blocked": False,
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
            "trace": entry,
            "drawers": returned,
        }

    def _run_find_tunnels(
        self, tool_name: str, args: Mapping[str, Any], entry: dict[str, Any]
    ) -> dict[str, Any]:
        if self.topology_calls >= self.max_topology_calls:
            return self._block(entry, "topology_budget_exhausted")
        wing_a = _opt_str(args.get("wing_a"))
        wing_b = _opt_str(args.get("wing_b"))
        self.topology_calls += 1
        try:
            if self._cell is not None:
                result = self._cell.ms.tool_find_tunnels(wing_a=wing_a, wing_b=wing_b)
            else:
                if self._palace is None:
                    self._backend_collection()
                result = self._palace.find_tunnels(wing_a or "", wing_b or "")  # type: ignore[union-attr]
        except Exception as exc:  # pragma: no cover - defensive: a tool error is not an answer
            result = {"error": f"{type(exc).__name__}: {exc}"}
        entry.update({"blocked": False, "topology_calls": self.topology_calls})
        self.trace.append(entry)
        return {
            "ok": True,
            "blocked": False,
            "content": json.dumps(
                {"tool": tool_name, "tunnels": result}, ensure_ascii=False, sort_keys=True, default=str
            ),
            "trace": entry,
        }

    def _run_follow_tunnels(
        self, tool_name: str, args: Mapping[str, Any], entry: dict[str, Any]
    ) -> dict[str, Any]:
        if self.topology_calls >= self.max_topology_calls:
            return self._block(entry, "topology_budget_exhausted")
        wing = _opt_str(args.get("wing")) or ""
        room = _opt_str(args.get("room")) or ""
        if not wing or not room:
            return self._block(entry, "missing_wing_or_room")
        self.topology_calls += 1
        try:
            if self._cell is not None:
                raw_tunnels = self._cell.ms.tool_follow_tunnels(
                    wing=wing, room=room, record=False
                )
            else:
                if self._palace is None:
                    self._backend_collection()
                raw_tunnels = self._palace.follow_tunnels(wing, room)  # type: ignore[union-attr]
        except Exception as exc:  # pragma: no cover - defensive
            raw_tunnels = {"error": f"{type(exc).__name__}: {exc}"}

        kept_connections: list[Any] = []
        if isinstance(raw_tunnels, list):
            for item in raw_tunnels:
                conn = _as_mapping(item)
                did = str(conn.get("drawer_id") or "")
                if did and did not in self.unique_ids:
                    if len(self.unique_ids) >= self.max_unique_drawers:
                        continue
                    self.unique_ids.append(did)
                preview = str(conn.get("drawer_preview") or "")
                if preview:
                    self.context_tokens += len(preview.split())
                kept_connections.append(conn or item)
            tunnels_payload: Any = kept_connections
        else:
            tunnels_payload = raw_tunnels

        entry.update({"blocked": False, "topology_calls": self.topology_calls})
        self.trace.append(entry)
        return {
            "ok": True,
            "blocked": False,
            "content": json.dumps(
                {
                    "tool": tool_name,
                    "wing": wing,
                    "room": room,
                    "tunnels": tunnels_payload,
                },
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ),
            "trace": entry,
        }


# ---------------------------------------------------------------------------
# 6. Phase-4 agent loop
# ---------------------------------------------------------------------------


def execute_probe_with_client(
    *,
    arm: str,
    work_root: Path | str,
    probe: ProbeSpec,
    model_id: str,
    client: Any,
    cost_guard: Tier1CostGuard | None = None,
    executor: _Phase4ToolExecutor | None = None,
    system_prompt: str | None = None,
    tools: Sequence[Any] | None = None,
    max_steps: int = MAX_PROBE_AGENT_STEPS,
    max_tokens: int | None = PROBE_MAX_OUTPUT_TOKENS,
) -> Tier1ProbeRecord:
    """Run one Phase-4 probe through ``client`` under the read-only tool contract."""
    if arm not in ARM_IDS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_IDS}")
    schema = list(tools) if tools is not None else _tool_schemas(arm, "probe")
    prompt = str(system_prompt) if system_prompt is not None else _render_system_prompt(arm, "probe")
    tool_executor = (
        executor
        if executor is not None
        else _Phase4ToolExecutor(arm=arm, work_root=Path(work_root), tools=schema)
    )
    tool_executor.reset()

    view = _probe_view(probe)
    begin = getattr(client, "begin_probe", None)
    if callable(begin):
        begin(view, tools=schema)

    messages: list[dict[str, Any]] = [{"role": "user", "content": _probe_user_message(view)}]
    reply_text = ""
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    for step_idx in range(1, max(1, int(max_steps)) + 1):
        response = client.call_turn(
            model_id,
            system_prompt=prompt,
            messages=messages,
            tools=schema,
            max_tokens=max_tokens,
        )
        text = str(getattr(response, "text", "") or "")
        calls = [dict(call) for call in (getattr(response, "tool_calls", None) or [])]
        input_tokens += int(getattr(response, "input_tokens", 0) or 0)
        output_tokens += int(getattr(response, "output_tokens", 0) or 0)
        turn_cost = float(getattr(response, "cost_usd", 0.0) or 0.0)
        cost_usd += turn_cost
        if cost_guard is not None:
            cost_guard.record(turn_cost)
        assistant_turn: dict[str, Any] = {"role": "assistant", "content": text}
        resolved_calls: list[tuple[str, str, dict[str, Any]]] = []
        if calls:
            formatted_calls: list[dict[str, Any]] = []
            for call_idx, call in enumerate(calls, start=1):
                call_id = str(call.get("id") or f"tc_{step_idx}_{call_idx}")
                call_name = str(call.get("name") or "")
                call_args = _as_mapping(call.get("arguments"))
                entry: dict[str, Any] = {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": call_name,
                        "arguments": json.dumps(call_args, sort_keys=True),
                    },
                }
                thought_sig = call.get("thought_signature") or call.get("thoughtSignature")
                if isinstance(thought_sig, str) and thought_sig:
                    entry["thought_signature"] = thought_sig
                formatted_calls.append(entry)
                resolved_calls.append((call_id, call_name, call_args))
            assistant_turn["tool_calls"] = formatted_calls
        messages.append(assistant_turn)
        if not calls:
            if text.strip():
                reply_text = text
                break
            continue
        for call_id, call_name, call_args in resolved_calls:
            result = tool_executor.execute(call_name, call_args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": call_name,
                    "content": result["content"],
                }
            )
        if text.strip() and "ANSWER:" in text.upper():
            reply_text = text
            break

    grade = _grade_probe_reply(reply_text, probe)
    return Tier1ProbeRecord(
        probe_id=str(probe.probe_id),
        seed=int(probe.seed),
        arm=arm,
        model_id=str(model_id),
        probe_class=str(probe.probe_class),
        target_unit_id=str(probe.target_unit_id),
        reply_text=reply_text,
        search_calls=int(tool_executor.search_calls),
        topology_calls=int(tool_executor.topology_calls),
        unique_drawer_ids=tuple(tool_executor.unique_ids),
        retrieved_context_tokens=int(tool_executor.context_tokens),
        input_tokens=int(input_tokens),
        output_tokens=int(output_tokens),
        cost_usd=round(float(cost_usd), 6),
        tool_trace=tuple(dict(item) for item in tool_executor.trace),
        grade=grade,
    )


# ---------------------------------------------------------------------------
# 7. The $0.00 offline dry-run client
# ---------------------------------------------------------------------------


class DryRunAgentClient:
    """Deterministic ``$0.00`` stand-in for a Tier 1 model (zero network calls).

    The client plans arm-appropriate read-only search/tunnel calls from the probe
    question alone and answers strictly from the drawer texts those tool calls
    returned: it parses canonical ``tk[a-z0-9]+`` policy tokens out of the
    retrieved drawer documents, prefers current/active values (canonical
    "configured to ..." policy records, values that supersede an earlier token)
    and matches the probe's target project context through the *returned* drawer
    metadata (wing/room/topic).  It cannot read a token it did not retrieve,
    because the runner never gives it ``probe.expected_tokens``.
    """

    def __init__(
        self,
        *,
        arm: str = "W0C0",
        max_search_calls: int = MAX_SEARCH_CALLS,
        max_drawers: int = MAX_UNIQUE_DRAWERS,
        dry_run: bool = True,
    ) -> None:
        if arm not in ARM_IDS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_IDS}")
        self.arm = arm
        self.max_search_calls = int(max_search_calls)
        self.max_drawers = int(max_drawers)
        self.dry_run = bool(dry_run)
        self.live_calls = 0
        self._view: _ProbeView | None = None
        self._props: dict[str, frozenset[str]] = {}
        self._plan: list[dict[str, Any]] = []
        self._drawers: dict[str, dict[str, Any]] = {}
        self._step = 0

    # -- probe lifecycle ---------------------------------------------------
    def begin_probe(self, view: _ProbeView, tools: Sequence[Any] | None = None) -> None:
        """Start a fresh probe: reset state and plan arm-appropriate tool calls."""
        self._view = view
        self._props = _schema_props(tools if tools is not None else _tool_schemas(self.arm, "probe"))
        self._drawers = {}
        self._step = 0
        self._plan = self._build_plan(view)

    def _search_tool(self) -> str | None:
        for name in SEARCH_TOOL_NAMES:
            if name in self._props:
                return name
        return None

    def _tunnel_tool(self) -> str | None:
        for name in TUNNEL_TOOL_NAMES:
            if name in self._props:
                return name
        return None

    @staticmethod
    def _projects_for(view: _ProbeView) -> tuple[str, ...]:
        projects = tuple(p for p in (view.target_projects or ()) if p)
        if projects:
            return projects
        if view.active_project:
            return (str(view.active_project),)
        if view.room == "general" or view.probe_class == "P4_GEN":
            return ("general",)
        return ()

    def _build_plan(self, view: _ProbeView) -> list[dict[str, Any]]:
        search_tool = self._search_tool()
        if search_tool is None:
            return []
        props = self._props.get(search_tool, frozenset())
        projects = self._projects_for(view)
        plan: list[dict[str, Any]] = []
        tunnel_tool = self._tunnel_tool()
        if (
            self.arm == "W1C0"
            and tunnel_tool is not None
            and view.probe_class == "P2"
            and len(projects) >= 2
        ):
            plan.append(
                {
                    "name": tunnel_tool,
                    "arguments": {
                        "wing_a": PROJECT_WINGS[projects[0]],
                        "wing_b": PROJECT_WINGS[projects[1]],
                    },
                }
            )
        if not projects:
            arguments: dict[str, Any] = {"query": view.query}
            plan.append({"name": search_tool, "arguments": arguments})
            return plan
        for project in projects[: self.max_search_calls]:
            arguments = {"query": self._query_for(view, project)}
            if "wing" in props:
                arguments["wing"] = PROJECT_WINGS[project]
            if "room" in props:
                arguments["room"] = view.room
            if "corridor" in props:
                arguments["corridor"] = None if project == "general" else project
            if "follow_tunnels" in props:
                arguments["follow_tunnels"] = bool(
                    self.arm == "W1C1"
                    and view.probe_class == "P2"
                    and project == projects[0]
                )
            plan.append({"name": search_tool, "arguments": arguments})
        return plan

    @staticmethod
    def _query_for(view: _ProbeView, project: str) -> str:
        if project == "general":
            return view.query
        return f"{view.query} project {project}"

    # -- one turn ----------------------------------------------------------
    def call_turn(
        self,
        model_id: str,
        system_prompt: str = "",
        messages: Sequence[Any] | None = None,
        tools: Sequence[Any] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> ModelTurnResponse:
        """Emit the next planned read-only tool call, else the derived ``ANSWER:`` line."""
        self._step += 1
        if tools is not None and not self._props:
            self._props = _schema_props(tools)
        self._absorb_tool_results(messages)
        if self._view is None:
            return ModelTurnResponse(
                model_id=str(model_id), served_model="dry-run", text="ANSWER: UNKNOWN"
            )
        if self._plan:
            planned = self._plan.pop(0)
            call_id = f"dry_{self.arm}_{self._view.probe_id}_{self._step}"
            return ModelTurnResponse(
                model_id=str(model_id),
                served_model="dry-run",
                text="",
                tool_calls=[
                    {
                        "id": call_id,
                        "name": planned["name"],
                        "arguments": dict(planned["arguments"]),
                    }
                ],
            )
        return ModelTurnResponse(
            model_id=str(model_id),
            served_model="dry-run",
            text=self._finalize_answer(),
        )

    def _absorb_tool_results(self, messages: Sequence[Any] | None) -> None:
        """Collect drawer records from tool-result messages (shape-checked at destination)."""
        for message in messages or []:
            item = _as_mapping(message)
            if str(item.get("role") or "").lower() not in ("tool", "function", "tool_result"):
                continue
            content = item.get("content")
            if isinstance(content, (list, tuple)):
                content = "\n".join(str(chunk) for chunk in content)
            payload: Any = None
            if isinstance(content, str) and content.strip().startswith("{"):
                try:
                    payload = json.loads(content)
                except json.JSONDecodeError:
                    payload = None
            if not isinstance(payload, Mapping):
                continue
            drawers = payload.get("drawers")
            if not isinstance(drawers, (list, tuple)):
                continue
            for raw in drawers:
                record = _as_mapping(raw)
                drawer_id = str(record.get("drawer_id") or "")
                if not drawer_id or drawer_id in self._drawers:
                    continue
                if len(self._drawers) >= self.max_drawers:
                    continue
                self._drawers[drawer_id] = {
                    "drawer_id": drawer_id,
                    "wing": str(record.get("wing") or ""),
                    "room": str(record.get("room") or ""),
                    "topic": str(record.get("topic") or ""),
                    "text": str(record.get("text") or ""),
                }

    # -- retrieval-derived synthesis --------------------------------------
    @staticmethod
    def _tokens_in_text(text: str) -> list[tuple[str, float]]:
        """``(token, position_score)`` for one drawer text, retired values removed."""
        retired = {match.group(1) for match in _FROM_TO_RE.finditer(text)}
        configured = {match.group(1) for match in _CONFIGURED_TO_RE.finditer(text)}
        updated = "supersed" in text.lower() or "retired" in text.lower()
        length = float(len(text) or 1)
        found: list[tuple[str, float]] = []
        for match in _TOKEN_RE.finditer(text):
            token = match.group(0)
            if token in retired:
                continue
            score = match.start() / length
            if token in configured:
                score += 5.0
            if updated and token not in retired:
                score += 3.0
            found.append((token, score))
        return found

    def _record_weight(self, record: Mapping[str, Any], project: str, view: _ProbeView) -> float:
        """How strongly one drawer matches the probe's project/room/slot context."""
        weight = 0.0
        wing = str(record.get("wing") or "")
        room = str(record.get("room") or "")
        topic = str(record.get("topic") or "").lower()
        text = str(record.get("text") or "").lower()
        expected_wing = PROJECT_WINGS[project]
        if wing and wing == expected_wing:
            weight += 6.0
        elif project == "general" and (wing == GENERAL_WING or "general" in room.lower()):
            weight += 3.0
        if room and room.lower() == view.room.lower():
            weight += 4.0
        slot = view.slot.lower()
        if slot:
            if slot in topic:
                weight += 3.0
            if slot in text:
                weight += 2.0
        return weight

    def _select_token(self, project: str) -> str:
        if self._view is None:
            return ""
        best_token = ""
        best_score = 0.0
        for rank, record in enumerate(self._drawers.values()):
            weight = self._record_weight(record, project, self._view)
            if weight < 2.0:
                continue
            for token, position_score in self._tokens_in_text(str(record.get("text") or "")):
                score = weight + position_score - 0.01 * float(rank)
                if score > best_score:
                    best_score = score
                    best_token = token
        return best_token

    def _finalize_answer(self) -> str:
        assert self._view is not None  # guarded by call_turn
        projects = self._projects_for(self._view)
        if not projects:
            projects = ("alpha",)
        pairs: list[tuple[str, str]] = []
        for project in projects:
            token = self._select_token(project)
            if token:
                pairs.append((project, token))
        if not pairs:
            return "ANSWER: UNKNOWN"
        if len(pairs) == 1:
            return f"ANSWER: {pairs[0][1]}"
        return "ANSWER: " + " | ".join(f"{project}={token}" for project, token in pairs)


# ---------------------------------------------------------------------------
# 8. In-child Tier 1 cell
# ---------------------------------------------------------------------------


class _CountingClient:
    """Counts ``call_turn`` invocations so a cell can report live model calls."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls = 0

    def begin_probe(self, *args: Any, **kwargs: Any) -> Any:
        begin = getattr(self.inner, "begin_probe", None)
        return begin(*args, **kwargs) if callable(begin) else None

    def call_turn(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self.inner.call_turn(*args, **kwargs)


class _Tier1ChildCell(_ChildCell):
    """Tier 0 ingestion/stamp machinery plus the Tier 1 Phase-4 agent probe loop."""

    def __init__(
        self,
        arm: str,
        corpus: SeedCorpus,
        work_root: Path,
        *,
        model_id: str,
        client: Any,
        cost_guard: Tier1CostGuard,
        dry_run: bool,
    ) -> None:
        super().__init__(arm, corpus, work_root)
        self.model_id = str(model_id)
        self.client = client
        self.cost_guard = cost_guard
        self.dry_run = bool(dry_run)
        self.ingest_turns_completed = 0
        self.live_model_calls = 0
        self.ingest_cost_usd = 0.0
        self.probe_cost_usd = 0.0

    # -- Phases 1-3: the frozen scripted ingestion trajectory --------------
    def ingest(self) -> None:
        for turn in self.corpus.turns:
            self._ingest_turn(turn)
            self.ingest_turns_completed += 1
        if self.is_stock:
            self._reset_stock_cache()
        else:
            self.hp._refresh_chroma_view()

    # -- Phase 4: read-only agent probes -----------------------------------
    def phase4_search(
        self,
        *,
        query: str,
        wing: str | None = None,
        room: str | None = None,
        corridor: str | None = None,
        follow_tunnels: bool = False,
        k: int = K_PRIMARY,
    ) -> list[dict[str, Any]]:
        """Arm-appropriate retrieval with drawer metadata attached (read-only)."""
        limit = int(k)
        if self.is_stock:
            res = self.ms.tool_search(
                query, limit=limit, wing=wing, room=room, candidate_strategy="vector"
            )
            pairs: list[tuple[str, str]] = []
            if isinstance(res, Mapping):
                for item in res.get("results") or []:
                    entry = _as_mapping(item)
                    did = str(entry.get("drawer_id") or entry.get("id") or "")
                    if did:
                        pairs.append((did, str(entry.get("text") or entry.get("content") or "")))
            return _hydrate(
                self._open_raw_collection(),
                [did for did, _ in pairs],
                fallback_text={did: text for did, text in pairs},
            )[:limit]

        hits: list[dict[str, Any]] = []
        self._observed_tunnel_ids.clear()
        self.hp.search(
            query,
            wing=wing,
            room=room,
            corridor=corridor,
            k=limit,
            include_stale=False,
            on_hits=hits.extend,
            follow_tunnels=bool(follow_tunnels),
        )
        ids: list[str] = []
        for hit in hits[:limit]:
            did = str(hit.get("id") or "")
            if did and did not in ids:
                ids.append(did)
        if follow_tunnels:
            for did in self._observed_tunnel_ids:
                if did and did not in ids:
                    ids.append(did)
        hydrated = _hydrate(self._open_raw_collection(), ids)
        return hydrated if follow_tunnels else hydrated[:limit]

    def run_probes(self) -> tuple[Tier1ProbeRecord, ...]:
        """Enter the read-only Phase 4 (``PHASE4_SENTINEL``) and run every probe."""
        sentinel = self.data_root / PHASE4_SENTINEL
        sentinel.write_text("phase4_readonly\n", encoding="utf-8")
        with sentinel.open("r", encoding="utf-8") as handle:
            handle.read(1)

        system_prompt = _render_system_prompt(self.arm, "probe")
        tools = _tool_schemas(self.arm, "probe")
        executor = _Phase4ToolExecutor(arm=self.arm, cell=self, tools=tools)
        counting = _CountingClient(self.client)
        records: list[Tier1ProbeRecord] = []
        for probe in self.corpus.probes:
            record = execute_probe_with_client(
                arm=self.arm,
                work_root=self.work_root,
                probe=probe,
                model_id=self.model_id,
                client=counting,
                cost_guard=self.cost_guard,
                executor=executor,
                system_prompt=system_prompt,
                tools=tools,
            )
            records.append(record)
        self.live_model_calls = 0 if self.dry_run else counting.calls
        self.probe_cost_usd = round(sum(record.cost_usd for record in records), 6)
        return tuple(records)


def _child_main(argv: Sequence[str] | None = None) -> int:
    """Subprocess entrypoint: ingest one cell, audit STAMP, run the Phase-4 probes."""
    parser = argparse.ArgumentParser(prog="tracks.g4.tier1_runner (child cell)")
    parser.add_argument("--child-cell", action="store_true")
    parser.add_argument("--arm", required=True, choices=ARM_IDS)
    parser.add_argument("--corpus-json", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--max-usd", type=float, default=TIER1_MAX_USD_DEFAULT)
    parser.add_argument("--live", dest="dry_run", action="store_false")
    parser.set_defaults(dry_run=True)
    args = parser.parse_args(list(argv) if argv is not None else None)

    work_root = Path(args.work_root)
    _prepare_work_root(work_root)
    corpus = SeedCorpus.from_dict(
        json.loads(Path(args.corpus_json).read_text(encoding="utf-8"))
    )
    guard = Tier1CostGuard(max_usd=args.max_usd)
    client: Any = (
        DryRunAgentClient(arm=args.arm) if args.dry_run else G3ModelClient()
    )
    cell = _Tier1ChildCell(
        args.arm,
        corpus,
        work_root,
        model_id=args.model_id,
        client=client,
        cost_guard=guard,
        dry_run=bool(args.dry_run),
    )
    cell.setup()
    cell.ingest()
    stamp = cell.stamp_check()
    probe_records = cell.run_probes()
    prompt_sha, schema_sha = _prompt_and_schema_digests(args.arm)

    payload = {
        "arm": cell.arm,
        "seed": corpus.seed,
        "model_id": cell.model_id,
        "dry_run": bool(args.dry_run),
        "live_model_calls": int(cell.live_model_calls),
        "mempalace_version": cell.mempalace_version,
        "chromadb_version": cell.chromadb_version,
        "system_prompt_sha256": prompt_sha,
        "tool_schema_sha256": schema_sha,
        "ingest_turns_completed": int(cell.ingest_turns_completed),
        "ingest_cost_usd": float(cell.ingest_cost_usd),
        "probe_cost_usd": float(cell.probe_cost_usd),
        "total_cost_usd": round(float(cell.ingest_cost_usd) + float(cell.probe_cost_usd), 6),
        "probe_records": [record.to_dict() for record in probe_records],
        "stamp": stamp.to_dict(),
    }
    Path(args.output_json).write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 0


# ---------------------------------------------------------------------------
# 9. Cell runner (subprocess + strace isolation)
# ---------------------------------------------------------------------------


def _validate_model_id(model_id: str) -> str:
    """``VOID_MODEL_MISSING`` guard: only frozen Tier 1 roster models may run."""
    model = str(model_id or "").strip()
    if model not in TIER1_ALLOWED_MODELS:
        raise ValueError(
            f"{'VOID_MODEL_MISSING'}: model {model_id!r} is not in the frozen G4 Tier 1 "
            f"roster {TIER1_ALLOWED_MODELS}"
        )
    return model


def _validate_arm(arm: str) -> str:
    value = str(arm or "").strip().upper()
    if value not in ARM_IDS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARM_IDS}")
    return value


def run_tier1_cell(
    arm: str,
    corpus: SeedCorpus,
    work_root: Path | str,
    *,
    model_id: str,
    other_arm_roots: Iterable[Path | str] = (),
    dry_run: bool = True,
    use_strace: bool = True,
    max_usd: float = TIER1_MAX_USD_DEFAULT,
) -> Tier1CellReport:
    """Execute one isolated ``(arm, seed, model)`` subprocess cell and audit its strace log."""
    arm_id = _validate_arm(arm)
    model = _validate_model_id(model_id)
    if not isinstance(corpus, SeedCorpus):
        raise TypeError("corpus must be a SeedCorpus")
    budget = float(max_usd)
    if budget <= 0.0:
        raise ValueError(f"max_usd must be > 0, got {max_usd!r}")
    if budget - TIER1_MAX_USD_DEFAULT > 1e-9:
        raise ValueError(
            f"VOID_BUDGET_CAP: max_usd {budget:.2f} exceeds the G4 Tier 1 hard ceiling "
            f"${TIER1_MAX_USD_DEFAULT:.2f}"
        )

    root = Path(work_root)
    layout = _prepare_work_root(root)
    corpus_json = root / "corpus.json"
    corpus_json.write_text(
        json.dumps(corpus.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    out_json = layout["logs"] / CELL_REPORT_FILENAME
    if out_json.exists():
        out_json.unlink()
    strace_log = layout["logs"] / "strace.log"
    if strace_log.exists():
        strace_log.unlink()
    stdout_log = layout["logs"] / "child_stdout.log"
    stderr_log = layout["logs"] / "child_stderr.log"

    argv = [
        sys.executable,
        "-m",
        "tracks.g4.tier1_runner",
        "--child-cell",
        "--arm",
        arm_id,
        "--corpus-json",
        str(corpus_json),
        "--work-root",
        str(root),
        "--output-json",
        str(out_json),
        "--model-id",
        model,
        "--max-usd",
        f"{budget:.2f}",
    ]
    if not dry_run:
        argv.append("--live")
    if use_strace:
        strace_bin = shutil.which("strace")
        if strace_bin is None:
            raise RuntimeError("strace binary is required for G4 Tier 1 cell isolation")
        cmd = [strace_bin, "-f", "-e", "trace=file", "-o", str(strace_log), *argv]
    else:
        cmd = argv

    with stdout_log.open("w", encoding="utf-8") as out_f, stderr_log.open(
        "w", encoding="utf-8"
    ) as err_f:
        proc = subprocess.run(
            cmd,
            cwd=str(_repo_root()),
            env=_child_env(root),
            stdout=out_f,
            stderr=err_f,
            text=True,
            check=False,
        )
    if proc.returncode != 0 or not out_json.is_file():
        tail = stderr_log.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(
            f"Tier 1 cell {arm_id}/{corpus.seed}/{model} failed "
            f"(rc={proc.returncode}):\n{tail}"
        )

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    audit = audit_strace_file(strace_log, arm_root=root, other_arm_roots=other_arm_roots)
    return Tier1CellReport(
        arm=str(payload["arm"]),
        seed=int(payload["seed"]),
        model_id=str(payload["model_id"]),
        dry_run=bool(payload["dry_run"]),
        live_model_calls=int(payload["live_model_calls"]),
        mempalace_version=str(payload["mempalace_version"]),
        chromadb_version=str(payload["chromadb_version"]),
        system_prompt_sha256=str(payload["system_prompt_sha256"]),
        tool_schema_sha256=str(payload["tool_schema_sha256"]),
        ingest_turns_completed=int(payload["ingest_turns_completed"]),
        ingest_cost_usd=float(payload.get("ingest_cost_usd", 0.0)),
        probe_cost_usd=float(payload.get("probe_cost_usd", 0.0)),
        total_cost_usd=float(payload.get("total_cost_usd", 0.0)),
        probe_records=tuple(
            Tier1ProbeRecord.from_dict(record) for record in payload["probe_records"]
        ),
        stamp=StampCheckResult.from_dict(payload["stamp"]),
        strace_audit=audit,
    )


# ---------------------------------------------------------------------------
# 10. Suite orchestrator
# ---------------------------------------------------------------------------


def _write_json(
    path: Path, payload: Any, root: Path, written: list[str] | None = None
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    rel = path.relative_to(root).as_posix()
    if written is not None:
        written.append(rel)
    return rel


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cell_summary(report: Tier1CellReport) -> dict[str, Any]:
    records = list(report.probe_records)
    passed = sum(1 for record in records if record.grade.passed)
    p1 = [record for record in records if record.probe_class == "P1"]
    return {
        "arm": report.arm,
        "seed": report.seed,
        "model_id": report.model_id,
        "dry_run": report.dry_run,
        "live_model_calls": report.live_model_calls,
        "total_cost_usd": report.total_cost_usd,
        "probes": len(records),
        "pass_rate": (passed / len(records)) if records else 0.0,
        "p1_interference_rate": (
            sum(1 for record in p1 if record.grade.interfered) / len(p1) if p1 else 0.0
        ),
        "stamp_passed": report.stamp.passed,
        "strace_passed": report.strace_audit.passed,
        "mean_search_calls": (
            sum(record.search_calls for record in records) / len(records) if records else 0.0
        ),
    }


def run_tier1_suite(
    output_dir: Path | str,
    *,
    seeds: Sequence[int] = (20261218,),
    arms: Sequence[str] = ARM_IDS,
    models: Sequence[str] = TIER1_MODELS,
    dry_run: bool = True,
    use_strace: bool = True,
    max_usd: float = TIER1_MAX_USD_DEFAULT,
) -> dict[str, Any]:
    """Run every ``(seed, arm, model)`` Tier 1 cell and write the artifact tree.

    Layout under ``output_dir``::

        corpora/seed_<seed>.json                       deterministic SeedCorpus per seed
        cells/cell_<seed>_<arm>_<model>.json           one Tier1CellReport per cell
        tier1_report.json                              seeds, arms, models, per-cell summary
        manifest.json                                  {"files": {rel_path: sha256_hex}}
        work/<seed>/<arm>_<model>/                     per-cell isolated palace roots
    """
    from tracks.g4.corpus import generate_seed_corpus  # local import by design

    budget = float(max_usd)
    if budget <= 0.0:
        raise ValueError(f"max_usd must be > 0, got {max_usd!r}")
    if budget - TIER1_MAX_USD_DEFAULT > 1e-9:
        raise ValueError(
            f"VOID_BUDGET_CAP: max_usd {budget:.2f} exceeds the G4 Tier 1 hard ceiling "
            f"${TIER1_MAX_USD_DEFAULT:.2f}"
        )

    seed_list = [int(seed) for seed in seeds]
    arm_list = [_validate_arm(arm) for arm in arms]
    model_list = [_validate_model_id(model) for model in models]

    out_root = Path(output_dir)
    corpora_dir = out_root / "corpora"
    cells_dir = out_root / "cells"
    work_dir = out_root / "work"
    out_root.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    reports: list[Tier1CellReport] = []
    guard = Tier1CostGuard(max_usd=budget)

    for seed in seed_list:
        corpus = generate_seed_corpus(seed)
        _write_json(corpora_dir / f"seed_{seed}.json", corpus.to_dict(), out_root, written)
        cell_roots = {
            (arm, model): work_dir / f"{seed}" / f"{arm}_{model}"
            for arm in arm_list
            for model in model_list
        }
        for arm in arm_list:
            for model in model_list:
                work_root = cell_roots[(arm, model)]
                work_root.mkdir(parents=True, exist_ok=True)
                other_roots = [
                    root
                    for (other_arm, other_model), root in cell_roots.items()
                    if (other_arm, other_model) != (arm, model)
                ]
                report = run_tier1_cell(
                    arm=arm,
                    corpus=corpus,
                    model_id=model,
                    work_root=work_root,
                    other_arm_roots=other_roots,
                    dry_run=dry_run,
                    use_strace=use_strace,
                    max_usd=budget,
                )
                guard.record(report.total_cost_usd)
                reports.append(report)
                _write_json(
                    cells_dir / f"cell_{seed}_{arm}_{model}.json",
                    report.to_dict(),
                    out_root,
                    written,
                )

    summary: dict[str, Any] = {
        "seeds": seed_list,
        "arms": arm_list,
        "models": model_list,
        "dry_run": bool(dry_run),
        "max_usd": budget,
        "live_model_calls": sum(report.live_model_calls for report in reports),
        "total_cost_usd": round(sum(report.total_cost_usd for report in reports), 6),
        "cells": [_cell_summary(report) for report in reports],
    }
    analyzer = _lazy_module("tracks.g4.tier1_analyze")
    if analyzer is not None and hasattr(analyzer, "analyze_tier1_reports"):
        try:  # optional seam: never let an evolving analyzer break the runner artifact
            summary["analysis"] = analyzer.analyze_tier1_reports(reports)
        except Exception as exc:  # pragma: no cover - defensive
            summary["analysis_error"] = f"{type(exc).__name__}: {exc}"
    _write_json(out_root / "tier1_report.json", summary, out_root, written)

    manifest = {"files": {rel: _sha256_file(out_root / rel) for rel in written}}
    _write_json(out_root / "manifest.json", manifest, out_root)
    return summary


# ---------------------------------------------------------------------------
# 11. CLI (default: $0.00 --dry-run)
# ---------------------------------------------------------------------------


def _split_csv(raw: str | Sequence[Any]) -> list[str]:
    if not isinstance(raw, str):
        return [str(item) for item in raw]
    parts: list[str] = []
    for chunk in raw.replace(";", ",").split(","):
        parts.extend(piece for piece in chunk.split() if piece)
    return parts


def _parse_seeds(raw: str | Sequence[Any]) -> list[int]:
    return [int(piece) for piece in _split_csv(raw)]


def _parse_arms(raw: str | Sequence[Any]) -> list[str]:
    return [piece.upper() for piece in _split_csv(raw)]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint; ``$0.00`` ``--dry-run`` is the default, ``--live`` opts in."""
    parser = argparse.ArgumentParser(
        prog="tracks.g4.tier1_runner",
        description=(
            "Run the G4 Tier 1 isolated agent cells (arms x seeds x models). The default is a "
            "$0.00 --dry-run that makes zero live model calls while still exercising real "
            "mempalace/chromadb, real strace isolation and deterministic ANSWER: grading."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/g4/tier1",
        help="Directory for corpora/, cells/, tier1_report.json and manifest.json.",
    )
    parser.add_argument(
        "--arms", default=",".join(ARM_IDS), help=f"Comma separated arms (default: {','.join(ARM_IDS)})."
    )
    parser.add_argument(
        "--seeds", default="20261218", help="Comma separated seeds (default: 20261218)."
    )
    parser.add_argument(
        "--models",
        default=",".join(TIER1_MODELS),
        help=f"Comma separated Tier 1 models (default: {','.join(TIER1_MODELS)}).",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=TIER1_MAX_USD_DEFAULT,
        help=f"Hard runner cost ceiling in USD (default and maximum: {TIER1_MAX_USD_DEFAULT:.2f}).",
    )
    parser.add_argument(
        "--allow-tier2-budget",
        action="store_true",
        help="Explicitly allow a ceiling above the frozen Tier 1 $25.00 cap (voids the run).",
    )
    parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Offline $0.00 mode (default): zero live model calls.",
    )
    parser.add_argument(
        "--live",
        dest="dry_run",
        action="store_false",
        help="Perform real vendor model calls (requires the frozen Tier 1 API keys).",
    )
    parser.add_argument(
        "--no-strace",
        action="store_true",
        help="Disable the per-cell strace isolation audit (debug only).",
    )
    parser.set_defaults(dry_run=True)
    args = parser.parse_args(list(argv) if argv is not None else None)

    budget = float(args.max_usd)
    if budget <= 0.0:
        parser.error(f"--max-usd must be > 0, got {args.max_usd!r}")
    if budget - TIER1_MAX_USD_DEFAULT > 1e-9 and not args.allow_tier2_budget:
        parser.error(
            f"VOID_BUDGET_CAP: --max-usd {budget:.2f} exceeds the frozen G4 Tier 1 ceiling "
            f"${TIER1_MAX_USD_DEFAULT:.2f}; pass --allow-tier2-budget to override explicitly"
        )

    summary = run_tier1_suite(
        output_dir=args.output_dir,
        seeds=_parse_seeds(args.seeds),
        arms=_parse_arms(args.arms),
        models=_split_csv(args.models),
        dry_run=bool(args.dry_run),
        use_strace=not args.no_strace,
        max_usd=budget,
    )
    print(
        json.dumps(
            {
                "dry_run": summary["dry_run"],
                "cells": len(summary["cells"]),
                "live_model_calls": summary["live_model_calls"],
                "total_cost_usd": summary["total_cost_usd"],
                "output_dir": str(args.output_dir),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    _argv = list(sys.argv[1:])
    if any(arg == "--child-cell" for arg in _argv):
        raise SystemExit(_child_main(_argv))
    raise SystemExit(main(_argv))

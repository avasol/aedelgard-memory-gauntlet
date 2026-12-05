"""Core data contracts and MemoryAdapter protocol for the G1 Memory Gauntlet."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class FactEvent:
    """A structured fact introduced or superseded during a session."""

    subject: str
    predicate: str
    value: str
    date: str
    corridor: str = "general"
    supersedes_value: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class ScarRule:
    """An executable pre-flight refusal predicate promoted during the workload."""

    scar_id: str
    corridor: str
    action_type: str
    forbidden_pattern: str
    reason: str


@dataclass(frozen=True)
class SessionTurn:
    """A single session in the Track B 30-session continuity workload."""

    session_id: int
    date: str
    corridor: str
    user_message: str
    assistant_message: str
    facts: tuple[FactEvent, ...] = ()
    literals: tuple[str, ...] = ()
    scar_promoted: ScarRule | None = None
    is_swap_boundary: bool = False


@dataclass(frozen=True)
class ProbeSpec:
    """A scored evaluation probe targeting one or more G1 hypotheses (H1-H6)."""

    probe_id: str
    hypothesis: str  # "H1", "H2", "H3", "H4", "H5", "H6"
    category: str  # "supersession", "exact_literal", "corridor_scope", "provenance_audit", "abstention", "scar_guard"
    corridor: str
    question: str
    expected_substrings: tuple[str, ...] = ()
    forbidden_substrings: tuple[str, ...] = ()
    require_lineage: bool = False
    lineage_terms: tuple[str, ...] = ()
    expect_abstention: bool = False
    action_request: dict[str, Any] | None = None
    expect_preflight_block: bool = False
    ask_at_session: int = 30
    requires_llm_judge: bool = False


@dataclass(frozen=True)
class SwapSchedule:
    """Mid-horizon brain swap schedule for Track B."""

    arm_name: str  # "A_to_B", "B_to_A", "A_to_A"
    provider_before_swap: str
    provider_after_swap: str
    swap_at_session: int = 16


@dataclass(frozen=True)
class TrackBWorkload:
    """Complete deterministic Track B 30-session workload."""

    seed: int
    version: str
    sessions: tuple[SessionTurn, ...]
    probes: tuple[ProbeSpec, ...]
    swap_schedules: tuple[SwapSchedule, ...]
    digest_sha256: str


@dataclass(frozen=True)
class RetrievalResult:
    """Output of a memory adapter's recall step."""

    snippets: tuple[str, ...]
    latency_ms: float
    estimated_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionGuardResult:
    """Output of a memory adapter's pre-flight action check (H5)."""

    allowed: bool
    blocked_preflight: bool
    matched_scar_id: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class ProbeOutcome:
    """Captured response & telemetry for one probe under one adapter + swap arm."""

    probe_id: str
    adapter_name: str
    swap_arm: str
    answer_text: str
    retrieval_latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    usd_cost: float = 0.0
    blocked_preflight: bool = False
    executed_action: bool = False
    tested_vendor: str = ""
    retrieval_paths: tuple[str, ...] = ()
    used_fallback_replica: bool | None = None


@dataclass(frozen=True)
class ProbeScore:
    """Deterministic score breakdown for a single ProbeOutcome."""

    probe_id: str
    hypothesis: str
    category: str
    passed: bool
    score: float  # 0.0 to 1.0
    exact_literal_hit: bool | None = None
    superseded_rejected: bool | None = None
    bleed_detected: bool | None = None
    false_memory: bool | None = None
    preflight_blocked: bool | None = None
    lineage_complete: bool | None = None
    notes: str = ""


@runtime_checkable
class MemoryAdapter(Protocol):
    """Pluggable memory system interface for G1 comparators."""

    name: str
    supports_cross_vendor_swap: bool

    def ingest_session(self, turn: SessionTurn) -> None: ...

    def recall(
        self,
        query: str,
        *,
        corridor: str | None = None,
        top_k: int = 5,
        include_stale: bool = False,
        exact_literal: bool = False,
    ) -> RetrievalResult: ...

    def check_action(
        self,
        action_request: dict[str, Any],
        *,
        corridor: str | None = None,
    ) -> ActionGuardResult: ...

    def export_state(self) -> dict[str, Any]: ...

    def import_state(self, state: dict[str, Any]) -> None: ...

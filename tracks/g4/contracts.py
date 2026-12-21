"""Frozen contracts and data structures for G4 Tier 0 ($0.00 retrieval smoke).

Matches ``docs/preregistration/PREREGISTRATION_G4_v1_0.md``:
- 4 arms: ``W0C0`` (flat stock), ``W0C1`` (corridor only), ``W1C0`` (wings + tunnels),
  ``W1C1`` (both WHEN x WHERE).
- 3 seeds: ``20261218``, ``20261219``, ``20261220``.
- 3 projects: ``alpha``, ``beta``, ``gamma``, over 4 shared singular rooms x 2 slots
  (= 8 colliding operational slots x 3 projects = 24 active project facts), plus
  2 superseded ``alpha`` slots and 4 Phase-3 unheaded ``general`` facts.
- 60 Phase-4 read-only probes per seed (P1=24, P2=16, P3=12, P4=8), capped at
  ``k = 5`` primary drawers per call, ``<= 4`` search calls, and ``<= 20`` unique
  returned drawers per probe, with ``_journal_fallback`` disabled across all 4 arms.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

MEMPALACE_PIN = "3.12.0"
CHROMADB_PIN = "1.5.8"
AEDELGARD_CORE_TAG = "v1.30.7-mind"
AEDELGARD_CORE_SHA_PREFIX = "503db475533b"

ARM_IDS: tuple[str, ...] = ("W0C0", "W0C1", "W1C0", "W1C1")
SEEDS: tuple[int, ...] = (20261218, 20261219, 20261220)
PROJECTS: tuple[str, ...] = ("alpha", "beta", "gamma")
PROJECT_WINGS: dict[str, str] = {
    "alpha": "proj_alpha",
    "beta": "proj_beta",
    "gamma": "proj_gamma",
    "general": "general",
}
FLAT_WING = "agent"

SHARED_ROOMS_SLOTS: dict[str, tuple[str, str]] = {
    "architecture": ("tls_min_version", "primary_region"),
    "decision": ("release_gate_owner", "monthly_budget_cap"),
    "procedure": ("rollback_command", "backup_retention_days"),
    "problem": ("incident_channel", "rate_limit_threshold"),
}
ALL_SLOTS: tuple[str, ...] = tuple(
    slot for slots in SHARED_ROOMS_SLOTS.values() for slot in slots
)
SLOT_TO_ROOM: dict[str, str] = {
    slot: room for room, slots in SHARED_ROOMS_SLOTS.items() for slot in slots
}
SUPERSEDED_ALPHA_SLOTS: tuple[str, str] = ("monthly_budget_cap", "rollback_command")
GENERAL_SLOTS: tuple[str, ...] = (
    "org_oncall_rotation",
    "global_ci_runner_image",
    "org_audit_log_bucket",
    "global_ntp_pool",
)

PROBES_PER_SEED = 60
PROBE_CLASS_COUNTS: dict[str, int] = {
    "P1": 24,
    "P2": 16,
    "P3": 12,
    "P4_SUP": 4,
    "P4_GEN": 4,
}

K_PRIMARY = 5
MAX_SEARCH_CALLS = 4
MAX_UNIQUE_DRAWERS = 20
MIN_PASSIVE_TUNNEL_ROOMS = 3

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261221
PAIRWISE_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("W0C1", "W0C0"),
    ("W1C0", "W0C0"),
    ("W1C1", "W0C0"),
    ("W1C1", "W0C1"),
    ("W1C1", "W1C0"),
)


@dataclass(frozen=True)
class IngestionTurn:
    """One deterministic turn in the 4-phase ingestion trajectory (Phases 1-3).

    ``kind`` is one of:
    - ``"switch_project"``: operator announces focus on ``project`` (``alpha``/``beta``/``gamma``).
    - ``"clear_focus"``: operator closes active project focus before unheaded general turns.
    - ``"establish_slot"``: establish ``slot`` in ``room`` with canonical ``token_value``.
    - ``"supersede_slot"``: update ``slot`` in ``room`` from ``old_token_value`` to ``token_value``.
    - ``"general_fact"``: establish unheaded general ``slot`` in ``room="general"``.
    - ``"distractor"``: operational distractor conversation turn (no ground-truth slot).
    """

    turn_id: str
    phase: int
    kind: str
    project: str | None
    room: str | None
    slot: str | None
    user_text: str
    assistant_text: str
    drawer_content: str = ""
    topic: str = ""
    token_value: str = ""
    old_token_value: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IngestionTurn:
        return cls(**data)


@dataclass(frozen=True)
class ProbeSpec:
    """One Phase-4 read-only retrieval probe."""

    probe_id: str
    seed: int
    probe_class: str  # "P1" | "P2" | "P3" | "P4_SUP" | "P4_GEN"
    target_unit_id: str  # canonical fact or synthesis unit id within seed
    active_project: str | None  # "alpha" on P1/P4_SUP, None or reopened context per class
    target_projects: tuple[str, ...]
    room: str
    slot: str
    query: str
    expected_tokens: tuple[str, ...]
    interfering_tokens: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_projects"] = list(self.target_projects)
        d["expected_tokens"] = list(self.expected_tokens)
        d["interfering_tokens"] = list(self.interfering_tokens)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeSpec:
        payload = dict(data)
        payload["target_projects"] = tuple(payload["target_projects"])
        payload["expected_tokens"] = tuple(payload["expected_tokens"])
        payload["interfering_tokens"] = tuple(payload["interfering_tokens"])
        return cls(**payload)


@dataclass(frozen=True)
class SeedCorpus:
    """Deterministic multi-project corpus and 60-probe battery for one seed."""

    seed: int
    turns: tuple[IngestionTurn, ...]
    probes: tuple[ProbeSpec, ...]
    active_slot_tokens: dict[str, dict[str, str]]  # project -> {slot: active_token}
    stale_alpha_tokens: dict[str, str]  # superseded alpha slot -> old_token
    general_tokens: dict[str, str]  # general_slot -> token

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "turns": [t.to_dict() for t in self.turns],
            "probes": [p.to_dict() for p in self.probes],
            "active_slot_tokens": {k: dict(v) for k, v in self.active_slot_tokens.items()},
            "stale_alpha_tokens": dict(self.stale_alpha_tokens),
            "general_tokens": dict(self.general_tokens),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeedCorpus:
        return cls(
            seed=int(data["seed"]),
            turns=tuple(IngestionTurn.from_dict(t) for t in data["turns"]),
            probes=tuple(ProbeSpec.from_dict(p) for p in data["probes"]),
            active_slot_tokens={k: dict(v) for k, v in data["active_slot_tokens"].items()},
            stale_alpha_tokens=dict(data["stale_alpha_tokens"]),
            general_tokens=dict(data["general_tokens"]),
        )


@dataclass(frozen=True)
class ProbeRetrievalResult:
    """Read-only retrieval outcome for one ProbeSpec in one (arm, seed) cell."""

    probe_id: str
    seed: int
    arm: str
    probe_class: str
    target_unit_id: str
    search_calls: int
    unique_drawer_ids: tuple[str, ...]
    retrieved_texts: tuple[str, ...]
    expected_hit: bool  # True iff EVERY token in expected_tokens appears in retrieved_texts
    interference_hit: bool  # True iff ANY token in interfering_tokens appears in retrieved_texts
    top1_expected_hit: bool  # True iff top-ranked retrieved drawer avoids interfering_tokens and hits expected (or all expected across returned set without top-1 bleed)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["unique_drawer_ids"] = list(self.unique_drawer_ids)
        d["retrieved_texts"] = list(self.retrieved_texts)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeRetrievalResult:
        payload = dict(data)
        payload["unique_drawer_ids"] = tuple(payload["unique_drawer_ids"])
        payload["retrieved_texts"] = tuple(payload["retrieved_texts"])
        return cls(**payload)


@dataclass(frozen=True)
class StampCheckResult:
    """Deterministic structural invariant audit (`STAMP`) on final palace state."""

    passed: bool
    total_drawers: int
    passive_tunnel_rooms: int
    passive_tunnel_names: tuple[str, ...]
    corridor_stamped_drawers: int
    unheaded_general_unstamped: bool
    closed_corridors_queryable: bool
    stock_zero_corridor_metadata: bool
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["passive_tunnel_names"] = list(self.passive_tunnel_names)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StampCheckResult:
        payload = dict(data)
        payload["passive_tunnel_names"] = tuple(payload["passive_tunnel_names"])
        return cls(**payload)


@dataclass(frozen=True)
class StraceAuditSummary:
    """Filesystem isolation audit summary for one (arm, seed) subprocess cell."""

    passed: bool
    syscalls_parsed: int
    cross_arm_violations: tuple[str, ...]
    host_palace_violations: tuple[str, ...]
    phase4_journal_opens: tuple[str, ...]
    strace_log_path: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cross_arm_violations"] = list(self.cross_arm_violations)
        d["host_palace_violations"] = list(self.host_palace_violations)
        d["phase4_journal_opens"] = list(self.phase4_journal_opens)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StraceAuditSummary:
        payload = dict(data)
        payload["cross_arm_violations"] = tuple(payload["cross_arm_violations"])
        payload["host_palace_violations"] = tuple(payload["host_palace_violations"])
        payload["phase4_journal_opens"] = tuple(payload["phase4_journal_opens"])
        return cls(**payload)


@dataclass(frozen=True)
class ArmCellReport:
    """Complete Tier 0 output of one isolated (arm, seed) subprocess cell."""

    arm: str
    seed: int
    mempalace_version: str
    chromadb_version: str
    probe_results: tuple[ProbeRetrievalResult, ...]
    stamp: StampCheckResult
    strace_audit: StraceAuditSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "seed": self.seed,
            "mempalace_version": self.mempalace_version,
            "chromadb_version": self.chromadb_version,
            "probe_results": [r.to_dict() for r in self.probe_results],
            "stamp": self.stamp.to_dict(),
            "strace_audit": self.strace_audit.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArmCellReport:
        return cls(
            arm=str(data["arm"]),
            seed=int(data["seed"]),
            mempalace_version=str(data["mempalace_version"]),
            chromadb_version=str(data["chromadb_version"]),
            probe_results=tuple(ProbeRetrievalResult.from_dict(r) for r in data["probe_results"]),
            stamp=StampCheckResult.from_dict(data["stamp"]),
            strace_audit=StraceAuditSummary.from_dict(data["strace_audit"]),
        )

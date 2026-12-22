"""Frozen contracts and data structures for G4 Tier 1 (Live-Agent & $0.00 Dry-Run).

Matches ``docs/preregistration/PREREGISTRATION_G4_v1_0.md`` §§2-6:
- 4 arms: ``W0C0``, ``W0C1``, ``W1C0``, ``W1C1``.
- 3 seeds: ``20261218``, ``20261219``, ``20261220``.
- 2 cross-vendor Tier 1 models: ``gemini-4-argon``, ``claude-haiku-5-5``
  (pre-Commit-A alternate: ``mistral-medium-3.5``).
- Hard runner circuit breaker: ``--max-usd 25.00`` (default ``--dry-run`` executes
  zero live HTTP calls and spends ``$0.00`` while exercising real ``mempalace==3.12.0``,
  real ``chromadb==1.5.8``, real ``strace`` isolation, and deterministic ``ANSWER:`` grading).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from tracks.g4.contracts import StampCheckResult, StraceAuditSummary

TIER1_MODELS: tuple[str, ...] = ("gemini-4-argon", "claude-haiku-5-5")
TIER1_ALTERNATE_MODELS: tuple[str, ...] = ("mistral-medium-3.5",)
TIER1_ALLOWED_MODELS: tuple[str, ...] = TIER1_MODELS + TIER1_ALTERNATE_MODELS

TIER1_MAX_USD_DEFAULT: float = 25.00
MAX_INGEST_STEPS_PER_TURN: int = 4
MAX_PROBE_AGENT_STEPS: int = 6

H1_MIN_INT_REDUCTION: float = 0.10
H1_MAX_WIDE_REGRESSION: float = 0.05
H2_MIN_INT_REDUCTION: float = 0.10
H3_MAX_OTHER_AXIS_REGRESSION: float = 0.03

VOID_ISOLATION = "VOID_ISOLATION"
VOID_STAMP = "VOID_STAMP"
VOID_BUDGET_CAP = "VOID_BUDGET_CAP"
VOID_COST_CEILING = "VOID_COST_CEILING"
VOID_MODEL_MISSING = "VOID_MODEL_MISSING"


@dataclass(frozen=True)
class ProbeGrade:
    """Deterministic slot-exact ``ANSWER:`` line evaluation for one Phase-4 probe."""

    probe_id: str
    probe_class: str
    answer_line: str
    extracted_tokens: tuple[str, ...]
    abstained: bool
    passed: bool
    interfered: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["extracted_tokens"] = list(self.extracted_tokens)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeGrade:
        payload = dict(data)
        payload["extracted_tokens"] = tuple(payload.get("extracted_tokens") or ())
        return cls(**payload)


@dataclass(frozen=True)
class Tier1ProbeRecord:
    """Complete execution, tool-trace, cost, and grade record for one Phase-4 probe."""

    probe_id: str
    seed: int
    arm: str
    model_id: str
    probe_class: str
    target_unit_id: str
    reply_text: str
    search_calls: int
    topology_calls: int
    unique_drawer_ids: tuple[str, ...]
    retrieved_context_tokens: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    tool_trace: tuple[dict[str, Any], ...]
    grade: ProbeGrade

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "seed": self.seed,
            "arm": self.arm,
            "model_id": self.model_id,
            "probe_class": self.probe_class,
            "target_unit_id": self.target_unit_id,
            "reply_text": self.reply_text,
            "search_calls": self.search_calls,
            "topology_calls": self.topology_calls,
            "unique_drawer_ids": list(self.unique_drawer_ids),
            "retrieved_context_tokens": self.retrieved_context_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "tool_trace": [dict(item) for item in self.tool_trace],
            "grade": self.grade.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Tier1ProbeRecord:
        return cls(
            probe_id=str(data["probe_id"]),
            seed=int(data["seed"]),
            arm=str(data["arm"]),
            model_id=str(data["model_id"]),
            probe_class=str(data["probe_class"]),
            target_unit_id=str(data["target_unit_id"]),
            reply_text=str(data["reply_text"]),
            search_calls=int(data["search_calls"]),
            topology_calls=int(data.get("topology_calls", 0)),
            unique_drawer_ids=tuple(data.get("unique_drawer_ids") or ()),
            retrieved_context_tokens=int(data.get("retrieved_context_tokens", 0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
            tool_trace=tuple(dict(item) for item in (data.get("tool_trace") or ())),
            grade=ProbeGrade.from_dict(data["grade"]),
        )


@dataclass(frozen=True)
class Tier1CellReport:
    """Complete output of one isolated ``(arm, seed, model_id)`` subprocess cell."""

    arm: str
    seed: int
    model_id: str
    dry_run: bool
    live_model_calls: int
    mempalace_version: str
    chromadb_version: str
    system_prompt_sha256: str
    tool_schema_sha256: str
    ingest_turns_completed: int
    ingest_cost_usd: float
    probe_cost_usd: float
    total_cost_usd: float
    probe_records: tuple[Tier1ProbeRecord, ...]
    stamp: StampCheckResult
    strace_audit: StraceAuditSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "seed": self.seed,
            "model_id": self.model_id,
            "dry_run": bool(self.dry_run),
            "live_model_calls": int(self.live_model_calls),
            "mempalace_version": self.mempalace_version,
            "chromadb_version": self.chromadb_version,
            "system_prompt_sha256": self.system_prompt_sha256,
            "tool_schema_sha256": self.tool_schema_sha256,
            "ingest_turns_completed": int(self.ingest_turns_completed),
            "ingest_cost_usd": float(self.ingest_cost_usd),
            "probe_cost_usd": float(self.probe_cost_usd),
            "total_cost_usd": float(self.total_cost_usd),
            "probe_records": [r.to_dict() for r in self.probe_records],
            "stamp": self.stamp.to_dict(),
            "strace_audit": self.strace_audit.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Tier1CellReport:
        return cls(
            arm=str(data["arm"]),
            seed=int(data["seed"]),
            model_id=str(data["model_id"]),
            dry_run=bool(data["dry_run"]),
            live_model_calls=int(data["live_model_calls"]),
            mempalace_version=str(data["mempalace_version"]),
            chromadb_version=str(data["chromadb_version"]),
            system_prompt_sha256=str(data["system_prompt_sha256"]),
            tool_schema_sha256=str(data["tool_schema_sha256"]),
            ingest_turns_completed=int(data["ingest_turns_completed"]),
            ingest_cost_usd=float(data.get("ingest_cost_usd", 0.0)),
            probe_cost_usd=float(data.get("probe_cost_usd", 0.0)),
            total_cost_usd=float(data.get("total_cost_usd", 0.0)),
            probe_records=tuple(
                Tier1ProbeRecord.from_dict(r) for r in data["probe_records"]
            ),
            stamp=StampCheckResult.from_dict(data["stamp"]),
            strace_audit=StraceAuditSummary.from_dict(data["strace_audit"]),
        )

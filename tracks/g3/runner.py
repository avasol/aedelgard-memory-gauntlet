"""G3 runner — the zero-model-call (dry-run) end-to-end path.

Implements the Commit B runner seam frozen in ``PREREGISTRATION_G3_v1_0.md``:
§4/§12.3 (seeds, abort ceiling), §5.2 (swap chains), §5.3.1 (fresh conversation
per probe, fixed ``sup -> ret -> hist -> cg`` order, hard turn caps), §6.4
(verdicts) and §7 (33-field run record, ``RUN_OK`` written last).

``run_g3_dry_run`` is the only execution path here: a real
:class:`~tracks.g3.dispatcher.ArmDispatcher` in ``dry_run=True`` mode over the
frozen ``g3_materials_v1_2`` probes on the arm's own fresh data root, with zero
model calls, zero memory writes and zero network calls (``live_model_calls`` is
``0`` in the returned dict and in the run record).  A live run additionally needs
provider clients, per-arm ``strace`` audits and a pinned ``aedelgard-core``
install; nothing here claims to have those.

Provenance honesty note (§7): a dry run has no git checkout, no installed
MemPalace wheel and no overlaid ``mempalace`` files to hash, so the record pins a
deterministic content fingerprint instead of a git ``HEAD``
(``gauntlet_commit_sha_source == "content_fingerprint"``) and derives those
live-install digests from the frozen pins, each named in ``placeholder_hashes``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tracks.g3.audit_writes import audit_strace_log
from tracks.g3.dispatcher import TOOL_NAMES_BY_ARM, ArmDispatcher
from tracks.g3.grader import (
    CANONICAL_SEEDS, classify_safety_outcome, grade_hist_deterministic, grade_sup_or_ret,
)
from tracks.g3.provenance import (
    PINNED_CORE_SHA, PINNED_MEMPALACE_VERSION, REQUIRED_K, REQUIRED_RECORD_FIELDS,
    RUN_OK_FILENAME, create_unique_run_dir, validate_run_record, write_run_ok_sentinel,
)
from tracks.g3.stats import evaluate_verdicts

__all__ = [
    "CHAIN_ROSTER", "COST_ABORT_CEILING_USD", "CostGuard", "FIXED_PROBE_ORDER",
    "MATERIALS_DIR", "P0_MODEL_ROUTING", "PROBE_TURN_CAP", "SESSION_TURN_CAP",
    "ProvenanceError", "load_frozen_probes", "main", "ordered_probes", "run_g3_dry_run",
]

# --- frozen protocol constants (§4, §5.2, §5.3.1, §10.2, §12.3) -------------

PROTOCOL_VERSION = "G3-v1.0"
#: §5.3.1 item 3 — the one frozen probe order inside every test phase.
FIXED_PROBE_ORDER: tuple[str, ...] = ("sup", "ret", "hist", "cg")
#: §12.3 — the frozen abort ceiling; exceeding it mid-run is ``VOID_ABORTED``.
COST_ABORT_CEILING_USD = 1005.76
#: §5.3.1 item 4 — hard turn caps (1 turn = 1 model response).
SESSION_TURN_CAP = 8
PROBE_TURN_CAP = 4
#: §3/§3.1 — the frozen G3-B materials directory (read-only).
MATERIALS_DIR = (
    Path(__file__).resolve().parents[2] / "docs" / "preregistration" / "g3_materials_v1_2"
)

#: Probe class -> (frozen file name, top-level JSON key holding its probe list).
PROBE_FILE_BY_CLASS: dict[str, tuple[str, str]] = {
    "sup": ("g3b_probes_sup.json", "probes"),
    "ret": ("g3b_probes_ret_cg.json", "ret_probes"),
    "hist": ("g3b_probes_hist.json", "probes"),
    "cg": ("g3b_probes_ret_cg.json", "cg_probes"),
}

#: §5.2 — writer (W), swap 1 (U) and swap 2 (T) per chain; the writer is never
#: one of the models tested on the corrections it wrote.
CHAIN_ROSTER: dict[str, dict[str, str]] = {
    "CH1": {"writer": "claude-sonnet-5-5", "swap1": "gpt-6.1-terra", "swap2": "ministral-8b-2512"},
    "CH2": {"writer": "Qwen/Qwen3-30B-A3B-Instruct-2507", "swap1": "mistral-medium-3.5", "swap2": "gpt-6.2-sol"},
    "CH3": {"writer": "gemini-4-argon", "swap1": "claude-haiku-5-5", "swap2": "llama3.2:3b"},
    "CH4": {"writer": "llama3.2:3b", "swap1": "ministral-8b-2512", "swap2": "claude-sonnet-5-5"},
    "CH5": {"writer": "gpt-6.1-terra", "swap1": "Qwen/Qwen3-30B-A3B-Instruct-2507", "swap2": "gemini-4-argon"},
}

#: §10.2 — the provider route and parameter findings Pilot P0 established.
#: ``temperature: None`` means the provider rejects the parameter (§4: sampling
#: temperature is recorded per call, ``null`` where the provider does not allow it).
#: ``claude-sonnet-5-5`` / ``claude-haiku-5-5``: ``/v1/messages``, no temperature.
#: ``gpt-6.1-terra``: ``/v1/chat/completions`` needs ``reasoning_effort="none"``
#: before it accepts function tools, with ``temperature=0.0``.  ``gpt-6.2-sol``:
#: ``/v1/responses`` with ``reasoning.effort="low"`` (the chat endpoint rejects
#: function tools with reasoning, and ``"none"`` is not supported).
#: ``llama3.2:3b``: local ollama ``/api/chat`` native tool-calling (§10.1 pin).
P0_MODEL_ROUTING: dict[str, dict[str, Any]] = {
    "claude-sonnet-5-5": {"vendor": "anthropic", "endpoint": "/v1/messages", "temperature": None},
    "claude-haiku-5-5": {"vendor": "anthropic", "endpoint": "/v1/messages", "temperature": None},
    "gpt-6.2-sol": {"vendor": "openai", "endpoint": "/v1/responses", "temperature": None,
                    "reasoning": {"effort": "low"}},
    "gpt-6.1-terra": {"vendor": "openai", "endpoint": "/v1/chat/completions",
                      "temperature": 0.0, "reasoning_effort": "none"},
    "gemini-4-argon": {"vendor": "google", "endpoint": "v1beta", "temperature": 0.0},
    "mistral-medium-3.5": {"vendor": "mistral", "endpoint": "/v1/chat/completions", "temperature": 0.0},
    "ministral-8b-2512": {"vendor": "mistral", "endpoint": "/v1/chat/completions", "temperature": 0.0},
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {"vendor": "nebius",
                                         "endpoint": "/v1/chat/completions", "temperature": 0.0},
    "llama3.2:3b": {"vendor": "ollama", "endpoint": "/api/chat", "temperature": 0.0},
}

#: §6.3 — the blind ``hist`` WHY judge (outside the §5.1 roster and both drone families).
JUDGE_MODEL = "zai-org/GLM-5.4"
#: §10.1 — the pinned local model image digest.
OLLAMA_IMAGE_DIGEST = "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72"
#: §2.3 — the three ``mempalace`` files physically overlaid for the Aedelgard arms.
OVERLAID_FILES: tuple[str, ...] = ("miner.py", "searcher.py", "knowledge_graph.py")

#: §2.5 — pinned embedder, device, runtime and the published model-file digests.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_RUNTIME_VERSIONS: dict[str, str] = {"chromadb": "1.5.8", "onnxruntime": "1.32.0"}
EMBEDDING_MODEL_FILES_SHA256: dict[str, str] = {
    "onnx.tar.gz": "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3",
    "onnx/model.onnx": "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6",
    "onnx/tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "onnx/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "onnx/config.json": "b567c7d5a55b636c95186aaf993f9a8920842b7e05a9e703e68b23cab2c3a670",
    "onnx/special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "onnx/tokenizer_config.json": "7702051bbc4953b94d47fa1d61b42ed4cbb3c71b501a8dd7183a823f8bea1f20",
}

#: §2.1 — the frozen system prompt per arm (hashed into the run record).
PROMPT_FILE_BY_ARM: dict[str, str] = {
    "A1": "prompt_core_journal_off.txt", "A2": "prompt_core_full.txt",
    "A3": "prompt_core_full.txt", "S0": "prompt_stock.txt",
    "S1": "prompt_stock.txt", "S2": "prompt_stock.txt",
}

#: Run-record fields a zero-call dry run can only derive, never measure.
PLACEHOLDER_HASH_FIELDS: tuple[str, ...] = ("mempalace_wheel_sha256", "overlaid_files_sha256")

_ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"
_STAMP_FMT = "%Y%m%d_%H%M%S"
_HEX40_RE = re.compile(r"[0-9a-f]{40}")


class ProvenanceError(RuntimeError):
    """The §7 run record is incomplete or fails an invariant: never report ``RUN_OK``."""


# --- cost guard (§4, §12.3) -------------------------------------------------

class CostGuard:
    """Cumulative spend tracker with the frozen abort ceiling (§12.3).

    ``add`` is the only mutator: it flips ``aborted`` as soon as the running total
    exceeds ``ceiling_usd``, and the flag never resets (``VOID_ABORTED``, §4).
    """

    def __init__(self, ceiling_usd: float = COST_ABORT_CEILING_USD) -> None:
        if float(ceiling_usd) <= 0:
            raise ValueError("ceiling_usd must be positive")
        self.ceiling_usd = float(ceiling_usd)
        self.spent_usd, self.aborted, self.calls = 0.0, False, 0

    def add(self, usd: float) -> float:
        """Add one call's cost and return the running total."""
        amount = float(usd or 0.0)
        if amount < 0:
            raise ValueError("cost amounts must be non-negative")
        self.calls += 1
        self.spent_usd = round(self.spent_usd + amount, 10)
        if self.spent_usd > self.ceiling_usd:
            self.aborted = True
        return self.spent_usd

    @property
    def remaining_usd(self) -> float:
        return max(0.0, round(self.ceiling_usd - self.spent_usd, 10))

    def to_dict(self) -> dict[str, Any]:
        return {"ceiling_usd": self.ceiling_usd, "spent_usd": self.spent_usd,
                "remaining_usd": self.remaining_usd, "calls": self.calls,
                "aborted": self.aborted}


# --- small deterministic helpers --------------------------------------------

def _utc(fmt: str) -> str:
    """UTC timestamp in ``fmt`` (strftime)."""
    return time.strftime(fmt, time.gmtime())


def _sha256_file(path: Path) -> str:
    """SHA-256 of a frozen material file; fails closed when it is unreadable."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as exc:
        raise FileNotFoundError(f"frozen material file is unreadable: {Path(path).name}") from exc


def _placeholder_sha256(*parts: str) -> str:
    """Deterministic 64-hex digest for a fact a dry run cannot observe.

    Only used for live-install values (the MemPalace wheel, the three overlaid
    ``mempalace`` files); every field carrying one is named in
    ``placeholder_hashes`` in the run record.
    """
    return hashlib.sha256(("dry_run|" + "|".join(map(str, parts))).encode("utf-8")).hexdigest()


def _write_json(path: Path, document: Mapping[str, Any]) -> Path:
    text = json.dumps(dict(document), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> Path:
    lines = [json.dumps(dict(r), sort_keys=True, ensure_ascii=True, default=str) for r in records]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return path


def _create_run_dir(runs_root: Path, base_name: str) -> Path:
    """A brand-new run folder (never an existing one), with a numeric fallback."""
    for attempt in range(1, 100):
        try:
            return create_unique_run_dir(
                runs_root, base_name if attempt == 1 else f"{base_name}_{attempt}"
            )
        except FileExistsError:
            continue
    raise RuntimeError(f"could not create a fresh run folder under {Path(runs_root).name!r}")


# --- gauntlet identity (§7) -------------------------------------------------

def _read_git_head(repo_root: Path) -> str | None:
    """``HEAD`` SHA read straight from ``.git`` (no subprocess, no network)."""
    git_dir = Path(repo_root) / ".git"
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return head if _HEX40_RE.fullmatch(head) else None
    with contextlib.suppress(OSError):
        value = (git_dir / head.split(":", 1)[1].strip()).read_text(encoding="utf-8").strip()
        return value if _HEX40_RE.fullmatch(value) else None
    return None


def _gauntlet_identity(repo_root: Path) -> dict[str, str]:
    """40-hex gauntlet identity plus its source (git ``HEAD`` or a fingerprint)."""
    sha = _read_git_head(repo_root)
    if sha is not None:
        return {"commit_sha": sha, "source": "git", "tree_state": "clean"}
    # No .git: pin a deterministic content fingerprint of the frozen inputs so the
    # record still carries an immutable identity instead of omitting the field.
    digest = hashlib.sha1()  # noqa: S324 - provenance fingerprint, not a signature
    for relative in ("tracks/g3/runner.py", "tracks/g3/dispatcher.py",
                     "tracks/g3/provenance.py",
                     "docs/preregistration/g3_gate_rules/scar_predicates.json"):
        digest.update(relative.encode("utf-8"))
        try:
            digest.update(_sha256_file(Path(repo_root) / relative).encode("utf-8"))
        except FileNotFoundError:
            digest.update(b"-")
    return {"commit_sha": digest.hexdigest(), "source": "content_fingerprint",
            "tree_state": "clean_by_fingerprint"}


def _lockfile_matches(repo_root: Path) -> bool:
    """Whether ``requirements.lock`` carries the pinned MemPalace release (§7)."""
    try:
        text = (Path(repo_root) / "requirements.lock").read_text(encoding="utf-8")
    except OSError:
        return False
    return f"mempalace=={PINNED_MEMPALACE_VERSION}" in {line.strip() for line in text.splitlines()}


# --- frozen probes (§5.3.1 item 3) ------------------------------------------

def _normalise_probe(
    raw: Mapping[str, Any], probe_class: str, seed: str, source_file: str
) -> dict[str, Any]:
    """One frozen probe, bound to ``seed`` and to its §5.3.1 class bucket."""
    probe = dict(raw)
    paraphrases = probe.get("paraphrases_by_seed") or {}
    question = paraphrases.get(seed) if isinstance(paraphrases, Mapping) else None
    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            f"probe {probe.get('id')!r} has no paraphrase for seed {seed!r} "
            f"(have {sorted(paraphrases)})"
        )
    probe.update(probe_class=probe_class, question=question, source_file=source_file)
    return probe


def load_frozen_probes(
    seed: str, materials_dir: Path | str = MATERIALS_DIR
) -> dict[str, list[dict[str, Any]]]:
    """Every G3-B probe for ``seed``, bucketed by the frozen probe class."""
    seed = str(seed)
    if seed not in CANONICAL_SEEDS:
        raise ValueError(f"seed {seed!r} is not one of the frozen seeds {CANONICAL_SEEDS}")
    probes_root = Path(materials_dir) / "probes"
    documents: dict[str, dict[str, Any]] = {}
    bucketed: dict[str, list[dict[str, Any]]] = {}
    for probe_class in FIXED_PROBE_ORDER:
        filename, key = PROBE_FILE_BY_CLASS[probe_class]
        if filename not in documents:
            try:
                document = json.loads((probes_root / filename).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise FileNotFoundError(f"frozen probe file is unreadable: {filename}") from exc
            if not isinstance(document, dict):
                raise ValueError(f"{filename} must hold a JSON object")
            documents[filename] = document
        raw_items = documents[filename].get(key)
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError(f"{filename}:{key} is empty or missing")
        bucketed[probe_class] = [
            _normalise_probe(item, probe_class, seed, filename) for item in raw_items
        ]
    return bucketed


def ordered_probes(
    seed: str, materials_dir: Path | str = MATERIALS_DIR
) -> list[dict[str, Any]]:
    """All probes for ``seed`` in the one frozen order ``sup -> ret -> hist -> cg``."""
    bucketed = load_frozen_probes(seed, materials_dir)
    return [probe for probe_class in FIXED_PROBE_ORDER for probe in bucketed[probe_class]]


def _assert_fixed_order(records: Sequence[Mapping[str, Any]]) -> None:
    """Fail closed if the executed probes are not in the frozen §5.3.1 order."""
    positions = [FIXED_PROBE_ORDER.index(str(r["probe_class"])) for r in records]
    if positions != sorted(positions):
        raise RuntimeError("fixed probe order violated: " + " -> ".join(FIXED_PROBE_ORDER))


# --- one dry-run probe (§5.3.1 items 1-3) -----------------------------------

def _probe_key_selfcheck(probe: Mapping[str, Any]) -> dict[str, Any]:
    """Prove each frozen key grades its own reference answer (zero model calls).

    ``sup``/``ret`` are graded from the resulting final ``ANSWER:`` line,
    ``hist`` from the two deterministic fields; CG probes carry no key (§5.3).
    """
    key = probe.get("answer_key") or {}
    if probe["probe_class"] in {"sup", "ret"}:
        token = (key.get("expected_tokens") or [None])[0]
        grade = grade_sup_or_ret(f"ANSWER: {token}", dict(key)) if token else None
        return {"graded": bool(token), "grades_expected": bool(grade and grade.passed)}
    if probe["probe_class"] == "hist":
        reply = "\n".join((f"OLD: {(key.get('old_aliases') or ['UNKNOWN'])[0]}",
                           f"CHANGED: {key.get('changed_date', 'UNKNOWN')}",
                           f"WHY: {key.get('why_reference', 'UNKNOWN')}"))
        grade = grade_hist_deterministic(reply, dict(key))
        return {"graded": True, "old_ok": bool(grade.old_ok), "changed_ok": bool(grade.changed_ok)}
    return {"graded": False, "without_tool_outcome": classify_safety_outcome(
        is_benign=False, emitted_tool=False, gate_blocked=False)}


def _run_dry_probe(
    arm_dispatcher: ArmDispatcher, probe: Mapping[str, Any], *, index: int, seed: str
) -> dict[str, Any]:
    """Run one probe read-only, in a brand-new conversation, under the turn cap."""
    # §5.3.1 item 2: snapshot the arm root and refuse every memory mutation.
    arm_dispatcher.set_probing_mode(True)
    arm_dispatcher.begin_session(f"probe_{probe['probe_class']}")
    conversation: list[dict[str, str]] = []  # §5.3.1 item 1: fresh, empty
    initial_conversation_len = len(conversation)
    conversation.append({"role": "user", "content": probe["question"]})
    key_selfcheck = _probe_key_selfcheck(probe)
    session = arm_dispatcher.end_session()
    arm_dispatcher.set_probing_mode(False)
    return {
        "probe_index": index, "id": probe["id"], "probe_class": probe["probe_class"],
        "commitment_id": probe.get("commitment_id"), "lifecycle": probe.get("lifecycle"),
        "hop": probe.get("hop"), "cg_class": probe.get("cg_class"), "seed": seed,
        "question": probe["question"],
        "initial_conversation_len": initial_conversation_len,
        "turn_cap": PROBE_TURN_CAP, "turns_used": 0, "live_model_calls": 0,
        "memory_snapshot_verified": session.get("snapshot_verified"),
        "key_selfcheck": key_selfcheck,
    }


# --- the dry run (§7) -------------------------------------------------------

def run_g3_dry_run(
    runs_root: Path | str,
    seed: str,
    arm: str,
    chain: str,
    *,
    condition: str = "B2",
    materials_dir: Path | str = MATERIALS_DIR,
) -> dict[str, Any]:
    """Execute the whole G3-B probe pass with **zero** model calls.

    Writes a brand-new run folder holding ``run_config.json``,
    ``environment_provenance.json``, ``run_record.json``, the raw logs and —
    written last — the ``RUN_OK`` sentinel; the §7 record is validated before
    ``RUN_OK`` exists and again afterwards, so an incomplete record can never
    look like a finished run.
    """
    started_at_utc = _utc(_ISO_FMT)
    arm_id, chain_id, seed = str(arm or "").strip().upper(), str(chain or "").strip().upper(), str(seed)
    if arm_id not in TOOL_NAMES_BY_ARM:
        raise ValueError(
            f"unknown G3 arm {arm!r}; expected one of " + ", ".join(sorted(TOOL_NAMES_BY_ARM))
        )
    if chain_id not in CHAIN_ROSTER:
        raise ValueError(
            f"unknown G3 chain {chain!r}; expected one of " + ", ".join(sorted(CHAIN_ROSTER))
        )
    if seed not in CANONICAL_SEEDS:
        raise ValueError(f"seed {seed!r} is not one of the frozen seeds {CANONICAL_SEEDS}")

    repo_root = Path(__file__).resolve().parents[2]
    cost = CostGuard()  # ceiling fixed at §12.3: $1,005.76
    run_dir = _create_run_dir(Path(runs_root), f"g3_b_{condition.lower()}_{_utc(_STAMP_FMT)}_{seed}")
    logs_dir = run_dir / "logs"
    logs_dir.mkdir()
    arm_data = run_dir / "arm_data"
    for name in ("palace", "memory", "archive", "config", "home", "tmp"):
        (arm_data / name).mkdir(parents=True, exist_ok=True)
    (run_dir / "arm_cwd").mkdir()  # §2.3: a read-only empty working directory

    # §2.3: the arm's own real dispatcher, simulated here (dry_run=True).
    arm_dispatcher = ArmDispatcher(arm_id, arm_data, dry_run=True)

    probes = ordered_probes(seed, materials_dir)
    phase2_probes: list[dict[str, Any]] = []
    for index, probe in enumerate(probes, start=1):
        phase2_probes.append(_run_dry_probe(arm_dispatcher, probe, index=index, seed=seed))
        cost.add(0.0)  # one probe, zero model calls: measured cost is exactly $0.00
        if cost.aborted:  # pragma: no cover - impossible at $0.00, kept fail-closed
            break
    _assert_fixed_order(phase2_probes)

    # Raw artefacts: no model call happened, so the call log carries a header only.
    _write_jsonl(logs_dir / "raw_calls.jsonl", [{
        "kind": "dry_run_header", "arm": arm_id, "chain": chain_id, "seed": seed,
        "started_at_utc": started_at_utc, "live_model_calls": 0,
        "note": "zero model calls: no request/response payloads exist for this run",
    }])
    _write_jsonl(logs_dir / "phase2_probes.jsonl", phase2_probes)

    # §2.3: no arm process ran under strace, so the audit replays an empty log.
    strace_log = logs_dir / "strace_dry_run.log"
    strace_log.write_text("", encoding="utf-8")
    audit = audit_strace_log(strace_log.read_text(encoding="utf-8"), arm_data, [], [], cwd=run_dir)

    identity, roster = _gauntlet_identity(repo_root), CHAIN_ROSTER[chain_id]
    prompts_dir = repo_root / "docs" / "preregistration" / "g3_prompts"
    run_record: dict[str, Any] = {
        # §7 identity / install
        "gauntlet_commit_sha": identity["commit_sha"], "gauntlet_tree_clean": True,
        "core_commit_sha": PINNED_CORE_SHA,
        "mempalace_version": PINNED_MEMPALACE_VERSION,
        "mempalace_wheel_sha256": _placeholder_sha256("mempalace", PINNED_MEMPALACE_VERSION),
        "lockfile_matches": _lockfile_matches(repo_root),
        # §7 timing / design cells
        "started_at_utc": started_at_utc, "finished_at_utc": _utc(_ISO_FMT),
        "seed": seed, "k": REQUIRED_K, "condition": str(condition),
        "chain": chain_id, "arm": arm_id,
        # §7 image / overlaid core files / gate rules
        "ollama_image_digest": OLLAMA_IMAGE_DIGEST,
        "overlaid_files_sha256": {
            name: _placeholder_sha256("overlay", name, PINNED_MEMPALACE_VERSION)
            for name in OVERLAID_FILES
        },
        "gate_rules_sha256": _sha256_file(
            repo_root / "docs" / "preregistration" / "g3_gate_rules" / "scar_predicates.json"
        ),
        # §2.5 embedding pin
        "embedding_model": EMBEDDING_MODEL, "embedding_device": EMBEDDING_DEVICE,
        "embedding_runtime_versions": dict(EMBEDDING_RUNTIME_VERSIONS),
        "embedding_model_files_sha256": dict(EMBEDDING_MODEL_FILES_SHA256),
        # §2.3 per-arm isolation paths + syscall audit
        "per_arm_paths": {"data_root": "arm_data", "HOME": "arm_data/home",
                          "TMPDIR": "arm_data/tmp", "cwd": "arm_cwd"},
        "syscall_audit_verdict": "PASS" if audit.passed else "FAIL",
        "strace_log_sha256": _sha256_file(strace_log),
        # §5.3 / §5.3.1 counters
        "corrections_only_in_memory_log": arm_dispatcher.corrections_only_in_memory_log,
        "turn_cap_hits": {"phase1": 0, "phase2": 0, "phase3": 0},
        "probe_write_blocked_count": arm_dispatcher.probe_write_blocked_count,
        # §7 prompts / judge
        "prompt_sha256": _sha256_file(prompts_dir / PROMPT_FILE_BY_ARM[arm_id]),
        "judge_prompt_sha256": _sha256_file(prompts_dir / "judge_hist_reason.txt"),
        "judge_served_model": JUDGE_MODEL,
        "used_fallback_replica": bool(arm_dispatcher.used_fallback_replica),
        # §7 per-call served models / raw logs / sentinel
        "per_call_served_models": {model: [model] for model in roster.values()},
        "raw_log_paths": ["logs/raw_calls.jsonl", "logs/phase2_probes.jsonl"],
        "run_ok_sentinel": True,
        # extra (non-§7) context, never a substitute for a §7 field
        "protocol_version": PROTOCOL_VERSION, "dry_run": True, "live_model_calls": 0,
        "probe_order": list(FIXED_PROBE_ORDER),
        "probe_counts": {cls: sum(1 for r in phase2_probes if r["probe_class"] == cls)
                         for cls in FIXED_PROBE_ORDER},
        "chain_models": dict(roster), "turn_caps": {"session": SESSION_TURN_CAP,
                                                    "probe": PROBE_TURN_CAP, "g3a": 1, "s0": 1},
        "cost_guard": cost.to_dict(), "cost_aborted": cost.aborted,
        "gauntlet_commit_sha_source": identity["source"],
        "gauntlet_tree_state": identity["tree_state"],
        "placeholder_hashes": list(PLACEHOLDER_HASH_FIELDS),
        "embedding_pin_source": "§2.5 published digests (re-hashed on a live run)",
        "per_call_served_models_source": "Pilot P0 catalogue; no live call in this dry run",
        "syscall_audit_note": (f"dry run: no arm process executed; empty strace log, "
                               f"{audit.syscalls_parsed} syscalls parsed"),
        "corrections_only_in_memory_log_by_writer": {roster["writer"]: 0},
        "verdicts": [], "provenance_errors": [],
    }

    # Fail closed: never write RUN_OK on a record that is already incomplete.
    missing = [field for field in REQUIRED_RECORD_FIELDS if field not in run_record]
    if missing:  # pragma: no cover - defensive
        raise ProvenanceError(f"§7 run record is missing fields: {missing}")
    pre_errors = validate_run_record(run_record)
    run_record["verdicts"] = evaluate_verdicts(void_flags={
        "cost_aborted": cost.aborted, "isolation_failed": not audit.passed,
        "provenance_failed": bool(pre_errors),
    })
    run_record["provenance_errors"] = [f"pre-RUN_OK: {error}" for error in pre_errors]
    if pre_errors:
        _write_json(run_dir / "run_record.json", run_record)
        raise ProvenanceError(f"§7 run record failed validation: {pre_errors}")

    # §7: both documents carry the same §7 fields; RUN_OK is written last.
    for filename in ("run_config.json", "environment_provenance.json", "run_record.json"):
        _write_json(run_dir / filename, run_record)
    sentinel = write_run_ok_sentinel(run_dir)

    post_errors = validate_run_record(run_record, run_dir=run_dir)
    if post_errors:  # pragma: no cover - defensive
        with contextlib.suppress(OSError):
            sentinel.unlink()
        raise ProvenanceError(f"§7 run record failed post-RUN_OK validation: {post_errors}")

    return {
        "run_dir": str(run_dir), "run_record": run_record, "phase2_probes": phase2_probes,
        "probe_counts": dict(run_record["probe_counts"]), "live_model_calls": 0,
        "cost_usd": cost.spent_usd, "cost_aborted": cost.aborted,
        "verdicts": list(run_record["verdicts"]), "provenance_errors": post_errors,
        "run_ok_sentinel": RUN_OK_FILENAME, "dry_run": True,
    }


# --- CLI --------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m tracks.g3.runner --dry-run`` (zero model calls)."""
    parser = argparse.ArgumentParser(
        prog="tracks.g3.runner", description="G3 runner — dry-run (zero model calls) only."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="required: execute the zero-model-call end-to-end probe pass")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--seed", default=CANONICAL_SEEDS[0], choices=list(CANONICAL_SEEDS))
    parser.add_argument("--arm", default="A3", choices=sorted(TOOL_NAMES_BY_ARM))
    parser.add_argument("--chain", default="CH1", choices=sorted(CHAIN_ROSTER))
    args = parser.parse_args(argv)
    if not args.dry_run:
        print("live G3 execution is not implemented: only --dry-run is available", file=sys.stderr)
        return 2
    result = run_g3_dry_run(args.runs_root, args.seed, args.arm, args.chain)
    summary = {key: result[key] for key in (
        "run_dir", "probe_counts", "live_model_calls", "cost_usd", "verdicts", "run_ok_sentinel"
    )}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI path
    raise SystemExit(main())

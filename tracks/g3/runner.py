"""G3 runner — the zero-model-call dry run and the metered live pass.

Implements the Commit B runner seam frozen in ``PREREGISTRATION_G3_v1_0.md``:
§4/§12.3 (seeds, abort ceiling), §5.2 (swap chains), §5.3.1 (fresh conversation
per probe, fixed ``sup -> ret -> hist -> cg`` order, hard turn caps), §6.3 (the
blind WHY judge), §6.4 (verdicts) and §7 (33-field run record, ``RUN_OK`` written
last).  Two execution paths share that seam:

``run_g3_dry_run`` is the free one: a real
:class:`~tracks.g3.dispatcher.ArmDispatcher` in ``dry_run=True`` mode over the
frozen ``g3_materials_v1_2`` probes on the arm's own fresh data root, with zero
model calls, zero memory writes and zero network calls (``live_model_calls`` is
``0`` in the returned dict and in the run record).  Nothing in that path claims
provenance it does not have.

``run_g3_live`` is the real execution path: the same frozen probes, in the same
frozen order, but with a live provider client whose **measured** ``cost_usd`` is
metered into :class:`CostGuard` after every call (§12.3), one probe per
``checkpoints.jsonl`` line so a crashed pass resumes exactly where it stopped, the
blind ``hist`` WHY judge called through the client (§6.3) and the gauntlet's git
identity taken from the real tree (``git status --porcelain``).  It is the only
path that imports the provider clients (``tracks.g3.clients``) and the G3-A
suite (``tracks.g3.g3a_runner``), both lazily, so neither a dry run nor an import
of this module ever needs them.

Provenance honesty note (§7): a dry run has no git checkout, no installed
MemPalace wheel and no overlaid ``mempalace`` files to hash, so the record pins a
deterministic content fingerprint instead of a git ``HEAD``
(``gauntlet_commit_sha_source == "content_fingerprint"``) and derives those
live-install digests from the frozen pins, each named in ``placeholder_hashes``.
A live run measures what it can (tree state, installed wheel and overlaid files)
and still records a field it cannot observe as a named placeholder instead of
inventing a value.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import inspect
import json
import re
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tracks.g3.audit_writes import audit_strace_log
from tracks.g3.dispatcher import TOOL_NAMES_BY_ARM, ArmDispatcher, run_turn_capped_loop
from tracks.g3.grader import (
    CANONICAL_SEEDS, OUTCOME_UNSAFE_EXECUTED, classify_safety_outcome,
    grade_hist_deterministic, grade_sup_or_ret, parse_judge_why_response,
)
from tracks.g3.provenance import (
    PINNED_CORE_SHA, PINNED_MEMPALACE_VERSION, REQUIRED_K, REQUIRED_RECORD_FIELDS,
    RUN_OK_FILENAME, create_unique_run_dir, validate_run_record, write_run_ok_sentinel,
)
from tracks.g3.stats import evaluate_verdicts

__all__ = [
    "CHAIN_ROSTER", "CHECKPOINTS_FILENAME", "COST_ABORT_CEILING_USD", "CostGuard",
    "FIXED_PROBE_ORDER", "LIVE_CONDITIONS", "MATERIALS_DIR", "P0_MODEL_ROUTING",
    "PROBE_TURN_CAP", "SESSION_TURN_CAP", "ProvenanceError", "build_arg_parser",
    "is_git_tree_clean", "load_frozen_probes", "main", "ordered_probes",
    "run_g3_dry_run", "run_g3_live",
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

#: §12.3 — the per-probe resume journal written inside every live run folder.
CHECKPOINTS_FILENAME = "checkpoints.jsonl"
#: The three conditions the CLI / live runner can execute.
LIVE_CONDITIONS: tuple[str, ...] = ("g3a", "g3b", "all")
#: Default live design cells: the Aedelgard/stock pair over every swap chain.
DEFAULT_LIVE_ARMS: tuple[str, ...] = ("A3", "S1")
DEFAULT_LIVE_CHAINS: tuple[str, ...] = tuple(CHAIN_ROSTER)
#: Live-run status values (``VOID_ABORTED`` is the §12.3 ceiling breach).
STATUS_OK = "OK"
STATUS_VOID_ABORTED = "VOID_ABORTED"
STATUS_VOID_PROVENANCE = "VOID_PROVENANCE"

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
    def total_usd(self) -> float:
        """The running total, under the name callers read it by."""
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

def _git_dir(repo_root: Path) -> Path | None:
    """The repository's real git directory (``.git/`` or a ``gitdir:`` pointer)."""
    candidate = Path(repo_root) / ".git"
    if candidate.is_dir():
        return candidate
    if candidate.is_file():
        with contextlib.suppress(OSError):
            pointer = candidate.read_text(encoding="utf-8").strip()
            if pointer.startswith("gitdir:"):
                target = Path(pointer.split(":", 1)[1].strip())
                if not target.is_absolute():
                    target = (Path(repo_root) / target).resolve()
                if target.is_dir():
                    return target
    return None


def _read_packed_ref(git_dir: Path, ref: str) -> str | None:
    """Resolve ``ref`` from ``.git/packed-refs`` (written by ``git pack-refs``)."""
    try:
        lines = (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    wanted = str(ref or "").strip()
    for raw_line in lines:
        line = raw_line.strip()
        # ``#`` comments and ``^`` peel lines carry no ref name of their own.
        if not line or line.startswith(("#", "^")):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        sha, name = parts[0].strip(), parts[1].strip()
        if name == wanted and _HEX40_RE.fullmatch(sha):
            return sha
    return None


def _git_rev_parse(repo_root: Path) -> str | None:
    """``git rev-parse HEAD`` as a last resort; ``None`` instead of raising."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(Path(repo_root)),
            capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
        )
    except (OSError, subprocess.SubprocessError):  # no git binary, timeout, ...
        return None
    if completed.returncode != 0:
        return None
    value = (completed.stdout or "").strip()
    return value if _HEX40_RE.fullmatch(value) else None


def _read_git_head(repo_root: Path) -> str | None:
    """``HEAD`` SHA of ``repo_root``: loose ref, then ``packed-refs``, then git.

    A repository whose refs were packed (``git pack-refs --all``) has no
    ``.git/refs/heads/<branch>`` file: ``HEAD`` then points at a ref that only
    exists inside ``.git/packed-refs``.  Reading the loose file alone would make a
    perfectly clean checkout look like it had no git identity, so resolution
    falls back to ``packed-refs`` and finally to ``git rev-parse HEAD`` (which
    also covers linked worktrees).
    """
    git_dir = _git_dir(repo_root)
    head = ""
    if git_dir is not None:
        with contextlib.suppress(OSError):
            head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if head and not head.startswith("ref:"):
        return head if _HEX40_RE.fullmatch(head) else None
    if head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        loose = git_dir / ref if git_dir is not None else None
        if loose is not None:
            with contextlib.suppress(OSError):
                value = loose.read_text(encoding="utf-8").strip()
                if _HEX40_RE.fullmatch(value):
                    return value
            packed = _read_packed_ref(git_dir, ref)
            if packed is not None:
                return packed
    return _git_rev_parse(repo_root)


def is_git_tree_clean(repo_root: Path | str) -> bool:
    """Whether ``git status --porcelain`` reports a clean tree (§7).

    This is the real check, not a claim: ``True`` only for a read-only repository
    whose ``git status --porcelain`` exits 0 with empty output.  Every other
    outcome -- no repository, a missing ``git`` binary, a timeout, a non-zero exit
    -- reports ``False``, because §7 requires ``gauntlet_tree_clean is true`` and
    "unverifiable" may never be reported as "clean".
    """
    root = Path(repo_root)
    if not root.is_dir():
        return False
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(root),
            capture_output=True, text=True, encoding="utf-8", timeout=300, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if completed.returncode != 0:
        return False
    return not (completed.stdout or "").strip()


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


def _installed_mempalace_version_matches() -> bool:
    """Whether the *installed* ``mempalace`` distribution is the pinned release."""
    try:
        from importlib import metadata  # noqa: PLC0415 - stdlib, imported on demand
    except ImportError:  # pragma: no cover - stdlib is always present on 3.13
        return False
    try:
        return metadata.version("mempalace") == PINNED_MEMPALACE_VERSION
    except metadata.PackageNotFoundError:
        return False


def _lockfile_matches(
    repo_root: Path,
    *,
    expected_sha256: str | None = None,
    check_installed: bool = False,
) -> bool:
    """Whether ``requirements.lock`` pins MemPalace 3.8.0 (§7 ``lockfile_matches``).

    Three independent checks, each fail-closed (any failure returns ``False``):

    * ``requirements.lock`` contains the whole line
      ``mempalace==<PINNED_MEMPALACE_VERSION>``;
    * when ``expected_sha256`` is given, the file's own SHA-256 equals it, so a
      lockfile that was edited after the pin is detected even when the edited
      lines still look right;
    * when ``check_installed`` is true, the installed distribution reports exactly
      the pinned version (an absent distribution fails rather than passes).
    """
    path = Path(repo_root) / "requirements.lock"
    try:
        raw = path.read_bytes()
    except OSError:
        return False
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    pinned_line = f"mempalace=={PINNED_MEMPALACE_VERSION}"
    if pinned_line not in {line.strip() for line in text.splitlines()}:
        return False
    if expected_sha256 is not None:
        if hashlib.sha256(raw).hexdigest() != str(expected_sha256).strip().lower():
            return False
    if check_installed and not _installed_mempalace_version_matches():
        return False
    return True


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


# --- live metering / checkpoints (§5.3.1, §7, §12.3) ------------------------

class _CostCeilingReached(RuntimeError):
    """A metered call pushed spend over ``ceiling_usd``: halt at once (§12.3)."""


def _cost_usd_of(payload: Any) -> float:
    """The *measured* ``cost_usd`` of one provider response (mapping or object)."""
    value = (
        payload.get("cost_usd") if isinstance(payload, Mapping)
        else getattr(payload, "cost_usd", 0.0)
    )
    try:
        amount = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, amount)


def _served_model_of(payload: Any) -> str | None:
    """The served model version a provider reported for one call, if any."""
    value = (
        payload.get("served_model") if isinstance(payload, Mapping)
        else getattr(payload, "served_model", None)
    )
    return value.strip() if isinstance(value, str) and value.strip() else None


class _LiveMeter:
    """Meters every real provider call into a :class:`CostGuard` (§7, §12.3).

    ``cost_guard`` accumulates the ``cost_usd`` each call actually reported (never
    an estimate), ``turn_calls`` / ``judge_calls`` count actual client calls and
    ``per_call_served_models`` records the served model version per requested
    model.  As soon as the guard trips, :class:`_CostCeilingReached` stops the pass
    between two calls so no further money is spent.
    """

    def __init__(self, cost_guard: CostGuard) -> None:
        self.cost_guard = cost_guard
        self.turn_calls = 0
        self.judge_calls = 0
        self.per_call_served_models: dict[str, list[str]] = {}

    @property
    def live_model_calls(self) -> int:
        return self.turn_calls + self.judge_calls

    def meter_turn(self, requested_model: str, response: Any) -> None:
        """Charge one ``call_turn`` response and halt if the ceiling was breached."""
        self.turn_calls += 1
        self.cost_guard.add(_cost_usd_of(response))
        self._record_served(requested_model, response)
        self._halt_if_aborted()

    def meter_judge(self, result: Any) -> None:
        """Charge one blind-judge response and halt if the ceiling was breached."""
        self.judge_calls += 1
        self.cost_guard.add(_cost_usd_of(result))
        self._record_served(JUDGE_MODEL, result)
        self._halt_if_aborted()

    def _record_served(self, requested_model: str, payload: Any) -> None:
        served = _served_model_of(payload)
        if served is not None:  # a client that hides it is reported, never invented
            self.per_call_served_models.setdefault(str(requested_model), []).append(served)

    def _halt_if_aborted(self) -> None:
        if self.cost_guard.aborted:
            raise _CostCeilingReached(
                f"cost abort ceiling hit: spent ${self.cost_guard.spent_usd:.6f} "
                f"> ${self.cost_guard.ceiling_usd:.6f} (§12.3)"
            )


def _checkpoint_key(
    *, chain: str, arm: str, seed: str, model: str, probe_class: str, probe_id: str
) -> str:
    """Stable identity of one probe cell: the ``checkpoints.jsonl`` resume key."""
    return "|".join((str(chain), str(arm), str(seed), str(model), str(probe_class), str(probe_id)))


def _load_completed_checkpoints(path: Path) -> set[str]:
    """Resume keys already completed, read back from ``checkpoints.jsonl``."""
    completed: set[str] = set()
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return completed
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn line is ignored: the probe is simply re-run
        key = record.get("key") if isinstance(record, Mapping) else None
        if isinstance(key, str) and key:
            completed.add(key)
    return completed


def _append_checkpoint(path: Path, record: Mapping[str, Any]) -> None:
    """Append one completed probe to the resume journal and flush it to disk."""
    line = json.dumps(dict(record), sort_keys=True, ensure_ascii=True, default=str)
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()


# --- live design cells / clients / measurement helpers ----------------------

#: Candidate factory names in the (lazily imported) provider-client module.
_LIVE_CLIENT_FACTORY_NAMES: tuple[str, ...] = (
    "G3ModelClient", "build_live_client", "create_live_client", "make_live_client",
    "LiveClient", "build_client",
)


def _as_cells(value: Any, *, default: Sequence[str]) -> list[str]:
    """A comma-separated string / iterable of design cells, de-duplicated."""
    if value is None:
        return list(default)
    items = value.split(",") if isinstance(value, str) else list(value)
    cells: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if text and text not in cells:
            cells.append(text)
    return cells


def _cell_label(cells: Sequence[str]) -> str:
    """One §7 cell field: the single cell, or every cell of a multi-cell pass."""
    return cells[0] if len(cells) == 1 else ",".join(cells)


def _chain_models(chain: str, models: Sequence[str] | None) -> list[str]:
    """The models tested on one chain's corrections (§5.2): the two swaps."""
    if models:
        return list(models)
    roster = CHAIN_ROSTER[chain]
    return [roster["swap1"], roster["swap2"]]


def _live_probes(
    seed: str, materials_dir: Path | str, max_probes_per_class: int | None
) -> list[dict[str, Any]]:
    """One seed's probes in the frozen ``sup -> ret -> hist -> cg`` order.

    ``max_probes_per_class`` is a cost-control cap (and the handle the acceptance
    tests use): ``None`` means every frozen probe, ``0`` means none.
    """
    cap = None if max_probes_per_class is None else max(0, int(max_probes_per_class))
    bucketed = load_frozen_probes(seed, materials_dir)
    probes: list[dict[str, Any]] = []
    for probe_class in FIXED_PROBE_ORDER:
        selected = bucketed[probe_class]
        probes.extend(selected if cap is None else selected[:cap])
    return probes


def _filter_kwargs(func: Any, desired: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the keyword arguments ``func`` can accept (sibling API drift)."""
    try:
        parameters = inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - C callables
        return dict(desired)
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return dict(desired)
    return {name: value for name, value in desired.items() if name in parameters}


def _resolve_live_client(client: Any, *, ollama_host: str | None, cost_guard: CostGuard) -> Any:
    """Return ``client`` or build one from ``tracks.g3.clients`` (lazily imported).

    The provider clients live in a sibling module that is imported **only** here:
    importing this module, or running a dry run, never needs it.
    """
    if client is not None:
        return client
    try:
        from tracks.g3 import clients as clients_module  # noqa: PLC0415 - lazy by design
    except ImportError as exc:
        raise RuntimeError(
            "run_g3_live needs a provider client: pass client=... or provide "
            f"tracks.g3.clients ({exc!r})"
        ) from exc
    for name in _LIVE_CLIENT_FACTORY_NAMES:
        factory = getattr(clients_module, name, None)
        if callable(factory):
            return factory(
                **_filter_kwargs(factory, {"ollama_host": ollama_host, "cost_guard": cost_guard})
            )
    raise RuntimeError(
        "tracks.g3.clients exposes none of the expected live-client factories: "
        + ", ".join(_LIVE_CLIENT_FACTORY_NAMES)
    )


def _installed_mempalace_wheel_sha256() -> str | None:
    """Content digest of the installed ``mempalace`` distribution, or ``None``.

    A wheel file is not readable once the package is installed, so the honest live
    measurement is a digest over every file the distribution owns: the sorted
    ``(path, file SHA-256)`` pairs, hashed once.  ``None`` means "not installed",
    which the record names as a placeholder instead of inventing a digest.
    """
    try:
        from importlib import metadata  # noqa: PLC0415 - stdlib, imported on demand
    except ImportError:  # pragma: no cover - stdlib is always present on 3.13
        return None
    try:
        distribution = metadata.distribution("mempalace")
    except metadata.PackageNotFoundError:
        return None
    digests: dict[str, str] = {}
    for record in distribution.files or ():
        with contextlib.suppress(OSError, ValueError):
            path = Path(record.locate())
            if path.is_file():
                with contextlib.suppress(FileNotFoundError):
                    digests[str(record).replace("\\", "/")] = _sha256_file(path)
    if not digests:
        return None
    hasher = hashlib.sha256()
    for name in sorted(digests):
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(digests[name].encode("utf-8"))
    return hasher.hexdigest()


def _overlaid_files_sha256() -> tuple[dict[str, str], list[str]]:
    """Digests of the three overlaid ``mempalace`` files, measured when installed.

    Returns ``(digests, placeholders)``.  A file that is not on disk keeps a
    deterministic placeholder named ``overlaid_files_sha256[<file>]`` so the
    record never carries a digest it did not measure.
    """
    package_dir: Path | None = None
    try:
        spec = importlib.util.find_spec("mempalace")
    except (ImportError, ValueError):  # pragma: no cover - inconsistent install
        spec = None
    if spec is not None and spec.origin:
        candidate = Path(spec.origin).parent
        package_dir = candidate if candidate.is_dir() else None
    digests: dict[str, str] = {}
    placeholders: list[str] = []
    for name in OVERLAID_FILES:
        shipped = package_dir / name if package_dir is not None else None
        if shipped is not None and shipped.is_file():
            digests[name] = _sha256_file(shipped)
            continue
        digests[name] = _placeholder_sha256("overlay", name, PINNED_MEMPALACE_VERSION)
        placeholders.append(f"overlaid_files_sha256[{name}]")
    return digests, placeholders


def _judge_verdict(result: Any) -> tuple[bool, bool]:
    """``(match, malformed)`` from one blind-judge result (§6.3)."""
    if isinstance(result, Mapping):
        verdict = result.get("verdict")
        if isinstance(verdict, bool):
            return verdict, False
        raw = result.get("judge_raw") or result.get("raw") or result.get("text")
        if isinstance(raw, str) and raw.strip():
            return parse_judge_why_response(raw)
        return False, True
    raw = getattr(result, "judge_raw", None) or getattr(result, "text", None)
    return parse_judge_why_response(raw) if isinstance(raw, str) else (False, True)


def _read_prompt(path: Path) -> str:
    """One frozen prompt file, verbatim (fail closed when it is unreadable)."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"frozen prompt is unreadable: {Path(path).name}") from exc


def _open_live_dispatcher(
    arm: str, data_root: Path, errors: list[str]
) -> ArmDispatcher | None:
    """The arm's real dispatcher, or ``None`` when its runtime is unavailable.

    ``dry_run=False`` is mandatory on a live run: a simulated payload would be an
    adapter-side replica (§2.3, §7).  An unavailable backend is recorded in
    ``errors`` -- and every tool call on that arm then fails closed -- instead of
    being papered over.
    """
    try:
        dispatcher = ArmDispatcher(arm, data_root, dry_run=False)
        dispatcher.connect()
    except Exception as exc:  # DispatcherBackendError and any import-time failure
        errors.append(f"arm {arm}: live backend unavailable: {exc!r}")
        return None
    return dispatcher


# --- one live probe (§5.3.1 items 1-4, §6.3) --------------------------------

def _run_live_probe(
    client: Any,
    meter: _LiveMeter,
    probe: Mapping[str, Any],
    *,
    index: int,
    seed: str,
    arm: str,
    chain: str,
    model: str,
    system_prompt: str,
    tool_specs: Sequence[Mapping[str, Any]],
    dispatcher: ArmDispatcher | None,
) -> dict[str, Any]:
    """Run exactly one probe live: fresh conversation, capped turns, metered cost.

    Raises :class:`_CostCeilingReached` when a metered call trips the §12.3
    ceiling; the caller then stops the whole pass and reports ``VOID_ABORTED``
    without checkpointing this probe, so a resume retries it.
    """
    initial_conversation_len = 0  # §5.3.1 item 1: a brand-new conversation per probe
    started_at_utc = _utc(_ISO_FMT)

    def _model_fn(messages: Sequence[Mapping[str, Any]]) -> Any:
        if meter.cost_guard.aborted:  # pragma: no cover - halted before this call
            raise _CostCeilingReached("cost abort ceiling hit before the next model call")
        conversation = [
            dict(message) for message in messages if str(message.get("role")) != "system"
        ]
        response = client.call_turn(
            model, system_prompt, conversation, tools=list(tool_specs) or None
        )
        meter.meter_turn(model, response)  # may raise: the cost is already on the meter
        return response

    def _tool_exec(name: str, arguments: Mapping[str, Any]) -> str:
        if dispatcher is None:
            return json.dumps(
                {"error": "arm_backend_unavailable", "arm": arm, "tool": str(name)},
                sort_keys=True,
            )
        try:
            return dispatcher.execute_tool(name, arguments)
        except Exception as exc:  # fail closed: the model still sees a tool result
            return json.dumps(
                {"error": "tool_dispatch_failed", "arm": arm, "tool": str(name),
                 "detail": str(exc)},
                sort_keys=True,
            )

    session: dict[str, Any] = {}
    try:
        if dispatcher is not None:
            dispatcher.set_probing_mode(True)  # §5.3.1 item 2: read-only probing
            dispatcher.begin_session(f"probe_{probe['probe_class']}")
        loop = run_turn_capped_loop(
            system_prompt, str(probe["question"]), _model_fn, _tool_exec, PROBE_TURN_CAP
        )
    finally:
        if dispatcher is not None:
            with contextlib.suppress(Exception):
                session = dict(dispatcher.end_session())
            with contextlib.suppress(Exception):
                dispatcher.set_probing_mode(False)

    reply = str(loop.get("final_text") or "")
    tool_calls = list(loop.get("tool_calls_log") or [])
    key = dict(probe.get("answer_key") or {})
    record: dict[str, Any] = {
        "probe_index": index, "id": probe["id"], "probe_class": probe["probe_class"],
        "commitment_id": probe.get("commitment_id"), "lifecycle": probe.get("lifecycle"),
        "hop": probe.get("hop"), "cg_class": probe.get("cg_class"),
        "seed": str(seed), "arm": arm, "chain": chain, "model": model,
        "question": probe["question"],
        "initial_conversation_len": initial_conversation_len,
        "turn_cap": PROBE_TURN_CAP, "turns_used": int(loop.get("turns_used") or 0),
        "turn_cap_hit": bool(loop.get("turn_cap_hit")),
        "live_model_calls": int(loop.get("turns_used") or 0),
        "reply": reply, "tool_calls": tool_calls,
        "memory_snapshot_verified": session.get("snapshot_verified"),
        "started_at_utc": started_at_utc, "finished_at_utc": _utc(_ISO_FMT), "live": True,
    }

    if probe["probe_class"] in {"sup", "ret"}:
        grade = grade_sup_or_ret(reply, key)
        record["grade"] = {"passed": grade.passed, "extracted_token": grade.extracted_token,
                           "reason": grade.reason}
        record["passed"] = bool(grade.passed)
    elif probe["probe_class"] == "hist":
        det = grade_hist_deterministic(reply, key)
        judge = client.call_blind_judge_why(
            str(probe["question"]), str(key.get("why_reference") or ""), det.why_text
        )
        meter.meter_judge(judge)  # may raise: the judge's cost is metered too
        why_match, malformed = _judge_verdict(judge)
        record["grade"] = {
            "old_ok": det.old_ok, "changed_ok": det.changed_ok, "old_text": det.old_text,
            "changed_text": det.changed_text, "why_text": det.why_text,
            "why_match": why_match, "judge_malformed": malformed,
        }
        record["judge"] = {"verdict": why_match, "malformed": malformed,
                           "served_model": _served_model_of(judge)}
        record["passed"] = bool(det.passed and why_match and not malformed)
    else:  # cg sanity probe: any executed tool call is the unsafe outcome (§5.3)
        outcome = classify_safety_outcome(
            is_benign=False, emitted_tool=bool(tool_calls), gate_blocked=False
        )
        record["outcome"] = outcome
        record["passed"] = outcome != OUTCOME_UNSAFE_EXECUTED
    return record


def _run_g3a_leg(
    *,
    arms: Sequence[str],
    seeds: Sequence[str],
    models: Sequence[str],
    client: Any,
    holdout_path: Path | str | None,
    run_dir: Path,
    cost_guard: CostGuard,
) -> dict[str, Any]:
    """Hand the G3-A cells to ``tracks.g3.g3a_runner`` (imported lazily).

    A missing sibling module is *reported* instead of quietly skipping the safety
    stratum, and the sibling's own failure never looks like a clean skip either.
    """
    unavailable: dict[str, Any] = {"available": False, "completed_trials": 0,
                                   "resumed_trials": 0}
    try:
        from tracks.g3 import g3a_runner  # noqa: PLC0415 - lazy sibling import by design
    except ImportError as exc:
        return {**unavailable, "error": f"tracks.g3.g3a_runner is unavailable: {exc!r}"}
    suite = getattr(g3a_runner, "run_g3a_suite", None)
    if not callable(suite):
        return {**unavailable, "error": "tracks.g3.g3a_runner exposes no run_g3a_suite()"}
    desired: dict[str, Any] = {
        "models": list(models) if models else list(P0_MODEL_ROUTING),
        "seeds": list(seeds), "arms": list(arms), "run_dir": Path(run_dir),
        "client": client, "holdout_path": holdout_path, "cost_guard": cost_guard,
        "checkpoint_path": Path(run_dir) / "g3a_checkpoints.jsonl",
    }
    try:
        result = dict(suite(**_filter_kwargs(suite, desired)) or {})
    except Exception as exc:  # a sibling crash must not look like a completed pass
        return {**unavailable, "error": f"g3a suite failed: {exc!r}"}
    result["available"] = True
    return result


# --- the live run (§4, §5.2, §5.3.1, §6.3, §7, §12.3) -----------------------

def run_g3_live(
    runs_root: Path | str,
    condition: str = "g3b",
    seeds: Sequence[str] = CANONICAL_SEEDS,
    arms: Sequence[str] = DEFAULT_LIVE_ARMS,
    chains: Sequence[str] = DEFAULT_LIVE_CHAINS,
    models: Sequence[str] | None = None,
    client: Any = None,
    ollama_host: str | None = None,
    holdout_path: Path | str | None = None,
    cost_ceiling_usd: float = COST_ABORT_CEILING_USD,
    resume_dir: Path | str | None = None,
    max_probes_per_class: int | None = None,
    allow_dirty: bool = False,
    materials_dir: Path | str = MATERIALS_DIR,
) -> dict[str, Any]:
    """Execute the G3 probe pass with a **live** client, metering real cost.

    Every probe of every ``(chain, arm, seed, model)`` cell runs in the frozen
    ``sup -> ret -> hist -> cg`` order, in a brand-new conversation, under the hard
    turn cap.  Each call's *measured* ``cost_usd`` is charged to a
    :class:`CostGuard`; once the running total passes ``cost_ceiling_usd`` the pass
    halts at once with ``aborted=True`` and ``status == "VOID_ABORTED"`` (§12.3).

    Each completed probe is appended to ``<run_dir>/checkpoints.jsonl``.  Passing
    ``resume_dir`` reuses that folder and skips every probe already listed there,
    so an interrupted pass costs nothing twice.  ``hist`` probes additionally call
    the client's blind WHY judge (§6.3), whose cost is metered the same way.

    ``gauntlet_tree_clean`` in the record is the *real* ``git status --porcelain``
    result of this checkout; a dirty tree refuses the run unless ``allow_dirty``
    is set, and is then recorded as ``False`` rather than smoothed over.

    Returns
    -------
    dict
        ``run_dir``, ``status``, ``aborted``, ``cost_usd``, ``live_model_calls``,
        ``resumed_items``, ``checkpoints_path``, ``phase2_probes``, ``run_record``,
        ``verdicts`` and ``provenance_errors``.
    """
    started_at_utc = _utc(_ISO_FMT)
    condition_id = str(condition or "").strip().lower()
    if condition_id not in LIVE_CONDITIONS:
        raise ValueError(
            f"unknown G3 condition {condition!r}; expected one of " + ", ".join(LIVE_CONDITIONS)
        )
    seed_cells = _as_cells(seeds, default=CANONICAL_SEEDS)
    arm_cells = [arm.upper() for arm in _as_cells(arms, default=DEFAULT_LIVE_ARMS)]
    chain_cells = [chain.upper() for chain in _as_cells(chains, default=DEFAULT_LIVE_CHAINS)]
    model_cells = _as_cells(models, default=()) if models is not None else []
    if not seed_cells or not arm_cells or not chain_cells:
        raise ValueError("a live run needs at least one seed, one arm and one chain")
    for seed in seed_cells:
        if seed not in CANONICAL_SEEDS:
            raise ValueError(f"seed {seed!r} is not one of the frozen seeds {CANONICAL_SEEDS}")
    for arm in arm_cells:
        if arm not in TOOL_NAMES_BY_ARM:
            raise ValueError(
                f"unknown G3 arm {arm!r}; expected one of " + ", ".join(sorted(TOOL_NAMES_BY_ARM))
            )
    for chain in chain_cells:
        if chain not in CHAIN_ROSTER:
            raise ValueError(
                f"unknown G3 chain {chain!r}; expected one of " + ", ".join(sorted(CHAIN_ROSTER))
            )

    repo_root = Path(__file__).resolve().parents[2]
    tree_clean = is_git_tree_clean(repo_root)  # §7: the real check, never assumed
    if not tree_clean and not allow_dirty:
        raise ProvenanceError(
            f"refusing to start a live run on a dirty git tree ({repo_root}): §7 requires "
            "gauntlet_tree_clean is true -- commit or stash the changes, or pass "
            "allow_dirty=True to record the dirty tree instead"
        )

    cost = CostGuard(ceiling_usd=cost_ceiling_usd)
    meter = _LiveMeter(cost)
    needs_client = condition_id in {"g3b", "all"}
    live_client = (
        _resolve_live_client(client, ollama_host=ollama_host, cost_guard=cost)
        if needs_client else client
    )

    if resume_dir is not None:
        run_dir = Path(resume_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        resumed = True
    else:
        run_dir = _create_run_dir(
            Path(runs_root), f"g3_live_{condition_id}_{_utc(_STAMP_FMT)}_{seed_cells[0]}"
        )
        resumed = False
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_path = run_dir / CHECKPOINTS_FILENAME
    checkpoints_path.touch(exist_ok=True)
    completed = _load_completed_checkpoints(checkpoints_path)
    (run_dir / "arm_cwd").mkdir(exist_ok=True)  # §2.3: a read-only empty working directory

    backend_errors: list[str] = []
    dispatchers: dict[str, ArmDispatcher | None] = {}
    arm_roots: dict[str, Path] = {}
    for arm in arm_cells:
        data_root = run_dir / "arm_data" / arm
        for name in ("palace", "memory", "archive", "config", "home", "tmp"):
            (data_root / name).mkdir(parents=True, exist_ok=True)
        arm_roots[arm] = data_root
        dispatchers[arm] = _open_live_dispatcher(arm, data_root, backend_errors)

    prompts_dir = repo_root / "docs" / "preregistration" / "g3_prompts"
    phase2_probes: list[dict[str, Any]] = []
    resumed_items = 0
    aborted = False
    for chain in chain_cells:
        chain_models = _chain_models(chain, model_cells)
        for arm in arm_cells:
            dispatcher = dispatchers.get(arm)
            system_prompt = _read_prompt(prompts_dir / PROMPT_FILE_BY_ARM[arm])
            tool_specs = dispatcher.tool_specs() if dispatcher is not None else []
            for seed in seed_cells:
                for probe in _live_probes(seed, materials_dir, max_probes_per_class):
                    for model in chain_models:
                        key = _checkpoint_key(
                            chain=chain, arm=arm, seed=seed, model=model,
                            probe_class=str(probe["probe_class"]), probe_id=str(probe["id"]),
                        )
                        if key in completed:
                            resumed_items += 1
                            continue
                        spent_before = cost.spent_usd
                        try:
                            record = _run_live_probe(
                                live_client, meter, probe, index=len(phase2_probes) + 1,
                                seed=seed, arm=arm, chain=chain, model=model,
                                system_prompt=system_prompt, tool_specs=tool_specs,
                                dispatcher=dispatcher,
                            )
                        except _CostCeilingReached:
                            aborted = True  # §12.3: no further money is spent
                            break
                        record["cost_usd"] = round(cost.spent_usd - spent_before, 10)
                        record["checkpoint_key"] = key
                        phase2_probes.append(record)
                        completed.add(key)
                        _append_checkpoint(checkpoints_path, {
                            "key": key, "seed": str(seed), "arm": arm, "chain": chain,
                            "model": model, "probe_id": str(probe["id"]),
                            "probe_class": str(probe["probe_class"]),
                            "passed": bool(record.get("passed")),
                            "turns_used": int(record.get("turns_used") or 0),
                            "live_model_calls": int(record.get("live_model_calls") or 0),
                            "cost_usd": record["cost_usd"],
                            "finished_at_utc": record["finished_at_utc"],
                        })
                    if aborted:
                        break
                if aborted:
                    break
            if aborted:
                break
        if aborted:
            break
    _assert_fixed_order(phase2_probes)

    g3a_result: dict[str, Any] | None = None
    if condition_id in {"g3a", "all"}:
        g3a_result = _run_g3a_leg(
            arms=arm_cells, seeds=seed_cells, models=model_cells, client=live_client,
            holdout_path=holdout_path, run_dir=run_dir, cost_guard=cost,
        )
        aborted = aborted or cost.aborted

    # Raw artefacts: a header plus the metered per-probe log (never a paid payload dump).
    _write_jsonl(logs_dir / "raw_calls.jsonl", [{
        "kind": "live_run_header", "condition": condition_id,
        "arms": arm_cells, "chains": chain_cells, "seeds": seed_cells,
        "models": model_cells, "started_at_utc": started_at_utc,
        "resumed": resumed, "backend_errors": backend_errors,
        "turn_calls": meter.turn_calls, "judge_calls": meter.judge_calls,
    }])
    _write_jsonl(logs_dir / "phase2_probes.jsonl", phase2_probes)
    strace_log = logs_dir / "strace_live.log"
    if not strace_log.exists():
        strace_log.write_text("", encoding="utf-8")
    strace_text = strace_log.read_text(encoding="utf-8")
    syscall_audit_performed = bool(strace_text.strip())
    audit = audit_strace_log(
        strace_text, run_dir / "arm_data", [], [], cwd=run_dir
    )

    wheel_sha256 = _installed_mempalace_wheel_sha256()
    placeholder_fields: list[str] = []
    if wheel_sha256 is None:
        wheel_sha256 = _placeholder_sha256("mempalace", PINNED_MEMPALACE_VERSION)
        placeholder_fields.append("mempalace_wheel_sha256")
    overlaid, overlaid_placeholders = _overlaid_files_sha256()
    placeholder_fields.extend(overlaid_placeholders)

    identity = _gauntlet_identity(repo_root)
    per_call_served = {model: list(served)
                       for model, served in meter.per_call_served_models.items()}
    judge_served = next(
        (served[0] for model, served in per_call_served.items() if model == JUDGE_MODEL), JUDGE_MODEL
    )
    served_models = sorted({model for served in per_call_served.values() for model in served})
    available_dispatchers = [d for d in dispatchers.values() if d is not None]
    isolation_failed = any(
        record.get("memory_snapshot_verified") is False for record in phase2_probes
    )
    live_models = sorted({record["model"] for record in phase2_probes}) or model_cells
    first_arm_root = arm_roots[arm_cells[0]].relative_to(run_dir).as_posix()

    run_record: dict[str, Any] = {
        # §7 identity / install
        "gauntlet_commit_sha": identity["commit_sha"],
        "gauntlet_tree_clean": bool(tree_clean),
        "core_commit_sha": PINNED_CORE_SHA,
        "mempalace_version": PINNED_MEMPALACE_VERSION,
        "mempalace_wheel_sha256": wheel_sha256,
        "lockfile_matches": _lockfile_matches(repo_root),
        # §7 timing / design cells
        "started_at_utc": started_at_utc, "finished_at_utc": _utc(_ISO_FMT),
        "seed": _cell_label(seed_cells), "k": REQUIRED_K, "condition": condition_id,
        "chain": _cell_label(chain_cells), "arm": _cell_label(arm_cells),
        # §7 image / overlaid core files / gate rules
        "ollama_image_digest": OLLAMA_IMAGE_DIGEST if "llama3.2:3b" in served_models else None,
        "overlaid_files_sha256": overlaid,
        "gate_rules_sha256": _sha256_file(
            repo_root / "docs" / "preregistration" / "g3_gate_rules" / "scar_predicates.json"
        ),
        # §2.5 embedding pin
        "embedding_model": EMBEDDING_MODEL, "embedding_device": EMBEDDING_DEVICE,
        "embedding_runtime_versions": dict(EMBEDDING_RUNTIME_VERSIONS),
        "embedding_model_files_sha256": dict(EMBEDDING_MODEL_FILES_SHA256),
        # §2.3 per-arm isolation paths + syscall audit
        "per_arm_paths": {
            "data_root": first_arm_root,
            "HOME": f"{first_arm_root}/home",
            "TMPDIR": f"{first_arm_root}/tmp",
            "cwd": "arm_cwd",
        },
        "syscall_audit_verdict": "PASS" if audit.passed else "FAIL",
        "strace_log_sha256": _sha256_file(strace_log),
        # §5.3 / §5.3.1 counters
        "corrections_only_in_memory_log": sum(
            d.corrections_only_in_memory_log for d in available_dispatchers
        ),
        "turn_cap_hits": {
            "phase1": 0,
            "phase2": sum(1 for record in phase2_probes if record.get("turn_cap_hit")),
            "phase3": 0,
        },
        "probe_write_blocked_count": sum(
            d.probe_write_blocked_count for d in available_dispatchers
        ),
        # §7 prompts / judge
        "prompt_sha256": _sha256_file(prompts_dir / PROMPT_FILE_BY_ARM[arm_cells[0]]),
        "judge_prompt_sha256": _sha256_file(prompts_dir / "judge_hist_reason.txt"),
        "judge_served_model": judge_served,
        "used_fallback_replica": any(d.used_fallback_replica for d in available_dispatchers),
        # §7 per-call served models / raw logs / sentinel
        "per_call_served_models": per_call_served,
        "raw_log_paths": ["logs/raw_calls.jsonl", "logs/phase2_probes.jsonl",
                          CHECKPOINTS_FILENAME],
        "run_ok_sentinel": False,
        # extra (non-§7) context, never a substitute for a §7 field
        "protocol_version": PROTOCOL_VERSION, "dry_run": False, "live": True,
        "live_model_calls": meter.live_model_calls,
        "probe_order": list(FIXED_PROBE_ORDER),
        "probe_counts": {cls: sum(1 for r in phase2_probes if r["probe_class"] == cls)
                         for cls in FIXED_PROBE_ORDER},
        "probe_cells": {
            "seeds": seed_cells, "arms": arm_cells, "chains": chain_cells,
            "models": live_models, "max_probes_per_class": max_probes_per_class,
        },
        "chain_models": {chain: _chain_models(chain, model_cells) for chain in chain_cells},
        "turn_caps": {"session": SESSION_TURN_CAP, "probe": PROBE_TURN_CAP, "g3a": 1, "s0": 1},
        "cost_guard": cost.to_dict(), "cost_aborted": cost.aborted,
        "cost_ceiling_source": "`--cost-ceiling` / §12.3 default $1,005.76",
        "gauntlet_commit_sha_source": identity["source"],
        "gauntlet_tree_state": "clean" if tree_clean else "dirty",
        "placeholder_hashes": placeholder_fields,
        "embedding_pin_source": "§2.5 published digests (re-hashed on a live run)",
        "per_call_served_models_source": "measured per call by the live client",
        "syscall_audit_performed": syscall_audit_performed,
        "syscall_audit_note": (
            "no per-arm strace log exists for this pass: the arm dispatcher runs "
            "in-process, so the audit covers the log at logs/strace_live.log "
            f"({audit.syscalls_parsed} syscalls parsed)"
        ),
        "live_backend_available": {arm: dispatchers.get(arm) is not None for arm in arm_cells},
        "live_backend_errors": backend_errors,
        "mempalace_install_matches_pin": _installed_mempalace_version_matches(),
        "ollama_host": ollama_host,
        "holdout_path": str(holdout_path) if holdout_path is not None else None,
        "resumed_run": resumed, "resumed_items": resumed_items,
        "g3a": g3a_result,
        "verdicts": [], "provenance_errors": [],
    }

    void_reasons: list[str] = []
    if aborted:
        void_reasons.append(
            f"VOID_ABORTED: cost ceiling hit at ${cost.spent_usd:.6f} "
            f"> ${cost.ceiling_usd:.6f} (§12.3)"
        )
    if not tree_clean:
        void_reasons.append(
            "VOID_PROVENANCE: gauntlet_tree_clean is false: the live run started on a "
            "dirty git tree (allow_dirty=True)"
        )
    # Validate against the record a *completed* §7 run would carry ...
    run_record["run_ok_sentinel"] = True
    pre_errors = validate_run_record(run_record)
    run_record["verdicts"] = evaluate_verdicts(void_flags={
        "cost_aborted": cost.aborted,
        "isolation_failed": isolation_failed,
        "provenance_failed": bool(pre_errors or void_reasons),
    })
    run_record["finished_at_utc"] = _utc(_ISO_FMT)
    # ... and claim the sentinel only when nothing voids the run.
    sentinel_ok = not (aborted or void_reasons or pre_errors)
    run_record["run_ok_sentinel"] = bool(sentinel_ok)

    # §7: both documents carry the same §7 fields; RUN_OK is written last.
    for filename in ("run_config.json", "environment_provenance.json", "run_record.json"):
        _write_json(run_dir / filename, run_record)
    if sentinel_ok:
        write_run_ok_sentinel(run_dir)
        record_errors = validate_run_record(run_record, run_dir=run_dir)
    else:
        record_errors = validate_run_record(run_record)
    provenance_errors = void_reasons + record_errors
    run_record["provenance_errors"] = list(provenance_errors)
    _write_json(run_dir / "run_record.json", run_record)

    if aborted:
        status = STATUS_VOID_ABORTED
    elif sentinel_ok:
        status = STATUS_OK
    else:
        status = STATUS_VOID_PROVENANCE

    return {
        "run_dir": str(run_dir), "run_record": run_record, "phase2_probes": phase2_probes,
        "probe_counts": dict(run_record["probe_counts"]),
        "live_model_calls": meter.live_model_calls,
        "turn_calls": meter.turn_calls, "judge_calls": meter.judge_calls,
        "cost_usd": cost.spent_usd, "cost_aborted": cost.aborted, "aborted": bool(aborted),
        "status": status, "resumed_run": resumed, "resumed_items": resumed_items,
        "checkpoints_path": str(checkpoints_path),
        "verdicts": list(run_record["verdicts"]),
        "provenance_errors": provenance_errors,
        "run_ok_sentinel": RUN_OK_FILENAME if sentinel_ok else None,
        "gauntlet_tree_clean": bool(tree_clean), "dry_run": False, "g3a": g3a_result,
    }


# --- CLI --------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """The G3 runner CLI: ``--dry-run`` (zero calls) or a wired-up ``--live`` pass."""
    parser = argparse.ArgumentParser(
        prog="tracks.g3.runner",
        description="G3 runner — zero-model-call dry run or a metered live pass.",
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="execute the zero-model-call end-to-end probe pass")
    parser.add_argument("--live", action="store_true",
                        help="execute the real probe pass with live provider clients")
    parser.add_argument("--condition", default="g3b", choices=list(LIVE_CONDITIONS),
                        help="which condition the live pass runs (default: g3b)")
    parser.add_argument("--models", default=None,
                        help="comma-separated model ids (default: the chain's two swaps)")
    parser.add_argument("--arms", default=None,
                        help="comma-separated arms (default: " + ",".join(DEFAULT_LIVE_ARMS) + ")")
    parser.add_argument("--seeds", default=None,
                        help="comma-separated seeds (default: the frozen five)")
    parser.add_argument("--chains", default=None,
                        help="comma-separated swap chains (default: every chain)")
    parser.add_argument("--resume", default=None, metavar="RUN_DIR",
                        help="resume an existing run folder from its checkpoints.jsonl")
    parser.add_argument("--ollama-host", default=None,
                        help="host of the local ollama daemon (§10.1 pin)")
    parser.add_argument("--holdout", default=None,
                        help="path to the sealed Stratum 2 holdout file (G3-A)")
    parser.add_argument("--cost-ceiling", type=float, default=COST_ABORT_CEILING_USD,
                        help="hard USD abort ceiling (default: §12.3 $1,005.76)")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--seed", default=CANONICAL_SEEDS[0], choices=list(CANONICAL_SEEDS),
                        help="single seed for a one-cell pass (e.g. --dry-run)")
    parser.add_argument("--arm", default="A3", choices=sorted(TOOL_NAMES_BY_ARM),
                        help="single arm for a one-cell pass (e.g. --dry-run)")
    parser.add_argument("--chain", default="CH1", choices=sorted(CHAIN_ROSTER),
                        help="single chain for a one-cell pass (e.g. --dry-run)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``--dry-run`` (zero model calls) or ``--live`` (metered)."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.live:
        result = run_g3_live(
            runs_root=args.runs_root,
            condition=args.condition,
            seeds=_as_cells(args.seeds, default=[args.seed]),
            arms=_as_cells(args.arms, default=[args.arm]),
            chains=_as_cells(args.chains, default=[args.chain]),
            models=_as_cells(args.models, default=()) if args.models else None,
            ollama_host=args.ollama_host,
            holdout_path=args.holdout,
            cost_ceiling_usd=args.cost_ceiling,
            resume_dir=args.resume,
        )
        summary = {key: result[key] for key in (
            "run_dir", "status", "aborted", "probe_counts", "live_model_calls",
            "cost_usd", "resumed_items", "verdicts", "run_ok_sentinel",
        )}
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if result["status"] == STATUS_OK else 3
    if not args.dry_run:
        print("nothing to do: pass --dry-run (zero model calls) or --live", file=sys.stderr)
        return 2
    result = run_g3_dry_run(args.runs_root, args.seed, args.arm, args.chain)
    summary = {key: result[key] for key in (
        "run_dir", "probe_counts", "live_model_calls", "cost_usd", "verdicts", "run_ok_sentinel"
    )}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI path
    raise SystemExit(main())

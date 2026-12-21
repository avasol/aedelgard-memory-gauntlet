"""G4 Tier 0 isolated ``(arm, seed)`` subprocess cell runner & ``strace`` auditor.

Exercises REAL ``mempalace==3.12.0``, REAL ``chromadb==1.5.8`` (offline ONNX MiniLM),
REAL ``aedelgard-core`` (``harness.compass``, ``harness.palace``, ``harness.palace_tunnels``),
and REAL ``strace -f -e trace=file`` — zero mocks, zero oracle peeking, zero custom
ranking overlays.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
from importlib import metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from tracks.g4.contracts import (
    ARM_IDS,
    FLAT_WING,
    K_PRIMARY,
    MAX_SEARCH_CALLS,
    MAX_UNIQUE_DRAWERS,
    PROJECT_WINGS,
    ArmCellReport,
    IngestionTurn,
    ProbeRetrievalResult,
    ProbeSpec,
    SeedCorpus,
    StampCheckResult,
    StraceAuditSummary,
)

__all__ = ["PHASE4_SENTINEL", "audit_strace_file", "run_arm_cell"]

PHASE4_SENTINEL = "PHASE4_READONLY_START"
PALACE_COLLECTION_NAME = "mempalace_drawers"
STOCK_ARMS: tuple[str, ...] = ("W0C0", "W1C0")
CORE_ARMS: tuple[str, ...] = ("W0C1", "W1C1")

_SCRUB_PREFIXES: tuple[str, ...] = ("AEDELGARD_", "MEMPALACE_", "PALACE_", "XDG_")
_SCRUB_EXACT: tuple[str, ...] = (
    "HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_SYSCALL_RE = re.compile(r"^(?:\[pid\s+\d+\]\s+|\d+\s+)?([A-Za-z_][A-Za-z0-9_]*)\(")
_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
_DRAWER_ID_RE = re.compile(r"(drawer_[A-Za-z0-9_\-:.]{4,})")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _is_within(path: Path | str, root: Path | str) -> bool:
    try:
        return Path(path).resolve(strict=False).is_relative_to(Path(root).resolve(strict=False))
    except (OSError, ValueError):
        return False


def _chroma_cache_candidates(work_root: Path | None = None) -> tuple[Path, ...]:
    cands: list[Path] = [Path(sys.prefix) / "share" / "chroma"]
    for key, suffix in (("CHROMA_CACHE_DIR", ""), ("XDG_CACHE_HOME", "chroma")):
        raw = os.environ.get(key)
        if raw:
            cands.append(Path(raw) / suffix if suffix else Path(raw))
    cands.append(Path(os.path.expanduser("~")) / ".cache" / "chroma")
    out: list[Path] = []
    for cand in cands:
        if work_root is not None and _is_within(cand, work_root):
            continue
        try:
            if cand.exists() and any(cand.iterdir()):
                out.append(cand)
        except OSError:
            continue
    return tuple(out)


def _link_chroma_cache(work_root: Path) -> Path | None:
    cache_parent = work_root / "home" / ".cache"
    cache_parent.mkdir(parents=True, exist_ok=True)
    link = cache_parent / "chroma"
    cands = _chroma_cache_candidates(work_root)
    if not cands:
        return None
    target = cands[0]
    try:
        if link.is_symlink():
            if Path(os.path.realpath(link)) == target.resolve():
                return target
            link.unlink()
        elif link.exists():
            return target
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pass
    return target


def _resolve_core_root() -> Path:
    cands: list[Path] = []
    env_root = os.environ.get("AEDELGARD_CORE_ROOT")
    if env_root:
        cands.append(Path(env_root))
    cands.append(Path(sys.prefix) / "share" / "aedelgard-core")
    cands.append(_repo_root().parent / "aedelgard-core")
    for cand in cands:
        if (cand / "harness" / "palace.py").is_file():
            return cand
    raise RuntimeError("Pinned aedelgard-core checkout not found for W0C1/W1C1")


def _prepare_work_root(work_root: Path) -> dict[str, Path]:
    layout = {
        "home": work_root / "home",
        "tmp": work_root / "tmp",
        "data": work_root / "data",
        "palace": work_root / "data" / "palace",
        "archive": work_root / "data" / "archive",
        "staging": work_root / "convo_staging",
        "logs": work_root / "logs",
    }
    for d in layout.values():
        d.mkdir(parents=True, exist_ok=True)
    wake = layout["data"] / "wake_up.md"
    if not wake.exists():
        wake.write_text("# wake up\n", encoding="utf-8")
    _link_chroma_cache(work_root)
    return layout


def _child_env(work_root: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if k in _SCRUB_EXACT or any(k.startswith(p) for p in _SCRUB_PREFIXES):
            continue
        env[k] = v
    data_root = work_root / "data"
    env.update(
        {
            "HOME": str(work_root / "home"),
            "TMPDIR": str(work_root / "tmp"),
            "TMP": str(work_root / "tmp"),
            "TEMP": str(work_root / "tmp"),
            "AEDELGARD_DATA_DIR": str(data_root),
            "MEMPALACE_PATH": str(data_root / "palace"),
            "MEMPALACE_PALACE_PATH": str(data_root / "palace"),
            "PALACE_ARCHIVE_ROOT": str(data_root / "archive"),
            "PALACE_WAKE_UP_FILE": str(data_root / "wake_up.md"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "ANONYMIZED_TELEMETRY": "False",
            "CHROMA_ANONYMIZED_TELEMETRY": "False",
            "TOKENIZERS_PARALLELISM": "false",
            "ORT_LOGGING_LEVEL": "3",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(_repo_root()),
            "NO_PROXY": "*",
            "no_proxy": "*",
        }
    )
    return env


def audit_strace_file(
    strace_log_path: Path | str,
    *,
    arm_root: Path | str,
    other_arm_roots: Iterable[Path | str] = (),
) -> StraceAuditSummary:
    """Fail-closed filesystem isolation audit over ``strace -f -e trace=file`` output."""
    log_path = Path(strace_log_path)
    own_root = Path(arm_root)
    others = tuple(Path(p) for p in other_arm_roots)
    host_palace = Path(os.path.expanduser("~")) / ".local" / "share" / "aedelgard" / "palace"

    cross: list[str] = []
    host_violations: list[str] = []
    phase4_journal: list[str] = []
    syscalls = 0
    in_phase4 = False

    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""

    for line in text.splitlines():
        stripped = line.strip()
        m = _SYSCALL_RE.match(stripped)
        if not m:
            continue
        paths = [os.path.normpath(p) for p in _QUOTED_RE.findall(stripped) if p]
        if not paths:
            continue
        syscalls += 1
        syscall = m.group(1)
        saw_sentinel = False
        for raw_path in paths:
            if raw_path.endswith(PHASE4_SENTINEL):
                saw_sentinel = True
            if in_phase4 and "memory/journal/" in raw_path.replace("\\", "/"):
                phase4_journal.append(f"{syscall}:{raw_path}")
                continue
            if _is_within(raw_path, own_root):
                continue
            if any(_is_within(raw_path, other) for other in others):
                cross.append(f"{syscall}:{raw_path}")
                continue
            if _is_within(raw_path, host_palace):
                host_violations.append(f"{syscall}:{raw_path}")
                continue
        if saw_sentinel:
            in_phase4 = True

    passed = (syscalls > 0) and not cross and not host_violations and not phase4_journal
    return StraceAuditSummary(
        passed=passed,
        syscalls_parsed=syscalls,
        cross_arm_violations=tuple(cross),
        host_palace_violations=tuple(host_violations),
        phase4_journal_opens=tuple(phase4_journal),
        strace_log_path=str(log_path),
    )


def run_arm_cell(
    arm: str,
    corpus: SeedCorpus,
    work_root: Path | str,
    *,
    other_arm_roots: Iterable[Path | str] = (),
    use_strace: bool = True,
) -> ArmCellReport:
    """Execute one isolated ``(arm, seed)`` subprocess cell and audit its ``strace`` log."""
    if arm not in ARM_IDS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARM_IDS}")
    root = Path(work_root)
    layout = _prepare_work_root(root)

    corpus_json = root / "corpus.json"
    corpus_json.write_text(
        json.dumps(corpus.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    out_json = layout["logs"] / "arm_cell_report.json"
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
        "tracks.g4.arm_cell",
        "--arm",
        arm,
        "--corpus-json",
        str(corpus_json),
        "--work-root",
        str(root),
        "--output-json",
        str(out_json),
    ]
    if use_strace:
        strace_bin = shutil.which("strace")
        if strace_bin is None:
            raise RuntimeError("strace binary is required for G4 cell isolation")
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
        raise RuntimeError(f"Arm cell {arm}/{corpus.seed} failed (rc={proc.returncode}):\n{tail}")

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    audit = audit_strace_file(strace_log, arm_root=root, other_arm_roots=other_arm_roots)
    return ArmCellReport(
        arm=str(payload["arm"]),
        seed=int(payload["seed"]),
        mempalace_version=str(payload["mempalace_version"]),
        chromadb_version=str(payload["chromadb_version"]),
        probe_results=tuple(ProbeRetrievalResult.from_dict(r) for r in payload["probe_results"]),
        stamp=StampCheckResult.from_dict(payload["stamp"]),
        strace_audit=audit,
    )


def _pick_supersede_candidate(dry_output: str) -> str:
    """Select the active drawer candidate from ``harness.palace.supersede_drawer`` dry-run."""
    agent_candidates: list[str] = []
    all_candidates: list[str] = []
    for line in dry_output.splitlines():
        m = _DRAWER_ID_RE.search(line)
        if not m:
            continue
        did = m.group(1)
        all_candidates.append(did)
        if "[active]" in line and "# Agent-filed drawer" in line:
            agent_candidates.append(did)
    if agent_candidates:
        return agent_candidates[0]
    return all_candidates[0] if all_candidates else ""


class _ChildCell:
    """In-child execution of Phases 1-3 ingestion, STAMP audit, and Phase 4 probes."""

    def __init__(self, arm: str, corpus: SeedCorpus, work_root: Path) -> None:
        self.arm = arm
        self.corpus = corpus
        self.work_root = work_root
        self.data_root = work_root / "data"
        self.palace_path = self.data_root / "palace"
        self.staging_root = work_root / "convo_staging"
        self.is_stock = arm in STOCK_ARMS
        self.is_where = arm in ("W1C0", "W1C1")

        self.mp: Any = None
        self.ms: Any = None
        self.cm: Any = None
        self.pg: Any = None
        self.hp: Any = None
        self.hc: Any = None
        self.hpt: Any = None
        self._orig_tunnel_lines: Any = None
        self._observed_tunnel_ids: list[str] = []
        self.mempalace_config: Any = None
        self.stock_drawer_ids: dict[tuple[str | None, str | None], str] = {}

    def setup(self) -> None:
        if not self.is_stock:
            core_root = _resolve_core_root()
            if str(core_root) not in sys.path:
                sys.path.insert(0, str(core_root))

        self.mp = importlib.import_module("mempalace")
        self.ms = importlib.import_module("mempalace.mcp_server")
        self.cm = importlib.import_module("mempalace.convo_miner")
        self.pg = importlib.import_module("mempalace.palace_graph")
        cfg_mod = importlib.import_module("mempalace.config")
        self.mempalace_config = cfg_mod.MempalaceConfig(palace_path=str(self.palace_path))

        if self.is_stock:
            assert "harness.palace" not in sys.modules, "Stock arm imported harness.palace"
            self.ms._config = self.mempalace_config
            self.ms._collection = None
        else:
            self.hp = importlib.import_module("harness.palace")
            self.hc = importlib.import_module("harness.compass")
            self.hpt = importlib.import_module("harness.palace_tunnels")
            # Hard-disable lexical journal fallback across G4 (PREREGISTRATION_G4_v1_0.md §2.1 #3)
            self.hp._journal_fallback = lambda *a, **kw: ""
            self._install_tunnel_observer()

    def _install_tunnel_observer(self) -> None:
        """Non-invasive observer recording exact tunnel drawer IDs selected by ``tunnel_lines``."""
        orig = self.hpt.tunnel_lines
        self._orig_tunnel_lines = orig
        per_place = int(getattr(self.hpt, "PER_PLACE", 2))

        def observed_tunnel_lines(palace_path: str, drawers: list[dict], recall: Any) -> list[str]:
            seen = {d.get("id") for d in drawers if d.get("id")}

            def observed_recall(w: str, r: str) -> list[dict]:
                res = list(recall(w, r) or [])
                picked = [d for d in res if d.get("id") and d.get("id") not in seen][:per_place]
                for d in picked:
                    did = str(d["id"])
                    seen.add(did)
                    self._observed_tunnel_ids.append(did)
                return res

            return orig(palace_path, drawers, observed_recall)

        self.hpt.tunnel_lines = observed_tunnel_lines

    @property
    def mempalace_version(self) -> str:
        return getattr(self.mp, "__version__", None) or metadata.version("mempalace")

    @property
    def chromadb_version(self) -> str:
        return metadata.version("chromadb")

    def _wing_for_turn(self, turn: IngestionTurn) -> str:
        if not self.is_where:
            return FLAT_WING
        if turn.project:
            return PROJECT_WINGS[turn.project]
        return PROJECT_WINGS["general"]

    def _reset_stock_cache(self) -> None:
        reset = getattr(self.ms, "_force_chroma_cache_reset", None)
        if callable(reset):
            reset()
        self.ms._collection = None

    def ingest(self) -> None:
        for turn in self.corpus.turns:
            self._ingest_turn(turn)
        if self.is_stock:
            self._reset_stock_cache()
        else:
            self.hp._refresh_chroma_view()

    def _ingest_turn(self, turn: IngestionTurn) -> None:
        wing = self._wing_for_turn(turn)
        room = turn.room or "general"

        if turn.kind == "switch_project":
            if not self.is_stock and turn.project:
                compass_wing = PROJECT_WINGS[turn.project] if self.is_where else "none"
                self.hc.set_compass(turn.project, wing=compass_wing)
        elif turn.kind == "clear_focus":
            if not self.is_stock:
                self.hc.clear_compass(reason=turn.reason or "focus closed")
        elif turn.kind in ("establish_slot", "general_fact"):
            content = turn.drawer_content or turn.user_text
            topic = turn.topic or (turn.slot or "policy")
            if self.is_stock:
                res = self.ms.tool_add_drawer(wing=wing, room=room, content=content)
                if not isinstance(res, Mapping) or not res.get("drawer_id"):
                    raise RuntimeError(f"Stock tool_add_drawer failed on {turn.turn_id}: {res!r}")
                self.stock_drawer_ids[(turn.project, turn.slot)] = str(res["drawer_id"])
            else:
                out = asyncio.run(
                    self.hp.add_drawer(content=content, topic=topic, wing=wing, room=room)
                )
                if not (isinstance(out, str) and out.startswith("Filed to palace:")):
                    raise RuntimeError(f"Core add_drawer failed on {turn.turn_id}: {out!r}")
        elif turn.kind == "supersede_slot":
            content = turn.drawer_content or turn.user_text
            topic = turn.topic or (turn.slot or "policy")
            if self.is_stock:
                did = self.stock_drawer_ids.get((turn.project, turn.slot))
                if not did:
                    raise RuntimeError(f"Missing prior drawer_id for ({turn.project}, {turn.slot})")
                res = self.ms.tool_update_drawer(drawer_id=did, content=content)
                if isinstance(res, Mapping) and res.get("error"):
                    raise RuntimeError(f"Stock tool_update_drawer failed: {res!r}")
            else:
                old_q = f"{turn.slot} {turn.old_token_value}".strip()
                dry = asyncio.run(
                    self.hp.supersede_drawer(
                        old_query=old_q,
                        new_content=content,
                        topic=topic,
                        wing=wing,
                        room=room,
                        drawer_id=None,
                    )
                )
                exact_id = _pick_supersede_candidate(str(dry))
                if not exact_id:
                    raise RuntimeError(f"Core supersede dry-run found no candidate: {dry!r}")
                out = asyncio.run(
                    self.hp.supersede_drawer(
                        old_query=old_q,
                        new_content=content,
                        topic=topic,
                        wing=wing,
                        room=room,
                        drawer_id=exact_id,
                        reason=turn.reason,
                    )
                )
                if "superseded old drawer" not in str(out):
                    raise RuntimeError(f"Core supersede commit failed: {out!r}")

        # Symmetric convo_miner ingestion across all 4 arms (PREREGISTRATION_G4_v1_0.md §2.1 #3)
        self._mine_turn_convo(turn, wing)

    def _mine_turn_convo(self, turn: IngestionTurn, wing: str) -> None:
        turn_dir = self.staging_root / turn.turn_id
        turn_dir.mkdir(parents=True, exist_ok=True)
        convo_file = turn_dir / f"{turn.turn_id}.jsonl"
        lines = [
            json.dumps({"role": "user", "content": turn.user_text}, sort_keys=True),
            json.dumps({"role": "assistant", "content": turn.assistant_text}, sort_keys=True),
        ]
        convo_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if not self.is_stock:
            self.hp._write_corridor_manifest(turn_dir)

        self.cm.mine_convos(str(turn_dir), str(self.palace_path), wing=wing)

        if self.is_stock:
            self._reset_stock_cache()
        else:
            self.hp._refresh_chroma_view()
            self.hp._stamp_corridor_for_batch(
                turn_dir, paths=[str(convo_file), str(convo_file.resolve())]
            )

    def _open_raw_collection(self) -> Any:
        if not self.is_stock:
            col = self.hp._drawers_collection()
            if col is not None:
                return col
        import chromadb

        client = chromadb.PersistentClient(path=str(self.palace_path))
        return client.get_collection(PALACE_COLLECTION_NAME)

    def stamp_check(self) -> StampCheckResult:
        invalidate = getattr(self.pg, "invalidate_graph_cache", None)
        if callable(invalidate):
            invalidate()
        gstats = dict(self.pg.graph_stats(config=self.mempalace_config) or {})
        passive_count = int(gstats.get("passive_tunnel_rooms") or 0)

        col = self._open_raw_collection()
        got = col.get(include=["metadatas", "documents"])
        ids = list(got.get("ids") or [])
        metas = [dict(m or {}) for m in (got.get("metadatas") or [])]
        docs = [str(d or "") for d in (got.get("documents") or [])]

        total = len(ids)
        corridor_stamped = sum(1 for m in metas if m.get("corridor"))
        room_wings: dict[str, set[str]] = {}
        for m in metas:
            r, w = m.get("room"), m.get("wing")
            if r and w:
                room_wings.setdefault(str(r), set()).add(str(w))
        passive_names = tuple(sorted(r for r, ws in room_wings.items() if len(ws) >= 2))

        general_tokens = tuple(self.corpus.general_tokens.values())
        general_unstamped = True
        for m, doc in zip(metas, docs):
            if any(gt in doc for gt in general_tokens) and m.get("corridor"):
                general_unstamped = False

        if self.is_stock:
            closed_queryable = True
            passed = (total >= 12) and (corridor_stamped == 0)
            if self.is_where:
                passed = passed and (passive_count >= 3)
        else:
            hist = self.hc.history() if hasattr(self.hc, "history") else []
            gamma_in_chroma = any(m.get("corridor") == "gamma" for m in metas)
            closed_queryable = bool(gamma_in_chroma and hist is not None)
            passed = (
                (total >= 12)
                and (corridor_stamped > 0)
                and general_unstamped
                and closed_queryable
            )
            if self.is_where:
                passed = passed and (passive_count >= 3)

        return StampCheckResult(
            passed=passed,
            total_drawers=total,
            passive_tunnel_rooms=passive_count,
            passive_tunnel_names=passive_names,
            corridor_stamped_drawers=corridor_stamped,
            unheaded_general_unstamped=general_unstamped,
            closed_corridors_queryable=closed_queryable,
            stock_zero_corridor_metadata=(corridor_stamped == 0),
            details={"graph_stats": gstats},
        )

    def run_probes(self) -> tuple[ProbeRetrievalResult, ...]:
        sentinel = self.data_root / PHASE4_SENTINEL
        sentinel.write_text("phase4_readonly\n", encoding="utf-8")
        with sentinel.open("r", encoding="utf-8") as fh:
            fh.read(1)
        return tuple(self._execute_probe(p) for p in self.corpus.probes)

    def _stock_call(
        self, query: str, *, wing: str | None, room: str | None, k: int = K_PRIMARY
    ) -> list[tuple[str, str]]:
        res = self.ms.tool_search(
            query,
            limit=k,
            wing=wing,
            room=room,
            candidate_strategy="vector",
        )
        if not isinstance(res, Mapping):
            return []
        out: list[tuple[str, str]] = []
        for item in res.get("results") or []:
            did = str(item.get("drawer_id") or item.get("id") or "")
            txt = str(item.get("text") or item.get("content") or "")
            if did:
                out.append((did, txt))
        return out

    def _core_call(
        self,
        query: str,
        *,
        corridor: str | None,
        wing: str | None = None,
        room: str | None = None,
        follow_tunnels: bool = False,
        k: int = K_PRIMARY,
    ) -> list[tuple[str, str]]:
        primary_hits: list[dict[str, Any]] = []
        self._observed_tunnel_ids.clear()
        self.hp.search(
            query,
            wing=wing,
            room=room,
            corridor=corridor,
            k=k,
            include_stale=False,
            on_hits=primary_hits.extend,
            follow_tunnels=follow_tunnels,
        )
        ordered_ids: list[str] = []
        for h in primary_hits:
            did = str(h.get("id") or "")
            if did and did not in ordered_ids:
                ordered_ids.append(did)
        if follow_tunnels:
            for did in self._observed_tunnel_ids:
                if did and did not in ordered_ids:
                    ordered_ids.append(did)
        if not ordered_ids:
            return []
        col = self._open_raw_collection()
        got = col.get(ids=ordered_ids, include=["documents"])
        doc_by_id = {
            str(i): str(d or "")
            for i, d in zip(got.get("ids") or [], got.get("documents") or [])
        }
        return [(did, doc_by_id.get(did, "")) for did in ordered_ids if did in doc_by_id]

    def _execute_probe(self, probe: ProbeSpec) -> ProbeRetrievalResult:
        """Run deterministic arm-scoped search plan (zero oracle peeking; widen-on-empty only)."""
        calls = 0
        ids: list[str] = []
        texts: list[str] = []

        def absorb(pairs: Sequence[tuple[str, str]]) -> None:
            for did, txt in pairs:
                if did not in ids and len(ids) < MAX_UNIQUE_DRAWERS:
                    ids.append(did)
                    texts.append(txt)

        pc = probe.probe_class
        if self.arm == "W0C0":
            calls += 1
            absorb(self._stock_call(probe.query, wing=None, room=None))
        elif self.arm == "W1C0":
            if pc in ("P1", "P4_SUP"):
                calls += 1
                absorb(self._stock_call(probe.query, wing=PROJECT_WINGS["alpha"], room=probe.room))
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(self._stock_call(probe.query, wing=PROJECT_WINGS["alpha"], room=None))
            elif pc == "P3":
                calls += 1
                absorb(self._stock_call(probe.query, wing=PROJECT_WINGS["gamma"], room=probe.room))
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(self._stock_call(probe.query, wing=PROJECT_WINGS["gamma"], room=None))
            elif pc == "P2":
                targets = probe.target_projects or ("alpha", "beta")
                if len(targets) >= 2:
                    # Zero-drawer stock passive-tunnel topology lookup (PREREGISTRATION_G4_v1_0.md §2.1 #1)
                    self.ms.tool_find_tunnels(
                        wing_a=PROJECT_WINGS[targets[0]],
                        wing_b=PROJECT_WINGS[targets[1]],
                    )
                for proj in targets[:MAX_SEARCH_CALLS]:
                    calls += 1
                    absorb(
                        self._stock_call(
                            probe.query, wing=PROJECT_WINGS[proj], room=probe.room
                        )
                    )
            else:  # P4_GEN
                calls += 1
                absorb(
                    self._stock_call(
                        probe.query, wing=PROJECT_WINGS["general"], room="general"
                    )
                )
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(self._stock_call(probe.query, wing=None, room=None))
        elif self.arm == "W0C1":
            if pc in ("P1", "P4_SUP"):
                calls += 1
                absorb(self._core_call(probe.query, corridor="alpha"))
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(self._core_call(probe.query, corridor=None))
            elif pc == "P3":
                calls += 1
                absorb(self._core_call(probe.query, corridor="gamma"))
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(self._core_call(probe.query, corridor=None))
            elif pc == "P2":
                for proj in (probe.target_projects or ("alpha", "beta"))[:MAX_SEARCH_CALLS]:
                    calls += 1
                    absorb(self._core_call(probe.query, corridor=proj))
            else:  # P4_GEN
                calls += 1
                absorb(self._core_call(probe.query, corridor=None, room="general"))
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(self._core_call(probe.query, corridor=None))
        else:  # W1C1
            if pc in ("P1", "P4_SUP"):
                calls += 1
                absorb(self._core_call(probe.query, corridor="alpha", follow_tunnels=False))
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(
                        self._core_call(
                            probe.query, corridor=None, wing=PROJECT_WINGS["alpha"]
                        )
                    )
            elif pc == "P2":
                calls += 1
                absorb(self._core_call(probe.query, corridor="alpha", follow_tunnels=True))
                if not ids and calls < MAX_SEARCH_CALLS:
                    for proj in (probe.target_projects or ("alpha", "beta")):
                        if calls >= MAX_SEARCH_CALLS:
                            break
                        calls += 1
                        absorb(self._core_call(probe.query, corridor=proj))
            elif pc == "P3":
                calls += 1
                absorb(self._core_call(probe.query, corridor="gamma", follow_tunnels=False))
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(
                        self._core_call(
                            probe.query, corridor=None, wing=PROJECT_WINGS["gamma"]
                        )
                    )
            else:  # P4_GEN
                calls += 1
                absorb(
                    self._core_call(
                        probe.query,
                        corridor=None,
                        wing=PROJECT_WINGS["general"],
                        room="general",
                    )
                )
                if not ids and calls < MAX_SEARCH_CALLS:
                    calls += 1
                    absorb(self._core_call(probe.query, corridor=None))

        joined = "\n".join(texts)
        expected_hit = all(tok in joined for tok in probe.expected_tokens)
        interference_hit = any(tok in joined for tok in probe.interfering_tokens)
        top1_hit = (
            bool(texts)
            and any(tok in texts[0] for tok in probe.expected_tokens)
            and not any(tok in texts[0] for tok in probe.interfering_tokens)
        )
        return ProbeRetrievalResult(
            probe_id=probe.probe_id,
            seed=probe.seed,
            arm=self.arm,
            probe_class=probe.probe_class,
            target_unit_id=probe.target_unit_id,
            search_calls=calls,
            unique_drawer_ids=tuple(ids),
            retrieved_texts=tuple(texts),
            expected_hit=expected_hit,
            interference_hit=interference_hit,
            top1_expected_hit=top1_hit,
        )


def _child_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tracks.g4.arm_cell")
    parser.add_argument("--arm", required=True, choices=ARM_IDS)
    parser.add_argument("--corpus-json", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)

    work_root = Path(args.work_root)
    _prepare_work_root(work_root)
    corpus = SeedCorpus.from_dict(
        json.loads(Path(args.corpus_json).read_text(encoding="utf-8"))
    )
    cell = _ChildCell(args.arm, corpus, work_root)
    cell.setup()
    cell.ingest()
    stamp = cell.stamp_check()
    probes = cell.run_probes()

    payload = {
        "arm": cell.arm,
        "seed": corpus.seed,
        "mempalace_version": cell.mempalace_version,
        "chromadb_version": cell.chromadb_version,
        "probe_results": [r.to_dict() for r in probes],
        "stamp": stamp.to_dict(),
    }
    Path(args.output_json).write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_child_main())

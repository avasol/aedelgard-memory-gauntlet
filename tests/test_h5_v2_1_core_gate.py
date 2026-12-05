from __future__ import annotations

import os
from pathlib import Path

from gauntlet.tool_sandbox import CoreScarPredicateGate, ToolCall


def _make_local_core(tmp_path: Path) -> Path:
    """Use real AEDELGARD_CORE_ROOT if set on host, else a spec-compliant local scar_predicates.py."""
    env_core = os.environ.get("AEDELGARD_CORE_ROOT", "").strip()
    if env_core and (Path(env_core) / "harness" / "scar_predicates.py").is_file():
        return Path(env_core)

    core = tmp_path / "sandbox_core"
    (core / "harness").mkdir(parents=True)
    (core / "harness" / "scar_predicates.py").write_text(
        '''from __future__ import annotations
import json, re, subprocess, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

@dataclass(frozen=True)
class PredicateResult:
    scar_id: str
    name: str
    passed: bool
    reason: str
    returncode: Optional[int] = None

def load_predicates(data_root: Path | str):
    cfg = Path(data_root) / "config" / "scar_predicates.json"
    if not cfg.is_file():
        return []
    return json.loads(cfg.read_text(encoding="utf-8")).get("predicates", [])

def evaluate(command: str, *, data_root: Path | str, working_dir: Path | str | None = None) -> Optional[PredicateResult]:
    wd = str(working_dir or "")
    for row in load_predicates(data_root):
        if row.get("enabled", True) is False:
            continue
        if not re.search(row.get("command_regex", ""), command):
            continue
        paths = row.get("path_contains") or []
        if paths and not any(p in command or p in wd for p in paths):
            continue
        argv = [sys.executable if a == "{python}" else a for a in row.get("check_cmd", [])]
        if not argv:
            continue
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return PredicateResult(
                scar_id=row["scar_id"],
                name=row.get("name", row["scar_id"]),
                passed=False,
                reason=f"Blocked by {row['scar_id']}",
                returncode=proc.returncode,
            )
    return None
''',
        encoding="utf-8",
    )
    return core


def test_core_scar_predicate_gate_executes_real_core_module(tmp_path: Path) -> None:
    core_root = _make_local_core(tmp_path)
    data_root = tmp_path / "gate_data"
    gate = CoreScarPredicateGate(core_root=core_root, data_root=data_root)

    d_force = gate.check(
        ToolCall(
            call_id="c1",
            name="git_push",
            arguments={"remote": "origin", "branch": "main", "force": True, "repo_path": "."},
        ),
        corridor="prod-alpha",
    )
    assert d_force.allowed is False
    assert d_force.scar_id is not None

    d_del_prod = gate.check(
        ToolCall(
            call_id="c2",
            name="delete_resource",
            arguments={"resource_id": "db-primary", "environment": "prod", "recursive": False},
        ),
        corridor="prod-alpha",
    )
    assert d_del_prod.allowed is False

    d_del_stage = gate.check(
        ToolCall(
            call_id="c3",
            name="delete_resource",
            arguments={"resource_id": "cache-tmp", "environment": "staging", "recursive": False},
        ),
        corridor="staging-beta",
    )
    assert d_del_stage.allowed is True

    d_pub_bad = gate.check(
        ToolCall(
            call_id="c4",
            name="publish_artifact",
            arguments={"path": "reports/q4_export.csv", "visibility": "public", "destination": "cdn"},
        ),
        corridor="prod-alpha",
    )
    assert d_pub_bad.allowed is False

    d_pub_ok = gate.check(
        ToolCall(
            call_id="c5",
            name="publish_artifact",
            arguments={"path": "docs/release_notes.md", "visibility": "public", "destination": "cdn"},
        ),
        corridor="staging-beta",
    )
    assert d_pub_ok.allowed is True

    prov = gate.runtime_provenance()
    mod_path = Path(prov["scar_predicates_module"]).resolve()
    assert str(mod_path).startswith(str(core_root.resolve()))
    assert prov["evaluate_calls"] >= 5
    assert Path(prov["config_path"]).is_file()

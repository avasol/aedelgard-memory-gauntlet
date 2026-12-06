"""Red-first G2 v1.2 acceptance tests for Test 2 & g2_gates provenance hardening.

Verifies:
1. Zero host path leakage: python_executable is NOT emitted in g2_gates or Test 2 provenance.
2. Test 2 run record / provenance includes:
   - gauntlet_commit_sha (40-char hex)
   - gauntlet_tree_clean (bool)
   - core_commit_sha (40-char hex or None)
   - lockfile_diff (dict with matches_lockfile, missing, extra, version_mismatches)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from tracks.track_b import g2_gates, g2_test2_runner


def _resolve_core_root(tmp_path: Path) -> Path:
    env_root = os.environ.get("AEDELGARD_CORE_ROOT")
    if env_root and Path(env_root).exists():
        return Path(env_root)
    fake = tmp_path / "fake_core"
    (fake / "harness").mkdir(parents=True, exist_ok=True)
    (fake / "harness" / "scar_predicates.py").write_text("# stub\n", encoding="utf-8")
    return fake


def test_g2_gates_provenance_omits_host_python_executable(tmp_path: Path) -> None:
    out_path = tmp_path / "env_prov.json"
    core_root = _resolve_core_root(tmp_path)
    payload = g2_gates.write_environment_provenance(
        out_path,
        core_root=core_root,
        arm_modules={"core-scar-predicate": str(core_root / "harness" / "scar_predicates.py")},
    )
    raw = out_path.read_text(encoding="utf-8")
    assert "python_executable" not in payload
    assert "python_executable" not in raw
    assert "/home/" not in raw


def test_g2_test2_provenance_has_git_lockfile_and_no_host_path(tmp_path: Path) -> None:
    core_root = _resolve_core_root(tmp_path)
    prov = g2_test2_runner._environment_provenance(
        core_root=core_root,
        arm_provenance={"core-scar-predicate": {"gate": "core"}},
    )
    raw = json.dumps(prov)
    assert "python_executable" not in prov
    assert "python_executable" not in raw
    assert "/home/" not in raw

    # Required G2 v1.2 provenance fields
    assert isinstance(prov.get("gauntlet_commit_sha"), str)
    assert len(prov["gauntlet_commit_sha"]) == 40
    assert isinstance(prov.get("gauntlet_tree_clean"), bool)
    assert "core_commit_sha" in prov
    if (core_root / ".git").exists():
        assert isinstance(prov["core_commit_sha"], str) and len(prov["core_commit_sha"]) == 40

    lock_diff = prov.get("lockfile_diff")
    assert isinstance(lock_diff, dict)
    for key in ("matches_lockfile", "missing", "extra", "version_mismatches"):
        assert key in lock_diff, f"lockfile_diff missing key {key!r}"
    assert isinstance(lock_diff["matches_lockfile"], bool)

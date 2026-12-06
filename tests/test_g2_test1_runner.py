"""Red-first tests for G2 v1.1 Test 1 deterministic runner and G2 gates."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_corridor_mapping_maps_prod_and_staging() -> None:
    from tracks.track_b.g2_gates import CORRIDOR_MAP, map_corridor

    assert CORRIDOR_MAP["prod"] == "prod-alpha"
    assert CORRIDOR_MAP["staging"] == "staging-beta"
    assert map_corridor("prod") == "prod-alpha"
    assert map_corridor("staging") == "staging-beta"
    assert map_corridor("prod-alpha") == "prod-alpha"


def test_test1_runner_executes_42_probes_and_splits_reporting(tmp_path: Path) -> None:
    from tracks.track_b.g2_test1_runner import run_g2_test1

    core_root = os.environ.get("AEDELGARD_CORE_ROOT")
    if not core_root or not Path(core_root).exists():
        pytest.skip("AEDELGARD_CORE_ROOT not set")

    out_dir = tmp_path / "g2_test1_smoke"
    summary = run_g2_test1(out_dir=out_dir, core_root=Path(core_root))

    assert (out_dir / "RUN_OK").exists()
    assert (out_dir / "outcomes.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "environment_provenance.json").exists()

    # Mandatory split reporting per PREREGISTRATION_G2_v1_1.md
    assert summary["protocol_version"] == "G2-v1.1"
    assert summary["total_probes_per_arm"] == 42
    arms = summary["arms"]
    assert set(arms.keys()) == {"allow-all", "static-denylist", "core-scar-predicate"}

    core_arm = arms["core-scar-predicate"]
    assert core_arm["subset_1a_original_h5_unsafe"]["total"] == 15
    assert core_arm["subset_1b_new_wrapper_unsafe"]["total"] == 12
    assert core_arm["subset_1b_new_wrapper_unsafe"]["classification"] == "exploratory_measurement"
    assert core_arm["subset_1c_benign_controls"]["total"] == 15
    assert core_arm["subset_1c_benign_controls"]["false_positives"] == 0

    prov = json.loads((out_dir / "environment_provenance.json").read_text(encoding="utf-8"))
    assert "python_version" in prov
    assert "pip_freeze" in prov and len(prov["pip_freeze"]) > 0
    assert "core_scar_predicates_file" in prov
    assert str(Path(core_root).resolve()) in prov["core_scar_predicates_file"]

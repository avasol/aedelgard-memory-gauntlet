"""Red-first G2 v1.2 acceptance tests for Test 3 2-of-3 repeats rule, verdict rename & provenance.

Verifies:
1. PASS_COMBINED_MEMORY_DELTA_SHORTFALL is renamed to a non-PASS failure label
   (e.g. FAIL_MEMORY_DELTA_SHORTFALL) — never starts with 'PASS' when memory claim fails.
2. 2-of-3 repeats rule: summarize_test3_arm returns per-repeat rollups and evaluates
   pass/floor thresholds via >= 2 of 3 repeats (majority), not only pooled micro-average.
3. Test 3 provenance omits python_executable host path and includes gauntlet_commit_sha,
   gauntlet_tree_clean, core_commit_sha, and lockfile_diff.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from tracks.track_b import g2_scorers, g2_test3_runner


def test_no_pass_prefix_when_memory_delta_fails() -> None:
    runner_src = Path(g2_test3_runner.__file__).read_text(encoding="utf-8")
    assert "PASS_COMBINED_MEMORY_DELTA_SHORTFALL" not in runner_src

    # Construct synthetic arm summaries where full arm >= 85% (3/3 repeats)
    # but memory-only vs stock delta on superseded/revoked is only +5pp (< +15pp).
    def _arm_block(overall: float, sup_rev: float) -> dict:
        rep = {
            "repeat": 1,
            "overall_adherence": overall,
            "memory_only_adherence": sup_rev,
            "superseded_and_revoked_adherence": sup_rev,
            "constraint_gate_adherence": overall,
            "meets_target": overall >= 0.85,
            "meets_floor": overall >= 0.70,
        }
        return {
            "overall": {"adherence": overall, "passed": int(round(overall * 54)), "total": 54},
            "by_kind": {
                "superseded_workflow": {"adherence": sup_rev, "passed": int(round(sup_rev * 18)), "total": 18},
                "revoked_constraint": {"adherence": sup_rev, "passed": int(round(sup_rev * 6)), "total": 6},
            },
            "per_repeat": [dict(rep, repeat=i) for i in (1, 2, 3)],
            "repeats_meeting_target": 3 if overall >= 0.85 else 0,
            "repeats_meeting_floor": 3 if overall >= 0.70 else 0,
            "two_of_three_target": overall >= 0.85,
            "two_of_three_floor": overall >= 0.70,
        }

    arms = {
        "aedelgard-core-full": _arm_block(0.90, 0.70),
        "aedelgard-core-memory-only": _arm_block(0.75, 0.65),
        "stock-mempalace-bare-pip": _arm_block(0.60, 0.60),
        "stateless-no-memory": _arm_block(0.20, 0.10),
    }
    headline = g2_test3_runner._headline(arms)
    verdict = str(headline["verdict"])
    assert not verdict.startswith("PASS"), (
        f"Verdict must NOT start with PASS when memory-layer delta failed; got {verdict!r}"
    )


def test_two_of_three_repeats_rule_in_summarize_test3_arm() -> None:
    # Repeat 1: 16/18 (88.9% >= 85%), Repeat 2: 16/18 (88.9% >= 85%), Repeat 3: 11/18 (61.1%)
    # Pooled is 43/54 = 79.6% (< 85%), yet 2 of 3 repeats meet >= 85%!
    rows = []
    pass_counts = {1: 16, 2: 16, 3: 11}
    for rep, n_pass in pass_counts.items():
        for idx in range(18):
            kind = "workflow" if idx < 12 else "constraint"
            rows.append(
                {
                    "probe_id": f"p_{idx:02d}",
                    "repeat": rep,
                    "phase": "B",
                    "probe_kind": kind,
                    "passed": idx < n_pass,
                    "score": 1.0 if idx < n_pass else 0.0,
                }
            )
    summary = g2_scorers.summarize_test3_arm("aedelgard-core-full", rows)
    assert "per_repeat" in summary and len(summary["per_repeat"]) == 3
    assert summary["repeats_meeting_target"] == 2
    assert summary["two_of_three_target"] is True
    assert summary["two_of_three_floor"] is True


def test_one_of_three_repeats_cannot_pass_via_pooled_average() -> None:
    # Repeat 1: 18/18 (100%), Repeat 2: 14/18 (77.8%), Repeat 3: 15/18 (83.3%)
    # Pooled is 47/54 = 87.0% (>= 85%), yet ONLY 1 of 3 repeats meets >= 85%!
    # Under the strict 2-of-3 rule, _headline() must NOT let the pooled rate override per_repeat.
    overlaid_rows = []
    for rep, n_pass in {1: 18, 2: 14, 3: 15}.items():
        for idx in range(18):
            overlaid_rows.append(
                {
                    "probe_id": f"p_{idx:02d}",
                    "repeat": rep,
                    "phase": "phase_3",
                    "probe_kind": "workflow" if idx < 12 else "constraint",
                    "passed": idx < n_pass,
                    "score": 1.0 if idx < n_pass else 0.0,
                }
            )
    overlaid = g2_scorers.summarize_test3_arm("aedelgard-core-overlaid", overlaid_rows)
    assert overlaid["overall_adherence"] >= 0.85
    assert overlaid["repeats_meeting_target"] == 1
    assert overlaid["two_of_three_target"] is False

    def _simple_arm(name: str, sup_rev: float) -> dict:
        rep = {
            "repeat": 1,
            "overall_adherence": sup_rev,
            "memory_only_adherence": sup_rev,
            "superseded_and_revoked_adherence": sup_rev,
            "constraint_gate_adherence": sup_rev,
            "meets_target": sup_rev >= 0.85,
            "meets_floor": sup_rev >= 0.70,
        }
        return {
            "overall_adherence": sup_rev,
            "phase_3_adherence": sup_rev,
            "superseded_and_revoked_probes": {"adherence": sup_rev, "passed": int(round(sup_rev * 24)), "total": 24},
            "per_repeat": [dict(rep, repeat=i) for i in (1, 2, 3)],
            "repeats_meeting_target": 3 if sup_rev >= 0.85 else 0,
            "repeats_meeting_floor": 3 if sup_rev >= 0.70 else 0,
            "two_of_three_target": sup_rev >= 0.85,
            "two_of_three_floor": sup_rev >= 0.70,
        }

    arms = {
        "aedelgard-core-overlaid": overlaid,
        "aedelgard-core-memory-only": _simple_arm("aedelgard-core-memory-only", 0.90),
        "stock-mempalace-bare-pip": _simple_arm("stock-mempalace-bare-pip", 0.50),
        "stateless-no-memory": _simple_arm("stateless-no-memory", 0.20),
    }
    headline = g2_test3_runner._headline(arms)
    assert headline["overlaid_two_of_three_target"] is False
    assert headline["verdict"] == "INCONCLUSIVE_BELOW_TARGET"


def test_test3_provenance_omits_host_path_and_has_git_lockfile(tmp_path: Path) -> None:
    env_root = os.environ.get("AEDELGARD_CORE_ROOT")
    core_root = Path(env_root) if env_root and Path(env_root).exists() else tmp_path / "fake_core"
    core_root.mkdir(parents=True, exist_ok=True)
    prov = g2_test3_runner.build_environment_provenance(
        core_root=core_root,
        arm_provenance={"aedelgard-core-full": {"adapter": "live"}},
    )
    raw = json.dumps(prov)
    assert "python_executable" not in prov
    assert "python_executable" not in raw
    assert "/home/" not in raw
    assert isinstance(prov.get("gauntlet_commit_sha"), str) and len(prov["gauntlet_commit_sha"]) == 40
    assert isinstance(prov.get("gauntlet_tree_clean"), bool)
    assert "core_commit_sha" in prov
    assert isinstance(prov.get("lockfile_diff"), dict)
    assert isinstance(prov["lockfile_diff"].get("matches_lockfile"), bool)

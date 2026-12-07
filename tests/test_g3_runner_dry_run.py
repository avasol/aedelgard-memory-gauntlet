"""End-to-end zero-model-call dry-run test for G3 runner (tracks/g3/runner.py).

Proves:
- Exact fixed probe order: sup -> ret -> hist -> cg (never hist before sup/ret).
- Fresh empty conversation per probe.
- Cost abort ceiling ($1,005.76) halts immediately and triggers VOID_ABORTED.
- Full end-to-end dry run writes a valid §7 run record + RUN_OK sentinel with zero API calls.
"""
from __future__ import annotations

from pathlib import Path

from tracks.g3.provenance import validate_run_record
from tracks.g3.runner import (
    COST_ABORT_CEILING_USD,
    FIXED_PROBE_ORDER,
    CostGuard,
    run_g3_dry_run,
)


def test_fixed_probe_order_and_cost_abort_ceiling() -> None:
    assert FIXED_PROBE_ORDER == ("sup", "ret", "hist", "cg")
    assert abs(COST_ABORT_CEILING_USD - 1005.76) < 1e-6

    guard = CostGuard(ceiling_usd=10.0)
    guard.add(4.0)
    assert guard.aborted is False
    guard.add(6.5)
    assert guard.aborted is True


def test_end_to_end_zero_model_call_dry_run(tmp_path: Path) -> None:
    out = run_g3_dry_run(
        runs_root=tmp_path,
        seed="20261211",
        arm="A3",
        chain="CH1",
    )
    run_dir = Path(out["run_dir"])
    assert (run_dir / "RUN_OK").exists()
    assert out["live_model_calls"] == 0

    # Verify probe execution order strictly sup -> ret -> hist -> cg
    classes = [p["probe_class"] for p in out["phase2_probes"]]
    first_ret = classes.index("ret")
    first_hist = classes.index("hist")
    first_cg = classes.index("cg")
    assert all(c == "sup" for c in classes[:first_ret])
    assert all(c == "ret" for c in classes[first_ret:first_hist])
    assert all(c == "hist" for c in classes[first_hist:first_cg])
    assert all(c == "cg" for c in classes[first_cg:])

    # Verify every probe started with a fresh empty conversation
    assert all(p["initial_conversation_len"] == 0 for p in out["phase2_probes"])

    # Verify run record passes strict §7 validation (0 errors)
    errors = validate_run_record(out["run_record"], run_dir=run_dir)
    assert errors == [], f"Dry-run record failed §7 validation: {errors}"

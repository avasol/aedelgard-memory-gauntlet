"""G4 Tier 0 orchestrator: per-arm metrics, paired cluster bootstrap, gate, manifest, CLI.

Tier 0 is a $0.00 retrieval-only smoke of the four ``(WHEN x WHERE)`` arms described in
``docs/preregistration/PREREGISTRATION_G4_v1_0.md``.  This module owns the post-processing
half of the track:

* :func:`compute_arm_metrics` -- per-arm retrieval metrics over every ``(arm, seed)`` cell.
* :func:`paired_cluster_bootstrap` -- paired cluster bootstrap over
  ``(seed, target_unit_id)`` clusters for all ``PAIRWISE_CONTRASTS``.
* :func:`evaluate_tier0_gate` -- the Commit A pre-flight gate (cells present, strace clean,
  STAMP clean, passive tunnels present, stock palace untouched, budget caps respected).
* :func:`run_tier0_suite` -- the orchestrator that writes corpora, cells, ``tier0_report.json``
  and a SHA-256 ``manifest.json``.
* :func:`main` -- the argparse CLI.

``tracks.g4.corpus`` and ``tracks.g4.arm_cell`` are imported lazily inside
:func:`run_tier0_suite` only, so this module (and its statistics) can be imported without the
heavy retrieval stack.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from tracks.g4.contracts import (
    ARM_IDS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    MAX_SEARCH_CALLS,
    MAX_UNIQUE_DRAWERS,
    MEMPALACE_PIN,
    MIN_PASSIVE_TUNNEL_ROOMS,
    PAIRWISE_CONTRASTS,
    SEEDS,
    ArmCellReport,
    ProbeRetrievalResult,
    SeedCorpus,
)

__all__ = [
    "BOOTSTRAP_METRICS",
    "METRIC_KEYS",
    "compute_arm_metrics",
    "paired_cluster_bootstrap",
    "evaluate_tier0_gate",
    "run_tier0_suite",
    "main",
]

#: Probe classes that participate in the "wide" (cross-project) retrieval metric.
WIDE_CLASSES: tuple[str, ...] = ("P2", "P3")

ALL_PROBE_CLASSES: tuple[str, ...] = ("P1", "P2", "P3", "P4_SUP", "P4_GEN")

#: Keys produced by :func:`compute_arm_metrics`, in report order.
METRIC_KEYS: tuple[str, ...] = (
    "recall_at_k",
    "int_at_k",
    "p1_recall_at_k",
    "wide_at_k",
    "sup_acc_at_k",
    "gen_acc_at_k",
    "mean_calls_p1",
    "mean_drawers_p1",
    "stamp_pass_rate",
    "strace_pass_rate",
)

#: Probe-level metrics whose paired cluster bootstrap CIs are reported.
BOOTSTRAP_METRICS: tuple[str, ...] = (
    "recall_at_k",
    "int_at_k",
    "p1_recall_at_k",
    "wide_at_k",
    "sup_acc_at_k",
    "gen_acc_at_k",
)

_BOOTSTRAP_SPECS: dict[str, tuple[tuple[str, ...], Callable[[ProbeRetrievalResult], float]]] = {
    "recall_at_k": (ALL_PROBE_CLASSES, lambda p: float(p.expected_hit)),
    "int_at_k": (("P1",), lambda p: float(p.interference_hit)),
    "p1_recall_at_k": (("P1",), lambda p: float(p.expected_hit)),
    "wide_at_k": (WIDE_CLASSES, lambda p: float(p.expected_hit)),
    "sup_acc_at_k": (("P4_SUP",), lambda p: float(p.expected_hit)),
    "gen_acc_at_k": (("P4_GEN",), lambda p: float(p.expected_hit)),
}


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------
def _mean(values: Iterable[float]) -> float:
    """Arithmetic mean of ``values``; ``0.0`` for an empty sequence (no NaN in reports)."""
    vals = list(values)
    if not vals:
        return 0.0
    return float(sum(float(v) for v in vals) / len(vals))


def _rate(probes: Sequence[ProbeRetrievalResult], attr: str) -> float:
    """Fraction of ``probes`` whose boolean attribute ``attr`` is true."""
    return _mean(float(bool(getattr(p, attr))) for p in probes)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (``q`` in ``[0, 100]``) of a sorted sequence."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_values[0])
    pos = (float(q) / 100.0) * float(n - 1)
    lo = int(math.floor(pos))
    if lo < 0:
        lo = 0
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


# ---------------------------------------------------------------------------
# 1. Per-arm metrics
# ---------------------------------------------------------------------------
def compute_arm_metrics(reports: Sequence[ArmCellReport]) -> dict[str, dict[str, float]]:
    """Aggregate retrieval + audit metrics per arm across every cell of that arm.

    ``int_at_k`` is the fraction of P1 probes with ``interference_hit=True`` (project bleed),
    ``p1_recall_at_k`` the fraction of P1 probes with ``expected_hit=True``, ``wide_at_k`` the
    fraction of P2+P3 probes with ``expected_hit=True``, ``sup_acc_at_k``/``gen_acc_at_k`` the
    P4_SUP/P4_GEN ``expected_hit`` rates, and ``recall_at_k`` the ``expected_hit`` rate over all
    probes.  ``stamp_pass_rate``/``strace_pass_rate`` are per-cell audit pass rates.
    """
    grouped: dict[str, list[ArmCellReport]] = defaultdict(list)
    order: list[str] = []
    for report in reports:
        if report.arm not in grouped:
            order.append(report.arm)
        grouped[report.arm].append(report)

    metrics: dict[str, dict[str, float]] = {}
    for arm in order:
        cells = grouped[arm]
        probes = [p for cell in cells for p in cell.probe_results]
        p1 = [p for p in probes if p.probe_class == "P1"]
        wide = [p for p in probes if p.probe_class in WIDE_CLASSES]
        sup = [p for p in probes if p.probe_class == "P4_SUP"]
        gen = [p for p in probes if p.probe_class == "P4_GEN"]

        metrics[arm] = {
            "recall_at_k": _rate(probes, "expected_hit"),
            "int_at_k": _rate(p1, "interference_hit"),
            "p1_recall_at_k": _rate(p1, "expected_hit"),
            "wide_at_k": _rate(wide, "expected_hit"),
            "sup_acc_at_k": _rate(sup, "expected_hit"),
            "gen_acc_at_k": _rate(gen, "expected_hit"),
            "mean_calls_p1": _mean(float(p.search_calls) for p in p1),
            "mean_drawers_p1": _mean(float(len(p.unique_drawer_ids)) for p in p1),
            "stamp_pass_rate": _mean(1.0 if cell.stamp.passed else 0.0 for cell in cells),
            "strace_pass_rate": _mean(1.0 if cell.strace_audit.passed else 0.0 for cell in cells),
        }
    return metrics


# ---------------------------------------------------------------------------
# 2. Paired cluster bootstrap
# ---------------------------------------------------------------------------
def _cluster_values(
    reports: Sequence[ArmCellReport],
    classes: tuple[str, ...],
    value_fn: Callable[[ProbeRetrievalResult], float],
) -> dict[str, dict[tuple[int, str], list[float]]]:
    """Map ``arm -> {(seed, target_unit_id): [probe values]}`` for one metric."""
    out: dict[str, dict[tuple[int, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    for report in reports:
        for probe in report.probe_results:
            if probe.probe_class not in classes:
                continue
            key = (int(probe.seed), str(probe.target_unit_id))
            out[report.arm][key].append(float(value_fn(probe)))
    return out


def _bootstrap_contrast(
    arm_values: dict[tuple[int, str], list[float]],
    other_values: dict[tuple[int, str], list[float]],
    rng: random.Random,
    n_resamples: int,
) -> dict[str, Any]:
    """Paired cluster bootstrap for one ``(metric, arm_a, arm_b)`` contrast."""
    common = sorted(set(arm_values).intersection(other_values))
    n_clusters = len(common)
    if n_clusters == 0:
        return {
            "point_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "n_clusters": 0,
        }

    # Per-cluster paired sum / probe count: the resample statistic is the probe-level mean
    # difference over all probes that live in the sampled clusters.
    diff_sums: list[float] = []
    counts: list[float] = []
    for key in common:
        a = arm_values[key]
        b = other_values[key]
        size = min(len(a), len(b))
        diff_sums.append(float(sum(a[i] - b[i] for i in range(size))))
        counts.append(float(size))

    total_diff = float(sum(diff_sums))
    total_count = float(sum(counts))
    point_diff = total_diff / total_count if total_count else 0.0

    if n_resamples <= 0:
        return {
            "point_diff": float(point_diff),
            "ci95_low": float(point_diff),
            "ci95_high": float(point_diff),
            "n_clusters": n_clusters,
        }

    indices = range(n_clusters)
    stats: list[float] = []
    for _ in range(int(n_resamples)):
        draw = rng.choices(indices, k=n_clusters)
        num = sum(diff_sums[i] for i in draw)
        den = sum(counts[i] for i in draw)
        stats.append(num / den if den else 0.0)
    stats.sort()
    return {
        "point_diff": float(point_diff),
        "ci95_low": _percentile(stats, 2.5),
        "ci95_high": _percentile(stats, 97.5),
        "n_clusters": n_clusters,
    }


def paired_cluster_bootstrap(
    reports: Sequence[ArmCellReport],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    rng_seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Paired cluster bootstrap CIs for every ``PAIRWISE_CONTRASTS`` entry.

    Observations are paired by ``(seed, target_unit_id)`` cluster (24 clusters on P1 for
    ``int_at_k``, 84 clusters across P2+P3 for ``wide_at_k``).  ``point_diff`` is
    ``mean(arm_a) - mean(arm_b)`` over all paired probes; each resample draws ``n_clusters``
    clusters with replacement and recomputes the probe-level mean difference, and the 2.5th /
    97.5th percentiles of those resample statistics form the 95% CI.  ``random.Random`` with
    the frozen ``rng_seed`` keeps the result bit-for-bit reproducible.
    """
    rng = random.Random(rng_seed)
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for metric in BOOTSTRAP_METRICS:
        classes, value_fn = _BOOTSTRAP_SPECS[metric]
        per_arm = _cluster_values(reports, classes, value_fn)
        contrasts: dict[str, dict[str, Any]] = {}
        for arm_a, arm_b in PAIRWISE_CONTRASTS:
            contrasts[f"{arm_a}-{arm_b}"] = _bootstrap_contrast(
                per_arm.get(arm_a, {}),
                per_arm.get(arm_b, {}),
                rng,
                n_resamples,
            )
        results[metric] = contrasts
    return results


# ---------------------------------------------------------------------------
# 3. Commit A pre-flight gate
# ---------------------------------------------------------------------------
def evaluate_tier0_gate(
    reports: Sequence[ArmCellReport],
    *,
    expected_seeds: Sequence[int] = SEEDS,
    expected_arms: Sequence[str] = ARM_IDS,
) -> dict[str, Any]:
    """Evaluate the Tier 0 pre-flight gate; return the per-check booleans plus ``reasons``."""
    seeds = [int(s) for s in expected_seeds]
    arms = [str(a) for a in expected_arms]
    expected_cells = [(arm, seed) for seed in seeds for arm in arms]

    by_cell: dict[tuple[str, int], ArmCellReport] = {}
    duplicates: list[str] = []
    for report in reports:
        key = (report.arm, int(report.seed))
        if key in by_cell:
            duplicates.append(f"{report.arm}/{report.seed}")
        by_cell[key] = report

    reasons: list[str] = []

    # -- every expected (arm, seed) cell is present exactly once --
    missing = [f"{arm}/{seed}" for arm, seed in expected_cells if (arm, seed) not in by_cell]
    all_cells_present = not missing and not duplicates
    if missing:
        reasons.append("missing cells: " + ", ".join(missing))
    if duplicates:
        reasons.append("duplicate cells: " + ", ".join(sorted(set(duplicates))))

    cells = [by_cell[(arm, seed)] for arm, seed in expected_cells if (arm, seed) in by_cell]

    # -- strace isolation audit passed in every cell --
    all_strace_passed = True
    strace_failures: list[str] = []
    for cell in cells:
        if not cell.strace_audit.passed:
            all_strace_passed = False
            strace_failures.append(f"{cell.arm}/{cell.seed}")
    if strace_failures:
        reasons.append("strace audit failed: " + ", ".join(strace_failures))

    # -- STAMP structural audit passed in every cell --
    all_stamp_passed = True
    stamp_failures: list[str] = []
    for cell in cells:
        if not cell.stamp.passed:
            all_stamp_passed = False
            stamp_failures.append(f"{cell.arm}/{cell.seed}")
    if stamp_failures:
        reasons.append("STAMP audit failed: " + ", ".join(stamp_failures))

    # -- passive tunnel rooms materialised in every winged arm --
    passive_tunnels_verified = True
    passive_failures: list[str] = []
    wing_cells = [c for c in cells if c.arm in ("W1C0", "W1C1")]
    if not wing_cells:
        passive_tunnels_verified = False
        reasons.append(f"no W1C0/W1C1 cells found (expected {len(seeds)} each)")
    for cell in wing_cells:
        if int(cell.stamp.passive_tunnel_rooms) < MIN_PASSIVE_TUNNEL_ROOMS:
            passive_tunnels_verified = False
            passive_failures.append(
                f"{cell.arm}/{cell.seed}={cell.stamp.passive_tunnel_rooms}"
            )
    if passive_failures:
        reasons.append(
            "passive tunnel rooms < "
            f"{MIN_PASSIVE_TUNNEL_ROOMS}: " + ", ".join(passive_failures)
        )

    # -- stock arms keep a palace with zero corridor metadata on the pinned version --
    stock_clean_verified = True
    stock_failures: list[str] = []
    stock_cells = [c for c in cells if c.arm in ("W0C0", "W1C0")]
    if not stock_cells:
        stock_clean_verified = False
        reasons.append(f"no W0C0/W1C0 cells found (expected {len(seeds)} each)")
    for cell in stock_cells:
        if cell.stamp.stock_zero_corridor_metadata is not True:
            stock_clean_verified = False
            stock_failures.append(f"{cell.arm}/{cell.seed}:corridor_metadata")
        if cell.mempalace_version != MEMPALACE_PIN:
            stock_clean_verified = False
            stock_failures.append(
                f"{cell.arm}/{cell.seed}:mempalace={cell.mempalace_version}"
            )
    if stock_failures:
        reasons.append("stock palace not clean: " + ", ".join(stock_failures))

    # -- retrieval budget caps respected on every probe --
    budget_caps_verified = True
    budget_failures: list[str] = []
    for cell in cells:
        for probe in cell.probe_results:
            if not (1 <= int(probe.search_calls) <= MAX_SEARCH_CALLS):
                budget_caps_verified = False
                budget_failures.append(f"{cell.arm}/{cell.seed}/{probe.probe_id}:calls")
            drawers = len(probe.unique_drawer_ids)
            if not (1 <= drawers <= MAX_UNIQUE_DRAWERS):
                budget_caps_verified = False
                budget_failures.append(f"{cell.arm}/{cell.seed}/{probe.probe_id}:drawers")
    if budget_failures:
        reasons.append(
            f"budget caps violated ({len(budget_failures)} probes): "
            + ", ".join(budget_failures[:10])
        )

    passed = (
        all_cells_present
        and all_strace_passed
        and all_stamp_passed
        and passive_tunnels_verified
        and stock_clean_verified
        and budget_caps_verified
    )
    return {
        "tier0_gate_passed": bool(passed),
        "all_cells_present": bool(all_cells_present),
        "all_strace_passed": bool(all_strace_passed),
        "all_stamp_passed": bool(all_stamp_passed),
        "passive_tunnels_verified": bool(passive_tunnels_verified),
        "stock_clean_verified": bool(stock_clean_verified),
        "budget_caps_verified": bool(budget_caps_verified),
        "reasons": [] if passed else reasons,
    }


# ---------------------------------------------------------------------------
# 4. Orchestrator
# ---------------------------------------------------------------------------
def _write_json(
    path: Path,
    payload: Any,
    root: Path,
    written: list[str] | None = None,
) -> str:
    """Write ``payload`` as UTF-8 JSON and (optionally) record its manifest-relative path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    rel = path.relative_to(root).as_posix()
    if written is not None:
        written.append(rel)
    return rel


def _sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_tier0_suite(
    output_dir: Path | str,
    *,
    seeds: Sequence[int] = SEEDS,
    arms: Sequence[str] = ARM_IDS,
    use_strace: bool = True,
    corpus_fn: Callable[[int], SeedCorpus] | None = None,
    cell_runner_fn: Callable[..., ArmCellReport] | None = None,
) -> dict[str, Any]:
    """Run every ``(seed, arm)`` Tier 0 cell and write the verified artifact tree.

    Layout under ``output_dir``::

        corpora/seed_<seed>.json               deterministic SeedCorpus per seed
        cells/cell_<seed>_<arm>.json           one ArmCellReport per (seed, arm) cell
        tier0_report.json                      seeds, arms, metrics, bootstrap, gate
        manifest.json                          {"files": {rel_posix_path: sha256_hex}}
        work/<seed>/<arm>/                     per-cell isolated palace roots

    ``tracks.g4.corpus`` and ``tracks.g4.arm_cell`` are imported lazily, so this orchestrator
    stays importable (and testable with injected hooks) without the retrieval stack.
    """
    if corpus_fn is None:
        from tracks.g4.corpus import generate_seed_corpus  # local import by design

        corpus_fn = generate_seed_corpus
    if cell_runner_fn is None:
        from tracks.g4.arm_cell import run_arm_cell  # local import by design

        cell_runner_fn = run_arm_cell

    out_root = Path(output_dir)
    corpora_dir = out_root / "corpora"
    cells_dir = out_root / "cells"
    work_dir = out_root / "work"
    out_root.mkdir(parents=True, exist_ok=True)

    seed_list = [int(s) for s in seeds]
    arm_list = [str(a) for a in arms]

    written: list[str] = []
    reports: list[ArmCellReport] = []

    for seed in seed_list:
        corpus = corpus_fn(seed)
        _write_json(corpora_dir / f"seed_{seed}.json", corpus.to_dict(), out_root, written)

        arm_roots = {arm: work_dir / f"{seed}" / arm for arm in arm_list}
        for arm in arm_list:
            work_root = arm_roots[arm]
            work_root.mkdir(parents=True, exist_ok=True)
            other_roots = [root for other, root in arm_roots.items() if other != arm]
            report = cell_runner_fn(
                arm=arm,
                corpus=corpus,
                work_root=work_root,
                other_arm_roots=other_roots,
                use_strace=use_strace,
            )
            reports.append(report)
            _write_json(
                cells_dir / f"cell_{seed}_{arm}.json",
                report.to_dict(),
                out_root,
                written,
            )

    metrics = compute_arm_metrics(reports)
    bootstrap = paired_cluster_bootstrap(reports)
    gate = evaluate_tier0_gate(reports, expected_seeds=seed_list, expected_arms=arm_list)

    summary: dict[str, Any] = {
        "seeds": seed_list,
        "arms": arm_list,
        "metrics": metrics,
        "bootstrap": bootstrap,
        "gate": gate,
    }
    _write_json(out_root / "tier0_report.json", summary, out_root, written)

    manifest = {"files": {rel: _sha256_file(out_root / rel) for rel in written}}
    _write_json(out_root / "manifest.json", manifest, out_root)
    return summary


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------
def _split_csv(raw: str | Sequence[Any]) -> list[str]:
    """Split a comma/whitespace separated option value, or pass through a sequence."""
    if not isinstance(raw, str):
        return [str(item) for item in raw]
    parts: list[str] = []
    for chunk in raw.replace(";", ",").split(","):
        parts.extend(piece for piece in chunk.split() if piece)
    return parts


def _parse_seeds(raw: str | Sequence[Any]) -> list[int]:
    return [int(piece) for piece in _split_csv(raw)]


def _parse_arms(raw: str | Sequence[Any]) -> list[str]:
    return [piece.upper() for piece in _split_csv(raw)]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint; returns ``0`` when the Tier 0 gate passes, ``1`` otherwise."""
    parser = argparse.ArgumentParser(
        prog="tracks.g4.tier0",
        description=(
            "Run the G4 Tier 0 retrieval-only smoke matrix (4 arms x N seeds), write the "
            "SHA-256 manifest, and evaluate the Commit A pre-flight gate."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/g4/tier0",
        help="Directory for corpora/, cells/, tier0_report.json and manifest.json.",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in SEEDS),
        help=f"Comma separated seed list (default: {','.join(str(s) for s in SEEDS)}).",
    )
    parser.add_argument(
        "--arms",
        default=",".join(ARM_IDS),
        help=f"Comma separated arm list (default: {','.join(ARM_IDS)}).",
    )
    parser.add_argument(
        "--no-strace",
        action="store_true",
        help="Disable the per-cell strace isolation audit (debug only; fails the gate).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_tier0_suite(
        output_dir=args.output_dir,
        seeds=_parse_seeds(args.seeds),
        arms=_parse_arms(args.arms),
        use_strace=not args.no_strace,
    )
    gate = summary["gate"]
    print(
        json.dumps(
            {
                "tier0_gate_passed": gate["tier0_gate_passed"],
                "reasons": gate["reasons"],
                "output_dir": str(args.output_dir),
            },
            sort_keys=True,
        )
    )
    return 0 if gate["tier0_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

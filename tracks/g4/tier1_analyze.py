"""G4 Tier 1 analyzer: pooled + per-model metrics, paired cluster bootstrap, VOID gates,
preregistered H1/H2/H3/FALSIFIED verdicts, and a line-1-honest Markdown report.

This module is the ``$0.00`` post-processing half of Tier 1 (``docs/preregistration/
PREREGISTRATION_G4_v1_0.md`` §§5-6).  It consumes sealed :class:`Tier1CellReport`
objects (or their JSON round-trip) and touches no network, no palace and no model, so the
whole analysis is deterministic and re-runnable.

Design notes
------------
* **``INT`` = cross-project interference, abstentions are not interference.**
  ``int_rate`` is the fraction of all ``P1`` probes (§5.1: ``144`` pooled / ``72`` per
  model) whose ``ANSWER:`` carries a colliding ``beta``/``gamma`` slot value instead of
  the ``alpha`` value.  ``ANSWER: UNKNOWN`` abstentions are scored ``0`` on ``INT`` and
  reported separately as ``p1_abstain_rate`` (plus ``int_given_answered_rate``); an
  abstained probe is scored incorrect on ``p1_acc`` but is never counted as interference,
  even if a grader mistakenly flagged it as such.
* **Paired ``(seed, target_unit_id)`` cluster bootstrap (§5.2).**  Observations are
  averaged *within* each cluster for each arm first, then clusters are resampled with
  replacement.  ``P1`` contributes ``8 slots x 3 seeds = 24`` clusters (each holding
  ``3 paraphrases x 2 models``); ``P2 + P3`` contributes ``(16 + 12) x 3 seeds = 84``
  clusters (each holding ``2 models``).  Cluster keys are strictly ``(seed,
  target_unit_id)`` so within-fact correlation across paraphrases *and* models is
  preserved and no small-cluster (``G = 8``) degeneracy is manufactured.
* **Honest line 1.**  :func:`render_tier1_markdown_report` prints the machine verdict
  banner on line 1: every satisfied hypothesis, ``FALSIFIED`` when the preregistered
  honest-loss bar is hit, every triggered ``VOID_*`` gate, and ``DRY_RUN_UNSEALED`` when
  any cell was a ``$0.00`` dry run.  Line 1 is derived only from machine-readable facts.
"""
from __future__ import annotations

import argparse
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
    MIN_PASSIVE_TUNNEL_ROOMS,
    PAIRWISE_CONTRASTS,
    SEEDS,
)
from tracks.g4.tier1_contracts import (
    H1_MAX_WIDE_REGRESSION,
    H1_MIN_INT_REDUCTION,
    H2_MIN_INT_REDUCTION,
    H3_MAX_OTHER_AXIS_REGRESSION,
    TIER1_MAX_USD_DEFAULT,
    TIER1_MODELS,
    VOID_BUDGET_CAP,
    VOID_COST_CEILING,
    VOID_ISOLATION,
    VOID_MODEL_MISSING,
    VOID_STAMP,
    Tier1CellReport,
    Tier1ProbeRecord,
)

__all__ = [
    "BOOTSTRAP_METRICS",
    "METRIC_KEYS",
    "P1_CLASSES",
    "WIDE_CLASSES",
    "compute_tier1_metrics",
    "paired_tier1_cluster_bootstrap",
    "evaluate_void_conditions",
    "evaluate_tier1_verdicts",
    "analyze_tier1_reports",
    "render_tier1_markdown_report",
    "main",
]


# ---------------------------------------------------------------------------
# Frozen local constants (all preregistered values come from the contract modules)
# ---------------------------------------------------------------------------
P1_CLASSES: tuple[str, ...] = ("P1",)
WIDE_CLASSES: tuple[str, ...] = ("P2", "P3")
SUP_CLASSES: tuple[str, ...] = ("P4_SUP",)
GEN_CLASSES: tuple[str, ...] = ("P4_GEN",)

#: Arms that open a temporal corridor and therefore must carry corridor stamps.
CORRIDOR_ARMS: tuple[str, ...] = ("W0C1", "W1C1")
#: Arms that must stay byte-for-byte stock (zero corridor metadata).
STOCK_ARMS: tuple[str, ...] = ("W0C0", "W1C0")
#: Arms that build wings + ``palace_graph`` tunnels and must expose the passive rooms.
WING_ARMS: tuple[str, ...] = ("W1C0", "W1C1")

#: Canonical ``VOID_*`` ordering used in flags, JSON and the report banner.
VOID_FLAG_ORDER: tuple[str, ...] = (
    VOID_MODEL_MISSING,
    VOID_ISOLATION,
    VOID_STAMP,
    VOID_BUDGET_CAP,
    VOID_COST_CEILING,
)

#: Metrics produced by :func:`compute_tier1_metrics` for every arm (pooled and per-model).
METRIC_KEYS: tuple[str, ...] = (
    "int_rate",
    "p1_acc",
    "p1_abstain_rate",
    "wide_acc",
    "sup_acc",
    "gen_acc",
    "mean_calls_p1",
    "mean_context_tokens_p1",
    "mean_drawers_p1",
    "mean_cost_usd",
    "stamp_pass_rate",
    "strace_pass_rate",
)

#: Metrics whose paired cluster-bootstrap CIs are preregistered (§5.2: ``INT`` and ``WIDE``).
BOOTSTRAP_METRICS: tuple[str, ...] = ("int_rate", "wide_acc")

#: Tolerance for float comparisons on preregistered bars (rates are exact ratios).
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------
def _mean(values: Iterable[float]) -> float:
    """Arithmetic mean of ``values``; ``0.0`` for an empty sequence (no NaN in reports)."""
    vals = list(values)
    if not vals:
        return 0.0
    return float(sum(float(v) for v in vals) / len(vals))


def _ratio(numerator: int, denominator: int) -> float:
    """``numerator / denominator`` as a float; ``0.0`` when the denominator is empty."""
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


def _grade_rate(records: Sequence[Tier1ProbeRecord], attr: str) -> float:
    """Fraction of ``records`` whose grade attribute ``attr`` is true."""
    return _mean(1.0 if bool(getattr(r.grade, attr)) else 0.0 for r in records)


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


def _arm_order(cells: Sequence[Tier1CellReport]) -> list[str]:
    """Arms in preregistered order, followed by any unexpected arm seen in the data."""
    order = [str(arm) for arm in ARM_IDS]
    for cell in cells:
        if cell.arm not in order:
            order.append(str(cell.arm))
    return order


def _model_order(cells: Sequence[Tier1CellReport]) -> list[str]:
    """Tier 1 models in preregistered order, followed by any alternate model in the data."""
    order = [str(model) for model in TIER1_MODELS]
    for cell in cells:
        if cell.model_id not in order:
            order.append(str(cell.model_id))
    return order


# ---------------------------------------------------------------------------
# 1. Pooled + per-model metrics
# ---------------------------------------------------------------------------
def _arm_metrics(cells: Sequence[Tier1CellReport]) -> dict[str, float]:
    """Aggregate every preregistered Tier 1 metric over the cells of one arm (or one
    ``(arm, model)`` sub-matrix).

    ``int_rate`` covers all P1 probes (§5.1: ``144`` pooled): ``UNKNOWN`` abstentions are
    scored ``0`` on ``INT``, reported separately as ``p1_abstain_rate`` (alongside
    ``int_given_answered_rate``), and never inflate interference.  ``wide_acc`` covers
    ``P2 + P3`` (§5.1 #2), the explicit guard against winning ``INT`` through tunnel
    vision.  ``mean_calls_p1`` / ``mean_context_tokens_p1`` are the two ``TOK_RET``
    efficiency legs (§5.1 #3), and ``stamp_pass_rate`` / ``strace_pass_rate`` are the
    per-cell audit pass rates.
    """
    records = [r for cell in cells for r in cell.probe_records]
    p1 = [r for r in records if r.probe_class in P1_CLASSES]
    wide = [r for r in records if r.probe_class in WIDE_CLASSES]
    sup = [r for r in records if r.probe_class in SUP_CLASSES]
    gen = [r for r in records if r.probe_class in GEN_CLASSES]

    answered_p1 = [r for r in p1 if not r.grade.abstained]
    bleeds = [r for r in answered_p1 if r.grade.interfered]

    return {
        "n_cells": float(len(cells)),
        "n_probes": float(len(records)),
        "n_p1": float(len(p1)),
        "n_p1_answered": float(len(answered_p1)),
        "n_p1_abstained": float(len(p1) - len(answered_p1)),
        "n_p1_interference": float(len(bleeds)),
        "n_wide": float(len(wide)),
        "int_rate": _ratio(len(bleeds), len(p1)),
        "int_given_answered_rate": _ratio(len(bleeds), len(answered_p1)),
        "p1_acc": _grade_rate(p1, "passed"),
        "p1_abstain_rate": _grade_rate(p1, "abstained"),
        "wide_acc": _grade_rate(wide, "passed"),
        "sup_acc": _grade_rate(sup, "passed"),
        "gen_acc": _grade_rate(gen, "passed"),
        "mean_calls_p1": _mean(float(r.search_calls) for r in p1),
        "mean_context_tokens_p1": _mean(float(r.retrieved_context_tokens) for r in p1),
        "mean_drawers_p1": _mean(float(len(r.unique_drawer_ids)) for r in p1),
        "mean_cost_usd": _mean(float(cell.total_cost_usd) for cell in cells),
        "stamp_pass_rate": _mean(1.0 if cell.stamp.passed else 0.0 for cell in cells),
        "strace_pass_rate": _mean(1.0 if cell.strace_audit.passed else 0.0 for cell in cells),
    }


def compute_tier1_metrics(
    reports: Sequence[Tier1CellReport],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute the preregistered Tier 1 metrics **pooled** and **per model**.

    Returns ``{"pooled": {arm: {metric: value}}, "per_model": {model: {arm: {metric:
    value}}}}``.  Per-model entries exist for both preregistered Tier 1 models (plus any
    alternate model actually present in the data), so the cross-vendor claim is never
    silently carried by one vendor.
    """
    cells = list(reports)
    arms = _arm_order(cells)
    pooled = {arm: _arm_metrics([c for c in cells if c.arm == arm]) for arm in arms}
    per_model: dict[str, dict[str, dict[str, float]]] = {}
    for model in _model_order(cells):
        per_model[model] = {
            arm: _arm_metrics([c for c in cells if c.arm == arm and c.model_id == model])
            for arm in arms
        }
    return {"pooled": pooled, "per_model": per_model}


# ---------------------------------------------------------------------------
# 2. Paired (seed, target_unit_id) cluster bootstrap
# ---------------------------------------------------------------------------
def _int_value(record: Tier1ProbeRecord) -> float | None:
    """``INT`` observation for one P1 probe (§5.1: over all P1 probes; ``UNKNOWN`` = 0.0)."""
    if record.grade.abstained:
        return 0.0
    return 1.0 if record.grade.interfered else 0.0


_BOOTSTRAP_SPECS: dict[str, tuple[tuple[str, ...], Callable[[Tier1ProbeRecord], float | None]]] = {
    "int_rate": (P1_CLASSES, _int_value),
    "wide_acc": (WIDE_CLASSES, lambda r: 1.0 if r.grade.passed else 0.0),
}


def _cluster_means(
    reports: Sequence[Tier1CellReport],
    classes: tuple[str, ...],
    value_fn: Callable[[Tier1ProbeRecord], float | None],
    model_id: str | None = None,
) -> dict[str, dict[tuple[int, str], float]]:
    """Map ``arm -> {(seed, target_unit_id): mean value over the probes in that cluster}``.

    Cluster keys are strictly ``(seed, target_unit_id)`` — never ``(probe_id)`` and never
    ``(model, paraphrase)`` — so paraphrases and models of one canonical fact stay together
    in a single resampling unit.
    """
    grouped: dict[str, dict[tuple[int, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    for report in reports:
        if model_id is not None and report.model_id != model_id:
            continue
        for record in report.probe_records:
            if record.probe_class not in classes:
                continue
            value = value_fn(record)
            if value is None:
                continue
            key = (int(record.seed), str(record.target_unit_id))
            grouped[report.arm][key].append(float(value))
    return {
        arm: {key: (sum(vals) / len(vals)) for key, vals in clusters.items() if vals}
        for arm, clusters in grouped.items()
    }


def _bootstrap_contrast(
    arm_values: dict[tuple[int, str], float],
    other_values: dict[tuple[int, str], float],
    rng: random.Random,
    n_resamples: int,
) -> dict[str, Any]:
    """Paired cluster bootstrap for one ``(metric, arm_a, arm_b)`` contrast.

    ``point_diff`` is the mean over shared clusters of ``mean(arm_a) - mean(arm_b)``; each
    resample draws ``n_clusters`` clusters **with replacement** and recomputes that mean.
    The 2.5th/97.5th percentiles of the resample statistics form the 95% CI.
    """
    common = sorted(set(arm_values).intersection(other_values))
    n_clusters = len(common)
    if n_clusters == 0:
        return {
            "point_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "n_clusters": 0,
            "n_resamples": int(n_resamples),
        }

    diffs = [float(arm_values[key]) - float(other_values[key]) for key in common]
    point_diff = sum(diffs) / float(n_clusters)
    if int(n_resamples) <= 0:
        return {
            "point_diff": float(point_diff),
            "ci95_low": float(point_diff),
            "ci95_high": float(point_diff),
            "n_clusters": n_clusters,
            "n_resamples": 0,
        }

    # ``lookup`` is ``diffs`` with one sentinel extra element so ``int(random() * n)`` can
    # never index out of range (``random()`` is in ``[0, 1)``; this is belt and braces).
    lookup = tuple(diffs) + (diffs[0],)
    uniform = rng.random
    indices = range(n_clusters)
    stats: list[float] = []
    for _ in range(int(n_resamples)):
        total = sum([lookup[int(uniform() * n_clusters)] for _ in indices])
        stats.append(total / float(n_clusters))
    stats.sort()
    return {
        "point_diff": float(point_diff),
        "ci95_low": _percentile(stats, 2.5),
        "ci95_high": _percentile(stats, 97.5),
        "n_clusters": n_clusters,
        "n_resamples": int(n_resamples),
    }


def paired_tier1_cluster_bootstrap(
    reports: Sequence[Tier1CellReport],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    rng_seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, Any]]:
    """Paired ``(seed, target_unit_id)`` cluster bootstrap for every pairwise contrast.

    Returns ``{"pooled": {metric: {"A-B": {...}}}, "per_model": {model: {metric: {"A-B":
    {...}}}}}`` for ``int_rate`` (24 P1 clusters across 3 seeds) and ``wide_acc`` (84 P2+P3
    clusters across 3 seeds) on all ``PAIRWISE_CONTRASTS``.  ``random.Random`` with the
    frozen ``rng_seed`` keeps the run bit-for-bit reproducible.
    """
    cells = list(reports)
    rng = random.Random(int(rng_seed))
    pooled: dict[str, dict[str, dict[str, Any]]] = {}
    per_model: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}

    for metric in BOOTSTRAP_METRICS:
        classes, value_fn = _BOOTSTRAP_SPECS[metric]
        pooled_values = _cluster_means(cells, classes, value_fn)
        contrasts: dict[str, dict[str, Any]] = {}
        for arm_a, arm_b in PAIRWISE_CONTRASTS:
            contrasts[f"{arm_a}-{arm_b}"] = _bootstrap_contrast(
                pooled_values.get(arm_a, {}),
                pooled_values.get(arm_b, {}),
                rng,
                n_resamples,
            )
        pooled[metric] = contrasts

        for model in _model_order(cells):
            model_values = _cluster_means(cells, classes, value_fn, model_id=model)
            model_contrasts: dict[str, dict[str, Any]] = {}
            for arm_a, arm_b in PAIRWISE_CONTRASTS:
                model_contrasts[f"{arm_a}-{arm_b}"] = _bootstrap_contrast(
                    model_values.get(arm_a, {}),
                    model_values.get(arm_b, {}),
                    rng,
                    n_resamples,
                )
            per_model.setdefault(model, {})[metric] = model_contrasts

    return {"pooled": pooled, "per_model": per_model}


# ---------------------------------------------------------------------------
# 3. VOID_* gates
# ---------------------------------------------------------------------------
def _void_evaluation(
    reports: Sequence[Tier1CellReport],
    *,
    expected_arms: Sequence[str] = ARM_IDS,
    expected_seeds: Sequence[int] = SEEDS,
    expected_models: Sequence[str] = TIER1_MODELS,
    max_usd: float = TIER1_MAX_USD_DEFAULT,
) -> dict[str, Any]:
    """Evaluate every preregistered ``VOID_*`` gate; return flags, reasons and detail.

    A void gate says the run **cannot** support any preregistered claim.  Gates are pure
    functions of machine-readable facts in the cell reports (matrix completeness,
    ``strace`` isolation, ``STAMP`` structure, retrieval budget caps, and the ``--max-usd``
    circuit breaker).
    """
    arms = [str(a) for a in expected_arms]
    seeds = [int(s) for s in expected_seeds]
    models = [str(m) for m in expected_models]
    budget = float(max_usd)

    expected_cells = [(arm, seed, model) for arm in arms for seed in seeds for model in models]
    expected_set = set(expected_cells)

    by_cell: dict[tuple[str, int, str], Tier1CellReport] = {}
    duplicates: list[tuple[str, int, str]] = []
    for report in reports:
        key = (str(report.arm), int(report.seed), str(report.model_id))
        if key in by_cell:
            duplicates.append(key)
        by_cell[key] = report

    findings: dict[str, list[str]] = {flag: [] for flag in VOID_FLAG_ORDER}

    # -- 1. the (arm, seed, model) matrix must be exactly complete, no duplicates --------
    missing = [key for key in expected_cells if key not in by_cell]
    unexpected = [key for key in sorted(by_cell) if key not in expected_set]
    for key in missing:
        findings[VOID_MODEL_MISSING].append(
            f"missing cell {key[0]}/{key[1]}/{key[2]} (expected "
            f"{len(arms)}x{len(seeds)}x{len(models)} = {len(expected_cells)} cells)"
        )
    for key in sorted(set(duplicates)):
        findings[VOID_MODEL_MISSING].append(
            f"duplicate cell {key[0]}/{key[1]}/{key[2]} ({duplicates.count(key)} copies)"
        )
    for key in unexpected:
        findings[VOID_MODEL_MISSING].append(f"unexpected cell {key[0]}/{key[1]}/{key[2]}")

    # -- 2. strace isolation audit ------------------------------------------------------
    for key in sorted(by_cell):
        audit = by_cell[key].strace_audit
        problems: list[str] = []
        if not audit.passed:
            problems.append("strace_audit.passed=False")
        if int(audit.syscalls_parsed) <= 0:
            problems.append("syscalls_parsed=0")
        if tuple(audit.cross_arm_violations):
            problems.append(f"cross_arm_violations={list(audit.cross_arm_violations)[:3]}")
        if tuple(audit.host_palace_violations):
            problems.append(f"host_palace_violations={list(audit.host_palace_violations)[:3]}")
        if tuple(audit.phase4_journal_opens):
            problems.append(f"phase4_journal_opens={list(audit.phase4_journal_opens)[:3]}")
        if problems:
            findings[VOID_ISOLATION].append(f"{key[0]}/{key[1]}/{key[2]}: " + "; ".join(problems))

    # -- 3. STAMP structural health (zero-LLM, deterministic) ---------------------------
    for key in sorted(by_cell):
        cell = by_cell[key]
        stamp = cell.stamp
        problems = []
        if not stamp.passed:
            problems.append("stamp.passed=False")
        if not stamp.unheaded_general_unstamped:
            problems.append("unheaded general facts were stamped")
        if not stamp.closed_corridors_queryable:
            problems.append("closed corridors are not queryable")
        if cell.arm in CORRIDOR_ARMS and int(stamp.corridor_stamped_drawers) <= 0:
            problems.append("corridor arm carries zero corridor stamps")
        if cell.arm in STOCK_ARMS:
            if not stamp.stock_zero_corridor_metadata:
                problems.append("stock arm carries corridor metadata")
            if int(stamp.corridor_stamped_drawers) != 0:
                problems.append("stock arm carries corridor-stamped drawers")
        if cell.arm in WING_ARMS and int(stamp.passive_tunnel_rooms) < MIN_PASSIVE_TUNNEL_ROOMS:
            problems.append(
                f"passive_tunnel_rooms={stamp.passive_tunnel_rooms} < {MIN_PASSIVE_TUNNEL_ROOMS}"
            )
        if problems:
            findings[VOID_STAMP].append(f"{key[0]}/{key[1]}/{key[2]}: " + "; ".join(problems))

    # -- 4. retrieval budget caps on every probe ---------------------------------------
    for key in sorted(by_cell):
        for record in by_cell[key].probe_records:
            problems = []
            if not (1 <= int(record.search_calls) <= MAX_SEARCH_CALLS):
                problems.append(f"search_calls={record.search_calls} (cap {MAX_SEARCH_CALLS})")
            drawers = len(record.unique_drawer_ids)
            if not (1 <= drawers <= MAX_UNIQUE_DRAWERS):
                problems.append(f"unique_drawers={drawers} (cap {MAX_UNIQUE_DRAWERS})")
            if problems:
                findings[VOID_BUDGET_CAP].append(
                    f"{key[0]}/{key[1]}/{key[2]}/{record.probe_id}: " + "; ".join(problems)
                )

    # -- 5. hard $ circuit breaker ------------------------------------------------------
    total_cost = sum(float(cell.total_cost_usd) for cell in by_cell.values())
    if total_cost > budget + _EPS:
        findings[VOID_COST_CEILING].append(
            f"total_cost_usd={total_cost:.2f} exceeds --max-usd={budget:.2f}"
        )
    for key in sorted(by_cell):
        cell_cost = float(by_cell[key].total_cost_usd)
        if cell_cost > budget + _EPS:
            findings[VOID_COST_CEILING].append(
                f"{key[0]}/{key[1]}/{key[2]}: total_cost_usd={cell_cost:.2f} "
                f"exceeds --max-usd={budget:.2f}"
            )

    flags = [flag for flag in VOID_FLAG_ORDER if findings[flag]]
    reasons = [f"{flag}: {reason}" for flag in flags for reason in findings[flag]]
    return {
        "flags": flags,
        "reasons": reasons,
        "findings": {flag: list(values) for flag, values in findings.items() if values},
        "all_cells_present": not missing and not duplicates and not unexpected,
        "n_cells_seen": len(by_cell),
        "n_cells_expected": len(expected_cells),
        "total_cost_usd": total_cost,
        "max_usd": budget,
    }


def evaluate_void_conditions(
    reports: Sequence[Tier1CellReport],
    *,
    expected_arms: Sequence[str] = ARM_IDS,
    expected_seeds: Sequence[int] = SEEDS,
    expected_models: Sequence[str] = TIER1_MODELS,
    max_usd: float = TIER1_MAX_USD_DEFAULT,
) -> list[str]:
    """Return the triggered ``VOID_*`` gate names (canonical order, never a plain bool).

    ``VOID_MODEL_MISSING`` — the ``(arm, seed, model)`` matrix is incomplete/duplicated.
    ``VOID_ISOLATION`` — a cell's ``strace`` audit failed or shows cross-arm / host-palace
    / Phase-4 journal access.  ``VOID_STAMP`` — a ``STAMP`` structural invariant is broken.
    ``VOID_BUDGET_CAP`` — a probe broke the ``k``/search/drawer caps.  ``VOID_COST_CEILING``
    — observed spend exceeded ``--max-usd``.
    """
    return list(
        _void_evaluation(
            reports,
            expected_arms=expected_arms,
            expected_seeds=expected_seeds,
            expected_models=expected_models,
            max_usd=max_usd,
        )["flags"]
    )


# ---------------------------------------------------------------------------
# 4. Preregistered H1 / H2 / H3 / FALSIFIED verdicts
# ---------------------------------------------------------------------------
def _no_contrast() -> dict[str, float]:
    return {"point_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n_clusters": 0}


def _paired_diff(
    metrics: dict[str, Any],
    bootstrap: dict[str, Any],
    metric: str,
    arm_a: str,
    arm_b: str,
) -> dict[str, float]:
    """Paired point difference ``arm_a - arm_b`` plus its 95% CI (from the bootstrap).

    Falls back to the pooled point-estimate difference when the bootstrap is absent, so
    verdicts stay computable (with a degenerate CI) on partial inputs.
    """
    pooled_boot = ((bootstrap or {}).get("pooled") or {}).get(metric) or {}
    entry = pooled_boot.get(f"{arm_a}-{arm_b}")
    if isinstance(entry, dict) and "point_diff" in entry:
        return {
            "point_diff": float(entry.get("point_diff", 0.0)),
            "ci95_low": float(entry.get("ci95_low", 0.0)),
            "ci95_high": float(entry.get("ci95_high", 0.0)),
            "n_clusters": int(entry.get("n_clusters", 0)),
        }
    pooled_metrics = (metrics or {}).get("pooled") or {}
    value_a = float((pooled_metrics.get(arm_a) or {}).get(metric, 0.0))
    value_b = float((pooled_metrics.get(arm_b) or {}).get(metric, 0.0))
    point = value_a - value_b
    return {
        "point_diff": point,
        "ci95_low": point,
        "ci95_high": point,
        "n_clusters": 0,
    }


def evaluate_tier1_verdicts(
    metrics: dict[str, Any],
    bootstrap: dict[str, Any],
    void_flags: Iterable[str] | None,
) -> dict[str, Any]:
    """Apply the preregistered pass / falsification bars (§5.3) to metrics + bootstrap.

    ``H1_PASS``: ``W0C1`` cuts ``INT`` vs ``W0C0`` by ``>= 10.0 pp`` with the 95% CI
    excluding ``0`` (below), and ``WIDE(W0C1) >= WIDE(W0C0) - 5.0 pp``.
    ``H2_PASS``: ``W1C0`` cuts ``INT`` vs ``W0C0`` by ``>= 10.0 pp`` with the 95% CI
    excluding ``0``, and ``WIDE(W1C0) >= WIDE(W0C0)``.
    ``H3_PASS``: ``W1C1`` is strictly better on ``INT`` *or* ``WIDE`` than **both** ``W0C1``
    and ``W1C0`` with the 95% CI excluding ``0``, and regresses ``<= 3.0 pp`` on the other
    axis.
    ``FALSIFIED``: ``W0C1`` or ``W1C1`` fails to beat ``W0C0`` on ``INT`` by ``>= 10.0 pp``,
    or regresses ``WIDE`` by ``> 5.0 pp`` (over-scoping).  Reported verbatim, never
    suppressed.

    Any triggered ``VOID_*`` gate forces ``valid=False`` and suppresses pass claims, because
    a void run cannot support a preregistered win.
    """
    flags = [str(flag) for flag in (void_flags or ())]
    valid = not flags

    def _diff(metric: str, arm_a: str, arm_b: str) -> dict[str, float]:
        return _paired_diff(metrics, bootstrap, metric, arm_a, arm_b)

    criteria: dict[str, Any] = {}
    notes: list[str] = []

    # -- H1: corridor (WHEN) reduces bleed without tunnel vision -------------------------
    h1_int = _diff("int_rate", "W0C1", "W0C0")
    h1_wide = _diff("wide_acc", "W0C1", "W0C0")
    h1_reduction = -h1_int["point_diff"]
    h1_int_significant = h1_int["ci95_high"] < 0.0
    h1_int_ok = h1_reduction >= H1_MIN_INT_REDUCTION - _EPS and h1_int_significant
    h1_wide_ok = h1_wide["point_diff"] >= -H1_MAX_WIDE_REGRESSION - _EPS
    h1_pass = bool(valid and h1_int_ok and h1_wide_ok)
    criteria["H1"] = {
        "contrast": "W0C1-W0C0",
        "int_reduction": h1_reduction,
        "int_min_reduction": H1_MIN_INT_REDUCTION,
        "int_point_diff": h1_int["point_diff"],
        "int_ci95_low": h1_int["ci95_low"],
        "int_ci95_high": h1_int["ci95_high"],
        "int_ci_excludes_zero_below": bool(h1_int_significant),
        "int_ok": bool(h1_int_ok),
        "wide_diff": h1_wide["point_diff"],
        "wide_min_diff": -H1_MAX_WIDE_REGRESSION,
        "wide_ci95_low": h1_wide["ci95_low"],
        "wide_ci95_high": h1_wide["ci95_high"],
        "wide_ok": bool(h1_wide_ok),
        "n_clusters_int": h1_int["n_clusters"],
        "n_clusters_wide": h1_wide["n_clusters"],
    }

    # -- H2: wings + stock tunnels (WHERE) -------------------------------------------------
    h2_int = _diff("int_rate", "W1C0", "W0C0")
    h2_wide = _diff("wide_acc", "W1C0", "W0C0")
    h2_reduction = -h2_int["point_diff"]
    h2_int_significant = h2_int["ci95_high"] < 0.0
    h2_int_ok = h2_reduction >= H2_MIN_INT_REDUCTION - _EPS and h2_int_significant
    h2_wide_ok = h2_wide["point_diff"] >= -_EPS
    h2_pass = bool(valid and h2_int_ok and h2_wide_ok)
    criteria["H2"] = {
        "contrast": "W1C0-W0C0",
        "int_reduction": h2_reduction,
        "int_min_reduction": H2_MIN_INT_REDUCTION,
        "int_point_diff": h2_int["point_diff"],
        "int_ci95_low": h2_int["ci95_low"],
        "int_ci95_high": h2_int["ci95_high"],
        "int_ci_excludes_zero_below": bool(h2_int_significant),
        "int_ok": bool(h2_int_ok),
        "wide_diff": h2_wide["point_diff"],
        "wide_min_diff": 0.0,
        "wide_ci95_low": h2_wide["ci95_low"],
        "wide_ci95_high": h2_wide["ci95_high"],
        "wide_ok": bool(h2_wide_ok),
        "n_clusters_int": h2_int["n_clusters"],
        "n_clusters_wide": h2_wide["n_clusters"],
    }

    # -- H3: orthogonality (WHEN x WHERE adds value over either axis alone) ----------------
    def _beats(new_arm: str, base_arm: str) -> dict[str, Any]:
        int_c = _diff("int_rate", new_arm, base_arm)
        wide_c = _diff("wide_acc", new_arm, base_arm)
        int_better = bool(int_c["point_diff"] < 0.0 and int_c["ci95_high"] < 0.0)
        wide_better = bool(wide_c["point_diff"] > 0.0 and wide_c["ci95_low"] > 0.0)
        other_axis_ok = True
        if int_better:
            other_axis_ok = wide_c["point_diff"] >= -H3_MAX_OTHER_AXIS_REGRESSION - _EPS
        if wide_better:
            other_axis_ok = other_axis_ok and (
                int_c["point_diff"] <= H3_MAX_OTHER_AXIS_REGRESSION + _EPS
            )
        return {
            "contrast": f"{new_arm}-{base_arm}",
            "int_point_diff": int_c["point_diff"],
            "int_ci95_low": int_c["ci95_low"],
            "int_ci95_high": int_c["ci95_high"],
            "int_strictly_lower": bool(int_c["point_diff"] < 0.0),
            "int_ci_excludes_zero_below": bool(int_c["ci95_high"] < 0.0),
            "int_better": int_better,
            "wide_point_diff": wide_c["point_diff"],
            "wide_ci95_low": wide_c["ci95_low"],
            "wide_ci95_high": wide_c["ci95_high"],
            "wide_strictly_higher": bool(wide_c["point_diff"] > 0.0),
            "wide_ci_excludes_zero_above": bool(wide_c["ci95_low"] > 0.0),
            "wide_better": wide_better,
            "other_axis_ok": bool(other_axis_ok),
            "beats": bool((int_better or wide_better) and other_axis_ok),
            "n_clusters_int": int_c["n_clusters"],
            "n_clusters_wide": wide_c["n_clusters"],
        }

    h3_vs_w0c1 = _beats("W1C1", "W0C1")
    h3_vs_w1c0 = _beats("W1C1", "W1C0")
    h3_pass = bool(valid and h3_vs_w0c1["beats"] and h3_vs_w1c0["beats"])
    criteria["H3"] = {
        "max_other_axis_regression": H3_MAX_OTHER_AXIS_REGRESSION,
        "vs_W0C1": h3_vs_w0c1,
        "vs_W1C0": h3_vs_w1c0,
    }

    # -- Falsification (honest loss): reported verbatim, never suppressed ------------------
    falsification_reasons: list[str] = []
    for arm in ("W0C1", "W1C1"):
        int_c = _diff("int_rate", arm, "W0C0")
        wide_c = _diff("wide_acc", arm, "W0C0")
        reduction = -int_c["point_diff"]
        if reduction < H1_MIN_INT_REDUCTION - _EPS:
            falsification_reasons.append(
                f"{arm} reduces INT vs W0C0 by only {reduction * 100.0:.1f} pp "
                f"(< {H1_MIN_INT_REDUCTION * 100.0:.1f} pp)"
            )
        if wide_c["point_diff"] < -H1_MAX_WIDE_REGRESSION - _EPS:
            falsification_reasons.append(
                f"{arm} regresses WIDE vs W0C0 by {-wide_c['point_diff'] * 100.0:.1f} pp "
                f"(> {H1_MAX_WIDE_REGRESSION * 100.0:.1f} pp over-scoping)"
            )
    falsified = bool(falsification_reasons)

    if flags:
        notes.append(
            "VOID gate(s) triggered, so no preregistered win may be claimed: " + ", ".join(flags)
        )
    if falsified:
        notes.append("Preregistered honest-loss (FALSIFIED) bar hit; see falsification reasons.")

    return {
        "valid": bool(valid),
        "void_flags": flags,
        "H1_PASS": h1_pass,
        "H2_PASS": h2_pass,
        "H3_PASS": h3_pass,
        "FALSIFIED": falsified,
        "falsification_reasons": falsification_reasons,
        "criteria": criteria,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# 5. Orchestrator
# ---------------------------------------------------------------------------
def _cost_summary(
    cells: Sequence[Tier1CellReport], max_usd: float
) -> dict[str, Any]:
    """Observed spend per arm / per model plus the circuit-breaker headroom."""
    total = sum(float(c.total_cost_usd) for c in cells)
    ingest = sum(float(c.ingest_cost_usd) for c in cells)
    probe = sum(float(c.probe_cost_usd) for c in cells)
    per_arm: dict[str, float] = {}
    per_model: dict[str, float] = {}
    for cell in cells:
        per_arm[cell.arm] = per_arm.get(cell.arm, 0.0) + float(cell.total_cost_usd)
        per_model[cell.model_id] = per_model.get(cell.model_id, 0.0) + float(
            cell.total_cost_usd
        )
    return {
        "total_usd": total,
        "ingest_usd": ingest,
        "probe_usd": probe,
        "per_arm_usd": per_arm,
        "per_model_usd": per_model,
        "live_model_calls": sum(int(cell.live_model_calls) for cell in cells),
        "n_cells": len(cells),
        "max_usd": float(max_usd),
        "headroom_usd": float(max_usd) - total,
    }


def _dry_run_unsealed(cells: Sequence[Tier1CellReport]) -> bool:
    """True when any cell of the analysed matrix was a ``$0.00`` dry run (or none was live).

    A dry run exercises the real ``mempalace``/``chromadb``/``strace`` stack but makes zero
    live model calls, so its numbers cannot seal a live Tier 1 claim and must be disclosed
    on line 1 as ``DRY_RUN_UNSEALED``.
    """
    if not cells:
        return False
    if any(bool(cell.dry_run) for cell in cells):
        return True
    return sum(int(cell.live_model_calls) for cell in cells) <= 0


def analyze_tier1_reports(
    reports: Sequence[Tier1CellReport],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    rng_seed: int = BOOTSTRAP_SEED,
    max_usd: float = TIER1_MAX_USD_DEFAULT,
    expected_arms: Sequence[str] = ARM_IDS,
    expected_seeds: Sequence[int] = SEEDS,
    expected_models: Sequence[str] = TIER1_MODELS,
) -> dict[str, Any]:
    """Full Tier 1 analysis: metrics, cluster bootstrap, VOID gates, verdicts, cost ledger."""
    cells = list(reports)
    metrics = compute_tier1_metrics(cells)
    bootstrap = paired_tier1_cluster_bootstrap(
        cells, n_resamples=n_resamples, rng_seed=rng_seed
    )
    void = _void_evaluation(
        cells,
        expected_arms=expected_arms,
        expected_seeds=expected_seeds,
        expected_models=expected_models,
        max_usd=max_usd,
    )
    verdicts = evaluate_tier1_verdicts(metrics, bootstrap, void["flags"])
    dry_run_unsealed = _dry_run_unsealed(cells)
    verdicts["dry_run_unsealed"] = bool(dry_run_unsealed)
    verdicts["sealed"] = not dry_run_unsealed
    if dry_run_unsealed:
        verdicts["notes"].append(
            "DRY_RUN_UNSEALED: at least one cell was a $0.00 dry run; the numbers below are "
            "provisional and cannot seal a live Tier 1 claim."
        )

    return {
        "n_resamples": int(n_resamples),
        "rng_seed": int(rng_seed),
        "max_usd": float(max_usd),
        "expected": {
            "arms": [str(a) for a in expected_arms],
            "seeds": [int(s) for s in expected_seeds],
            "models": [str(m) for m in expected_models],
        },
        "cells": [
            {
                "arm": cell.arm,
                "seed": int(cell.seed),
                "model_id": cell.model_id,
                "dry_run": bool(cell.dry_run),
                "live_model_calls": int(cell.live_model_calls),
                "n_probes": len(cell.probe_records),
                "total_cost_usd": float(cell.total_cost_usd),
                "mempalace_version": cell.mempalace_version,
                "chromadb_version": cell.chromadb_version,
                "system_prompt_sha256": cell.system_prompt_sha256,
                "tool_schema_sha256": cell.tool_schema_sha256,
            }
            for cell in cells
        ],
        "metrics": metrics,
        "bootstrap": bootstrap,
        "void": void,
        "void_flags": list(void["flags"]),
        "verdicts": verdicts,
        "cost": _cost_summary(cells, max_usd),
        "dry_run": bool(dry_run_unsealed),
        "dry_run_unsealed": bool(dry_run_unsealed),
    }


# ---------------------------------------------------------------------------
# 6. Markdown report (line 1 = machine verdict banner)
# ---------------------------------------------------------------------------
def _pct(value: float, digits: int = 2) -> str:
    """Format a fraction as a percentage (``0.125 -> "12.50%"``)."""
    return f"{float(value) * 100.0:.{digits}f}%"


def _pp(value: float, digits: int = 2) -> str:
    """Format a fraction as a signed percentage-point delta (``-0.375 -> "-37.50 pp"``)."""
    return f"{float(value) * 100.0:+.{digits}f} pp"


def _status(passed: Any) -> str:
    return "PASS" if bool(passed) else "FAIL"


def _verdict_banner(verdicts: dict[str, Any]) -> str:
    """Build line 1: every satisfied hypothesis, ``FALSIFIED``, ``VOID_*``, dry-run marker.

    Nothing here is editorial: every marker is a machine-derived boolean from the verdict
    dict, so a loss, a void gate or an unsealed dry run cannot be omitted from line 1.
    """
    markers: list[str] = []
    for name in ("H1_PASS", "H2_PASS", "H3_PASS"):
        markers.append(name if bool(verdicts.get(name)) else name.replace("_PASS", "_FAIL"))
    if bool(verdicts.get("FALSIFIED")):
        markers.append("FALSIFIED")
    for flag in verdicts.get("void_flags") or ():
        markers.append(str(flag))
    if bool(verdicts.get("dry_run_unsealed")):
        markers.append("DRY_RUN_UNSEALED")
        markers.append("PROVISIONAL")
    elif bool(verdicts.get("valid")):
        markers.append("SEALED")
    if not bool(verdicts.get("valid")):
        markers.append("INVALID_NO_CLAIM_SUPPORTED")
    return "# G4 Tier 1 VERDICT — " + " | ".join(markers)


def render_tier1_markdown_report(analysis: dict[str, Any]) -> str:
    """Render the full Markdown report; **line 1 is the machine verdict banner**.

    Line 1 reproduces every triggered outcome verbatim: ``H1_PASS``/``H2_PASS``/``H3_PASS``
    (or their ``_FAIL`` counterparts), ``FALSIFIED``, each triggered ``VOID_*`` gate, and
    ``DRY_RUN_UNSEALED`` for a ``$0.00`` dry run.  The body then discloses the exact
    criteria, the paired cluster-bootstrap intervals, the cost ledger and what the report
    does **not** claim.
    """
    verdicts = dict(analysis.get("verdicts") or {})
    void = dict(analysis.get("void") or {})
    metrics = dict(analysis.get("metrics") or {})
    bootstrap = dict(analysis.get("bootstrap") or {})
    cost = dict(analysis.get("cost") or {})
    expected = dict(analysis.get("expected") or {})

    if not verdicts.get("void_flags"):
        verdicts["void_flags"] = list(analysis.get("void_flags") or [])
    if "dry_run_unsealed" not in verdicts:
        verdicts["dry_run_unsealed"] = bool(analysis.get("dry_run_unsealed", False))
    if "valid" not in verdicts:
        verdicts["valid"] = not list(verdicts.get("void_flags") or [])

    pooled = dict(metrics.get("pooled") or {})
    per_model = dict(metrics.get("per_model") or {})
    boot_pooled = dict(bootstrap.get("pooled") or {})
    boot_per_model = dict(bootstrap.get("per_model") or {})
    criteria = dict(verdicts.get("criteria") or {})

    arms = list(expected.get("arms") or pooled.keys())
    models = list(expected.get("models") or per_model.keys())
    n_resamples = int(analysis.get("n_resamples", BOOTSTRAP_RESAMPLES))
    rng_seed = int(analysis.get("rng_seed", BOOTSTRAP_SEED))
    max_usd = float(analysis.get("max_usd", TIER1_MAX_USD_DEFAULT))

    lines: list[str] = []
    lines.append(_verdict_banner(verdicts))
    lines.append("")
    lines.append(
        "> Machine-generated by `tracks/g4/tier1_analyze.py` from the sealed Tier 1 cell "
        "reports. Line 1 is derived only from machine-readable verdict booleans: every "
        "triggered claim, `VOID_*` gate, `FALSIFIED` outcome and `DRY_RUN_UNSEALED` "
        "disclosure is reproduced there verbatim. Nothing in this file is hand-edited."
    )
    lines.append("")

    # -- 1. Run identification -----------------------------------------------------------
    lines.append("## 1. Run identification")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    lines.append(f"| Arms | {', '.join(f'`{a}`' for a in arms)} |")
    seeds = expected.get("seeds") or []
    lines.append(f"| Seeds | {', '.join(str(s) for s in seeds)} |")
    lines.append(f"| Tier 1 models | {', '.join(f'`{m}`' for m in models)} |")
    lines.append(
        f"| Cells analysed | {int(cost.get('n_cells', len(analysis.get('cells') or [])))} "
        f"(of {void.get('n_cells_expected', '?')} expected `arm x seed x model`) |"
    )
    lines.append(f"| Live model calls | {int(cost.get('live_model_calls', 0))} |")
    lines.append(
        f"| Observed spend | ${float(cost.get('total_usd', 0.0)):.2f} "
        f"(ingest ${float(cost.get('ingest_usd', 0.0)):.2f} + probe "
        f"${float(cost.get('probe_usd', 0.0)):.2f}) of a ${max_usd:.2f} hard ceiling |"
    )
    lines.append(f"| Bootstrap resamples | {n_resamples} |")
    lines.append(f"| Frozen RNG seed | `{rng_seed}` |")
    lines.append(
        "| Evidence status | "
        + (
            "`DRY_RUN_UNSEALED` — zero-live-call dry-run numbers, provisional only"
            if verdicts.get("dry_run_unsealed")
            else "`SEALED` — live cells present"
        )
        + " |"
    )
    lines.append(f"| Void gates triggered | {len(verdicts.get('void_flags') or [])} |")
    lines.append("")

    # -- 2. Pooled metrics ---------------------------------------------------------------
    lines.append("## 2. Preregistered metrics (pooled across seeds x models)")
    lines.append("")
    lines.append(
        "`INT` (lower is better) is the fraction of all P1 probes (§5.1) carrying a "
        "colliding `beta`/`gamma` slot value; `ANSWER: UNKNOWN` abstentions are never "
        "counted as interference and are reported separately as `P1 abstain`. `WIDE` (higher "
        "is better) covers `P2 + P3`. `TOK_RET` is the mean tool calls and retrieved-context "
        "tokens per P1 probe."
    )
    lines.append("")
    lines.append(
        "| Arm | INT ↓ | P1 abstain | P1 acc | WIDE ↑ | P4_SUP | P4_GEN | mean calls (P1) "
        "| mean ctx tokens (P1) | STAMP | STRACE | cost |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        row = pooled.get(arm) or {}
        arm_cost = float((cost.get("per_arm_usd") or {}).get(arm, 0.0))
        lines.append(
            "| `{arm}` | {int_rate} | {abstain} | {p1} | {wide} | {sup} | {gen} | "
            "{calls:.2f} | {tokens:.1f} | {stamp} | {strace} | ${cost:.2f} |".format(
                arm=arm,
                int_rate=_pct(row.get("int_rate", 0.0)),
                abstain=_pct(row.get("p1_abstain_rate", 0.0)),
                p1=_pct(row.get("p1_acc", 0.0)),
                wide=_pct(row.get("wide_acc", 0.0)),
                sup=_pct(row.get("sup_acc", 0.0)),
                gen=_pct(row.get("gen_acc", 0.0)),
                calls=float(row.get("mean_calls_p1", 0.0)),
                tokens=float(row.get("mean_context_tokens_p1", 0.0)),
                stamp=_status(row.get("stamp_pass_rate", 0.0) >= 1.0),
                strace=_status(row.get("strace_pass_rate", 0.0) >= 1.0),
                cost=arm_cost,
            )
        )
    lines.append("")

    # -- 3. Per-model metrics ------------------------------------------------------------
    lines.append("## 3. Preregistered metrics per model (cross-vendor check)")
    lines.append("")
    lines.append(
        "A win that only appears on one vendor is not a Tier 1 win; both models are "
        "preregistered and reported side by side."
    )
    lines.append("")
    for model in models:
        model_arm_metrics = per_model.get(model) or {}
        lines.append(f"### `{model}`")
        lines.append("")
        lines.append("| Arm | INT ↓ | P1 abstain | P1 acc | WIDE ↑ | P4_SUP | P4_GEN |")
        lines.append("|---|---|---|---|---|---|---|")
        for arm in arms:
            row = model_arm_metrics.get(arm) or {}
            lines.append(
                "| `{arm}` | {int_rate} | {abstain} | {p1} | {wide} | {sup} | {gen} |".format(
                    arm=arm,
                    int_rate=_pct(row.get("int_rate", 0.0)),
                    abstain=_pct(row.get("p1_abstain_rate", 0.0)),
                    p1=_pct(row.get("p1_acc", 0.0)),
                    wide=_pct(row.get("wide_acc", 0.0)),
                    sup=_pct(row.get("sup_acc", 0.0)),
                    gen=_pct(row.get("gen_acc", 0.0)),
                )
            )
        lines.append("")

    # -- 4. Cluster bootstrap ------------------------------------------------------------
    lines.append("## 4. Paired `(seed, target_unit_id)` cluster bootstrap (95% CI)")
    lines.append("")
    lines.append(
        "Observations are averaged **within** each `(seed, target_unit_id)` cluster per arm, "
        "then clusters are resampled with replacement "
        f"({n_resamples} resamples, frozen RNG seed `{rng_seed}`). P1 gives 24 clusters "
        "(8 slots x 3 seeds, each holding 3 paraphrases x 2 models); P2+P3 gives 84 clusters "
        "(28 units x 3 seeds, each holding 2 models). `Δ` is `arm_a - arm_b`, so a **negative** "
        "`INT` Δ is an improvement and a **positive** `WIDE` Δ is an improvement."
    )
    lines.append("")
    for metric, label in (("int_rate", "INT"), ("wide_acc", "WIDE")):
        lines.append(f"### Pooled — {label}")
        lines.append("")
        lines.append("| Contrast | Δ | 95% CI low | 95% CI high | Clusters |")
        lines.append("|---|---|---|---|---|")
        metric_boot = boot_pooled.get(metric) or {}
        for arm_a, arm_b in PAIRWISE_CONTRASTS:
            key = f"{arm_a}-{arm_b}"
            entry = metric_boot.get(key) or _no_contrast()
            lines.append(
                "| `{key}` | {diff} | {lo} | {hi} | {n} |".format(
                    key=key,
                    diff=_pp(entry.get("point_diff", 0.0)),
                    lo=_pp(entry.get("ci95_low", 0.0)),
                    hi=_pp(entry.get("ci95_high", 0.0)),
                    n=int(entry.get("n_clusters", 0)),
                )
            )
        lines.append("")
        for model in models:
            lines.append(f"### `{model}` — {label}")
            lines.append("")
            lines.append("| Contrast | Δ | 95% CI low | 95% CI high | Clusters |")
            lines.append("|---|---|---|---|---|")
            model_boot = ((boot_per_model.get(model) or {}).get(metric)) or {}
            for arm_a, arm_b in PAIRWISE_CONTRASTS:
                key = f"{arm_a}-{arm_b}"
                entry = model_boot.get(key) or _no_contrast()
                lines.append(
                    "| `{key}` | {diff} | {lo} | {hi} | {n} |".format(
                        key=key,
                        diff=_pp(entry.get("point_diff", 0.0)),
                        lo=_pp(entry.get("ci95_low", 0.0)),
                        hi=_pp(entry.get("ci95_high", 0.0)),
                        n=int(entry.get("n_clusters", 0)),
                    )
                )
            lines.append("")

    # -- 5. Verdicts ---------------------------------------------------------------------
    lines.append("## 5. Preregistered verdicts (H1 / H2 / H3 / FALSIFIED)")
    lines.append("")
    h1 = criteria.get("H1") or {}
    h2 = criteria.get("H2") or {}
    h3 = criteria.get("H3") or {}
    lines.append(f"### H1 — Corridor (`WHEN`) reduces bleed: **{_status(verdicts.get('H1_PASS'))}**")
    lines.append("")
    lines.append(
        "- Criterion: `W0C1` reduces `INT` vs `W0C0` by `>= 10.0 pp` with the 95% CI "
        "excluding `0`, and `WIDE(W0C1) >= WIDE(W0C0) - 5.0 pp`."
    )
    lines.append(
        "- Observed: `INT` reduction {red} (minimum {minr}); CI {lo} to {hi} "
        "(excludes zero below: {signif}); `WIDE` Δ {wide} (minimum {minw}); clusters "
        "{ni} `INT` / {nw} `WIDE`.".format(
            red=_pp(h1.get("int_reduction", 0.0)),
            minr=_pp(h1.get("int_min_reduction", H1_MIN_INT_REDUCTION)),
            lo=_pp(h1.get("int_ci95_low", 0.0)),
            hi=_pp(h1.get("int_ci95_high", 0.0)),
            signif="yes" if h1.get("int_ci_excludes_zero_below") else "no",
            wide=_pp(h1.get("wide_diff", 0.0)),
            minw=_pp(h1.get("wide_min_diff", -H1_MAX_WIDE_REGRESSION)),
            ni=int(h1.get("n_clusters_int", 0)),
            nw=int(h1.get("n_clusters_wide", 0)),
        )
    )
    lines.append("")
    lines.append(f"### H2 — Wings + tunnels (`WHERE`): **{_status(verdicts.get('H2_PASS'))}**")
    lines.append("")
    lines.append(
        "- Criterion: `W1C0` reduces `INT` vs `W0C0` by `>= 10.0 pp` with the 95% CI "
        "excluding `0`, and `WIDE(W1C0) >= WIDE(W0C0)`."
    )
    lines.append(
        "- Observed: `INT` reduction {red} (minimum {minr}); CI {lo} to {hi} "
        "(excludes zero below: {signif}); `WIDE` Δ {wide} (minimum {minw}); clusters "
        "{ni} `INT` / {nw} `WIDE`.".format(
            red=_pp(h2.get("int_reduction", 0.0)),
            minr=_pp(h2.get("int_min_reduction", H2_MIN_INT_REDUCTION)),
            lo=_pp(h2.get("int_ci95_low", 0.0)),
            hi=_pp(h2.get("int_ci95_high", 0.0)),
            signif="yes" if h2.get("int_ci_excludes_zero_below") else "no",
            wide=_pp(h2.get("wide_diff", 0.0)),
            minw=_pp(h2.get("wide_min_diff", 0.0)),
            ni=int(h2.get("n_clusters_int", 0)),
            nw=int(h2.get("n_clusters_wide", 0)),
        )
    )
    lines.append("")
    lines.append(
        f"### H3 — Orthogonality (`WHEN x WHERE`): **{_status(verdicts.get('H3_PASS'))}**"
    )
    lines.append("")
    lines.append(
        "- Criterion: `W1C1` is strictly better on `INT` **or** `WIDE` than **both** `W0C1` "
        "and `W1C0` (95% CI excluding `0`), with the other axis regressing `<= 3.0 pp`."
    )
    for label, key in (("vs `W0C1`", "vs_W0C1"), ("vs `W1C0`", "vs_W1C0")):
        detail = h3.get(key) or {}
        lines.append(
            "- {label}: `INT` Δ {idiff} (CI {ilo} to {ihi}, strictly lower: {ilower}), "
            "`WIDE` Δ {wdiff} (CI {wlo} to {whi}, strictly higher: {whigher}), other axis "
            "ok: {other} => beats both: {beats}".format(
                label=label,
                idiff=_pp(detail.get("int_point_diff", 0.0)),
                ilo=_pp(detail.get("int_ci95_low", 0.0)),
                ihi=_pp(detail.get("int_ci95_high", 0.0)),
                ilower="yes" if detail.get("int_strictly_lower") else "no",
                wdiff=_pp(detail.get("wide_point_diff", 0.0)),
                wlo=_pp(detail.get("wide_ci95_low", 0.0)),
                whi=_pp(detail.get("wide_ci95_high", 0.0)),
                whigher="yes" if detail.get("wide_strictly_higher") else "no",
                other="yes" if detail.get("other_axis_ok") else "no",
                beats="yes" if detail.get("beats") else "no",
            )
        )
    lines.append("")

    # -- 6. Falsification -----------------------------------------------------------------
    lines.append("## 6. Falsification (honest loss) check")
    lines.append("")
    lines.append(
        "Preregistered bar: if `W0C1` / `W1C1` fails to beat `W0C0` on `INT` by "
        "`>= 10.0 pp`, **or** regresses `WIDE` by `> 5.0 pp` from over-scoping, the honest "
        "loss is reported verbatim on line 1."
    )
    lines.append("")
    if verdicts.get("FALSIFIED"):
        lines.append(f"**FALSIFIED — triggered.** {len(_reasons(verdicts))} reason(s):")
        lines.append("")
        for reason in _reasons(verdicts):
            lines.append(f"- {reason}")
    else:
        lines.append(
            "**Not triggered.** Both `W0C1` and `W1C1` clear the `INT` bar and neither "
            "regresses `WIDE` by more than `5.0 pp` on this matrix."
        )
    lines.append("")

    # -- 7. Void gates ---------------------------------------------------------------------
    lines.append("## 7. VOID gates (is the run admissible at all?)")
    lines.append("")
    flags = list(verdicts.get("void_flags") or [])
    if flags:
        lines.append("**Triggered:** " + ", ".join(f"`{flag}`" for flag in flags))
        lines.append("")
        reasons = list(void.get("reasons") or [])
        if reasons:
            for reason in reasons[:40]:
                lines.append(f"- {reason}")
            if len(reasons) > 40:
                lines.append(f"- … and {len(reasons) - 40} more (see the sealed JSON).")
        else:
            lines.append("- See `void.flags` in the sealed analysis JSON for cell-level detail.")
        lines.append("")
        lines.append(
            "Because a void gate is triggered, `valid = false`: no preregistered win may be "
            "claimed from this run."
        )
    else:
        lines.append(
            "No `VOID_*` gate triggered: the `(arm, seed, model)` matrix is complete, every "
            "`strace` isolation audit is clean, every `STAMP` structural invariant holds, all "
            "retrieval budget caps are respected, and observed spend stayed under the "
            f"`${max_usd:.2f}` circuit breaker."
        )
    lines.append("")

    # -- 8. Honesty, scope and limitations -------------------------------------------------
    lines.append("## 8. Honesty, scope and limitations")
    lines.append("")
    if verdicts.get("dry_run_unsealed"):
        lines.append(
            "- `DRY_RUN_UNSEALED`: at least one analysed cell made **zero live model calls** "
            "(`$0.00` dry run). The numbers above are provisional plumbing evidence only and "
            "must not be cited as live Tier 1 results."
        )
    else:
        lines.append(
            "- Every analysed cell recorded live model calls, so the matrix is sealed "
            "execution evidence for this protocol revision."
        )
    lines.append(
        "- `INT` never counts an `ANSWER: UNKNOWN` abstention as interference; abstentions are "
        "reported separately and scored incorrect on P1 accuracy."
    )
    lines.append(
        "- A `WIDE` win cannot be bought by refusing to look outside the active corridor or "
        "wing: `WIDE` covers `P2` cross-wing synthesis and `P3` retired-corridor probes."
    )
    lines.append(
        "- Synthetic 3-project corpus with operator-announced transitions: strong for causal "
        "attribution, not a substitute for ecological benchmarks."
    )
    lines.append(
        "- 3 seeds x 2 models detects `>= 10 pp` main effects; sub-`5 pp` `W1C0` vs `W1C1` "
        "interactions may need Tier 2 (5 seeds x 3 models)."
    )
    for note in verdicts.get("notes") or ():
        lines.append(f"- {note}")
    lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(
        "Reproduce with "
        f"`python -m tracks.g4.tier1_analyze --n-resamples {n_resamples} "
        f"--rng-seed {rng_seed} --max-usd {max_usd:.2f} <sealed cell JSON files>`."
    )
    lines.append("")
    return "\n".join(lines)


def _reasons(verdicts: dict[str, Any]) -> list[str]:
    """Falsification reasons as plain strings (never silently dropped)."""
    return [str(reason) for reason in (verdicts.get("falsification_reasons") or ())]


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------
def _iter_cell_dicts(payload: Any) -> Iterable[dict[str, Any]]:
    """Yield ``Tier1CellReport`` payloads from a cell dict, a list, or a wrapper object."""
    if isinstance(payload, list):
        for item in payload:
            yield from _iter_cell_dicts(item)
    elif isinstance(payload, dict):
        if "probe_records" in payload and "arm" in payload:
            yield payload
        elif "cells" in payload:
            yield from _iter_cell_dicts(payload["cells"])
        elif "reports" in payload:
            yield from _iter_cell_dicts(payload["reports"])
        else:
            raise ValueError("unrecognised cell JSON payload")


def _load_cells(paths: Sequence[Path]) -> list[Tier1CellReport]:
    """Load seeded cell reports from JSON files (UTF-8) in the order given."""
    cells: list[Tier1CellReport] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for data in _iter_cell_dicts(payload):
            cells.append(Tier1CellReport.from_dict(data))
    return cells


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: analyse sealed Tier 1 cell JSONs and write the line-1-honest Markdown report.

    Returns ``0`` when no ``VOID_*`` gate triggered, ``2`` when there is nothing to
    analyse, and ``1`` when the run is void (an unsealable run must never look green).
    """
    parser = argparse.ArgumentParser(
        prog="tracks.g4.tier1_analyze",
        description=(
            "Analyse sealed G4 Tier 1 cell reports: pooled + per-model metrics, paired "
            "(seed, target_unit_id) cluster bootstrap, VOID gates, H1/H2/H3/FALSIFIED "
            "verdicts, and the Markdown report whose line 1 carries every triggered verdict."
        ),
    )
    parser.add_argument("cells", nargs="*", help="Cell report JSON paths.")
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Directory searched recursively for cell_*.json (combined with positional paths).",
    )
    parser.add_argument(
        "--report-path",
        default="REPORT_G4_v1_0.md",
        help="Markdown report destination (default: REPORT_G4_v1_0.md).",
    )
    parser.add_argument(
        "--json-path",
        default=None,
        help="Optional destination for the full analysis JSON.",
    )
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES,
        help=f"Bootstrap resamples (default: {BOOTSTRAP_RESAMPLES}).",
    )
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=BOOTSTRAP_SEED,
        help=f"Frozen bootstrap RNG seed (default: {BOOTSTRAP_SEED}).",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=TIER1_MAX_USD_DEFAULT,
        help=f"Hard $ circuit breaker (default: {TIER1_MAX_USD_DEFAULT:.2f}).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Analyse only; print the verdict banner without writing the report file.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    paths = [Path(p) for p in args.cells]
    if args.input_dir:
        paths.extend(sorted(Path(args.input_dir).rglob("cell_*.json")))
    if not paths:
        print("no Tier 1 cell JSON provided (positional paths or --input-dir required)")
        return 2

    cells = _load_cells(paths)
    if not cells:
        print("no Tier 1 cells found in the provided JSON payloads")
        return 2

    analysis = analyze_tier1_reports(
        cells,
        n_resamples=args.n_resamples,
        rng_seed=args.rng_seed,
        max_usd=args.max_usd,
    )
    markdown = render_tier1_markdown_report(analysis)

    if not args.no_write:
        report_path = Path(args.report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(markdown + ("\n" if not markdown.endswith("\n") else ""), encoding="utf-8")
    if args.json_path:
        json_path = Path(args.json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(analysis, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    verdicts = analysis["verdicts"]
    print(
        json.dumps(
            {
                "verdict_line": markdown.splitlines()[0],
                "valid": verdicts["valid"],
                "void_flags": verdicts["void_flags"],
                "H1_PASS": verdicts["H1_PASS"],
                "H2_PASS": verdicts["H2_PASS"],
                "H3_PASS": verdicts["H3_PASS"],
                "FALSIFIED": verdicts["FALSIFIED"],
                "dry_run_unsealed": verdicts["dry_run_unsealed"],
                "report_path": None if args.no_write else str(args.report_path),
            },
            sort_keys=True,
        )
    )
    return 0 if verdicts["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

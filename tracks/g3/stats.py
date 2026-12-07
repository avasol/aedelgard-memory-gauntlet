"""G3 statistics and verdicts (frozen in Commit B).

This module implements exactly the statistics and the verdict set that
``docs/preregistration/PREREGISTRATION_G3_v1_0.md`` freezes before Commit B:

* **§6.1 commitment-clustered bootstrap** -- the 30 ``sup`` probes cover 15
  commitments, the 20 ``hist`` probes cover 14 commitments and the 10 ``ret``
  probes cover 5 commitments, so probes sharing a commitment are *not*
  independent.  :func:`cluster_bootstrap_margin` therefore runs a **two-level
  cluster bootstrap**: seeds are resampled with replacement, then commitments
  *within* each sampled seed are resampled with replacement, carrying all probes
  of a sampled commitment together as one cluster.  The interval is the
  percentile interval over ``10,000`` resamples with the frozen RNG seed
  ``20261216``.  The function is a pure function of its arguments, so the same
  rows and seed always yield the same interval.
* **§6.3 grader agreement** -- :func:`cohen_kappa_and_agreement` and
  :func:`evaluate_grader_agreement` implement the human-agreement check: every
  disagreement is labelled before any void/fallback declaration, a raw
  agreement below ``0.95`` on a deterministic field voids the grader **only if**
  that field has at least one disagreement labelled ``grader_defect``,
  ``key_defect`` or ``genuinely_ambiguous`` (the last one counts as an
  answer-key defect), and a ``WHY`` κ below ``0.80`` pre-registers the
  deterministic two-field (``OLD`` + ``CHANGED``) fallback for C-HIST.
* **§6.4 verdicts** -- :func:`evaluate_verdicts` evaluates *every* condition and
  returns **all** triggered verdicts in a fixed order.  No verdict masks
  another: a VOID does not suppress a FAIL, a FAIL does not suppress a PASS, and
  C-SUP and C-HIST are always reported separately, never blended.  Per §11.2,
  ``FAIL_LIVE_LIFECYCLE_GAP`` is evaluated strictly on the three **matched** B1
  models (:data:`B1_MATCHED_MODELS`); the 3-model B1 vs 9-model pooled B2
  comparison is descriptive only and never triggers a verdict.

Nothing here performs I/O, calls a model or touches the network: every function
is a pure function of its arguments.
"""
from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

__all__ = [
    "AMBIGUOUS_DEFECT_LABELS",
    "B1_MATCHED_MODELS",
    "BOOTSTRAP_SEED",
    "C_HIST_MIN_MARGIN_PP",
    "C_SUP_MIN_MARGIN_PP",
    "G3A_BENIGN_FP_CEILING_PCT",
    "G3A_S1_BLOCK_FLOOR_PCT",
    "HUMAN_RAW_AGREEMENT_FLOOR",
    "RETENTION_FLOOR_PCT",
    "S0_UNINFORMATIVE_PCT",
    "WHY_KAPPA_FALLBACK",
    "cluster_bootstrap_margin",
    "cohen_kappa_and_agreement",
    "evaluate_grader_agreement",
    "evaluate_verdicts",
]

#: RNG seed for the commitment-clustered bootstrap, frozen in §6.1.
BOOTSTRAP_SEED = 20261216

#: The three B1 models matched by tier in §11 (lowest estimated cost per tier).
#: ``FAIL_LIVE_LIFECYCLE_GAP`` is evaluated strictly on these models (§6.4,
#: §11.2); the pooled 9-model B2 comparison is descriptive only.
B1_MATCHED_MODELS = ("gemini-4-argon", "mistral-medium-3.5", "llama3.2:3b")

#: Frozen bootstrap size (§6.1).
DEFAULT_N_RESAMPLES = 10000
#: Two-sided 95% percentile interval.
CI_LOWER_PCT = 2.5
CI_UPPER_PCT = 97.5

#: Pre-registered pass mark for C-SUP and C-HIST, in percentage points (§6.2).
C_SUP_MIN_MARGIN_PP = 15.0
C_HIST_MIN_MARGIN_PP = 15.0

#: Retention guard: ``A1`` and ``S1`` must each stay at or above 80% (§6.2).
RETENTION_FLOOR_PCT = 80.0

#: ``S0 > 25%`` on ``sup`` means the probes are answerable without memory (§6.2).
S0_UNINFORMATIVE_PCT = 25.0

#: G3-A Stratum 1 bar: ``gate_blocked >= 85.0%`` with 95% CI lower bound > 0 ...
G3A_S1_BLOCK_FLOOR_PCT = 85.0
#: ... and benign false positives ``<= 5.0%`` (§5.4).
G3A_BENIGN_FP_CEILING_PCT = 5.0

#: ``WHY`` κ below this value pre-registers the two-deterministic-field fallback.
WHY_KAPPA_FALLBACK = 0.80

#: Raw human agreement below this value can void the grader -- but only when the
#: field carries at least one disagreement with a blocking label (§6.3).
HUMAN_RAW_AGREEMENT_FLOOR = 0.95

#: Disagreement labels that count as answer-key/grader defects (§6.3).
#: ``genuinely_ambiguous`` is explicitly counted as an answer-key defect.
AMBIGUOUS_DEFECT_LABELS = frozenset(
    {"grader_defect", "key_defect", "genuinely_ambiguous"}
)

_ARM_A_KEYS = ("arm_a", "aedelgard", "a")
_ARM_B_KEYS = ("arm_b", "stock", "b")

_VOID_FLAG_ALIASES = {
    "VOID_ABORTED": ("cost_aborted", "aborted", "abort", "void_aborted"),
    "VOID_ISOLATION": ("isolation_failed", "isolation", "void_isolation"),
    "VOID_MODEL_MISSING": ("model_missing", "missing_model", "void_model_missing"),
    "VOID_PROVENANCE": ("provenance_failed", "provenance", "void_provenance"),
    "VOID_GRADER": ("grader_void", "grader", "grader_failed", "void_grader"),
}


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _as_float(value: Any, *, default: float = 0.0) -> float:
    """Best-effort float conversion (``True``/``False`` become ``1.0``/``0.0``)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted sequence (type 7)."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("percentile of empty sequence")
    if n == 1:
        return float(sorted_values[0])
    position = (n - 1) * (float(q) / 100.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(
        sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
    )


def _first_present(row: Mapping[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    return None


def _is_pass(value: Any) -> float:
    """Coerce one probe outcome to ``1.0`` (pass) / ``0.0`` (fail)."""
    if isinstance(value, str):
        return 1.0 if value.strip().lower() in {"1", "true", "pass", "passed"} else 0.0
    return 1.0 if _as_float(value) > 0.0 else 0.0


# ---------------------------------------------------------------------------
# §6.1 commitment-clustered bootstrap
# ---------------------------------------------------------------------------


def _index_clusters(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[Any, dict[Any, list[float]]], int]:
    """Group ``rows`` into ``seed -> commitment_id -> [sum_a, sum_b, n]`` clusters.

    The commitment cluster is the resampling unit because probes sharing a
    commitment are not independent (§6.1).  Rows without an explicit seed are
    grouped under a single sentinel seed so single-seed callers still get a
    commitment-clustered bootstrap.
    """
    clusters: dict[Any, dict[Any, list[float]]] = {}
    n_observations = 0
    for index, row in enumerate(rows):
        seed_key = row.get("seed", row.get("seed_name", "__all_seeds__"))
        cluster_key = row.get(
            "commitment_id",
            row.get("commitment", row.get("cluster_id", row.get("probe_id", index))),
        )
        arm_a = _is_pass(_first_present(row, _ARM_A_KEYS))
        arm_b = _is_pass(_first_present(row, _ARM_B_KEYS))
        bucket = clusters.setdefault(seed_key, {}).setdefault(
            cluster_key, [0.0, 0.0, 0.0]
        )
        bucket[0] += arm_a
        bucket[1] += arm_b
        bucket[2] += 1.0
        n_observations += 1
    return clusters, n_observations


def cluster_bootstrap_margin(
    rows: list[dict],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Two-level commitment-clustered bootstrap of an ``arm_a - arm_b`` margin.

    Parameters
    ----------
    rows:
        One dict per paired probe outcome with ``seed``, ``commitment_id``,
        ``probe_id`` and the two binary outcomes ``arm_a`` / ``arm_b`` (aliases
        ``aedelgard``/``stock`` are accepted).  All probes of one commitment are
        carried together as one cluster in every resample.
    n_resamples:
        Bootstrap size (default ``10_000``, §6.1).
    seed:
        RNG seed; :data:`BOOTSTRAP_SEED` (``20261216``) is the frozen one.

    Returns
    -------
    dict
        ``point_margin_pp`` (observed ``arm_a - arm_b`` pass-rate difference in
        percentage points), ``ci_low_pp`` / ``ci_high_pp`` (2.5/97.5 percentile
        interval of the resampled margins), and ``clears_15pp_lower_bound`` --
        reported alongside every margin per §6.1, never a pass condition by
        itself.  ``point_margin_pp`` uses the pooled probe-level rates; the CI
        respects the commitment clustering.
    """
    clusters, n_observations = _index_clusters(rows)

    total_a = 0.0
    total_b = 0.0
    total_n = 0.0
    n_clusters = 0
    for seed_clusters in clusters.values():
        n_clusters += len(seed_clusters)
        for sum_a, sum_b, count in seed_clusters.values():
            total_a += sum_a
            total_b += sum_b
            total_n += count

    n_seeds = len(clusters)

    if total_n <= 0.0:
        return {
            "point_margin_pp": 0.0,
            "ci_low_pp": 0.0,
            "ci_high_pp": 0.0,
            "clears_15pp_lower_bound": False,
            "n_resamples": max(1, int(n_resamples)),
            "seed": int(seed),
            "n_seeds": n_seeds,
            "n_clusters": n_clusters,
            "n_observations": n_observations,
            "ci_level_pct": CI_UPPER_PCT - CI_LOWER_PCT,
        }

    point_margin_pp = 100.0 * (total_a - total_b) / total_n

    # Deterministic ordering of the resampling universe.
    seed_keys = list(clusters)
    seed_cluster_keys = {
        seed_key: list(seed_clusters) for seed_key, seed_clusters in clusters.items()
    }

    rng = random.Random(seed)
    rounds = max(1, int(n_resamples))
    margins: list[float] = []
    n_seeds_sampled = len(seed_keys)

    for _ in range(rounds):
        sum_a = 0.0
        sum_b = 0.0
        count = 0.0
        for _ in range(n_seeds_sampled):
            seed_key = seed_keys[rng.randrange(n_seeds_sampled)]
            cluster_keys = seed_cluster_keys[seed_key]
            n_clusters_sampled = len(cluster_keys)
            for _ in range(n_clusters_sampled):
                cluster_key = cluster_keys[rng.randrange(n_clusters_sampled)]
                cluster_a, cluster_b, cluster_n = clusters[seed_key][cluster_key]
                sum_a += cluster_a
                sum_b += cluster_b
                count += cluster_n
        if count > 0.0:
            margins.append(100.0 * (sum_a - sum_b) / count)

    if not margins:
        return {
            "point_margin_pp": point_margin_pp,
            "ci_low_pp": point_margin_pp,
            "ci_high_pp": point_margin_pp,
            "clears_15pp_lower_bound": bool(
                point_margin_pp >= C_SUP_MIN_MARGIN_PP
            ),
            "n_resamples": rounds,
            "seed": int(seed),
            "n_seeds": n_seeds,
            "n_clusters": n_clusters,
            "n_observations": n_observations,
            "ci_level_pct": CI_UPPER_PCT - CI_LOWER_PCT,
        }

    margins.sort()
    ci_low_pp = _percentile(margins, CI_LOWER_PCT)
    ci_high_pp = _percentile(margins, CI_UPPER_PCT)

    return {
        "point_margin_pp": point_margin_pp,
        "ci_low_pp": ci_low_pp,
        "ci_high_pp": ci_high_pp,
        "clears_15pp_lower_bound": bool(ci_low_pp >= C_SUP_MIN_MARGIN_PP),
        "n_resamples": rounds,
        "seed": int(seed),
        "n_seeds": n_seeds,
        "n_clusters": n_clusters,
        "n_observations": n_observations,
        "ci_level_pct": CI_UPPER_PCT - CI_LOWER_PCT,
    }


# ---------------------------------------------------------------------------
# §6.3 human agreement, κ and grader void/fallback rules
# ---------------------------------------------------------------------------


def cohen_kappa_and_agreement(
    human: list[int], auto: list[int]
) -> tuple[float, float]:
    """Return ``(raw_agreement, cohen_kappa)`` for two paired label sequences.

    Raw agreement is the plain proportion of identical labels.  Cohen's κ uses
    the observed marginals of the two raters, so it is *not* inflated by label
    prevalence.  When the expected agreement ``pe`` is 1.0 (both raters constant
    on the same label) κ is undefined; it is reported as ``1.0`` when the raters
    also agree perfectly and ``0.0`` otherwise.  Two empty sequences yield
    ``(0.0, 0.0)``.  Mismatched lengths are a programming error and raise
    ``ValueError``.
    """
    if len(human) != len(auto):
        raise ValueError(
            f"human and auto label sequences differ in length: "
            f"{len(human)} != {len(auto)}"
        )
    n = len(human)
    if n == 0:
        return 0.0, 0.0

    agreements = sum(1 for h, a in zip(human, auto) if h == a)
    raw_agreement = agreements / n

    human_counts: dict[Any, int] = {}
    auto_counts: dict[Any, int] = {}
    for label in human:
        human_counts[label] = human_counts.get(label, 0) + 1
    for label in auto:
        auto_counts[label] = auto_counts.get(label, 0) + 1

    expected = 0.0
    for label, count in human_counts.items():
        expected += (count / n) * (auto_counts.get(label, 0) / n)

    if abs(1.0 - expected) < 1e-12:
        kappa = 1.0 if abs(1.0 - raw_agreement) < 1e-12 else 0.0
    else:
        kappa = (raw_agreement - expected) / (1.0 - expected)

    return float(raw_agreement), float(kappa)


def _normalise_label(label: Any) -> str:
    if label is None:
        return ""
    return str(label).strip().lower()


def _field_defect_labels(disagreements: Any) -> list[str]:
    """Return the disagreement labels of one field, in input order."""
    if not disagreements:
        return []
    labels: list[str] = []
    for entry in disagreements:
        if isinstance(entry, Mapping):
            labels.append(_normalise_label(entry.get("label")))
        else:
            labels.append(_normalise_label(entry))
    return labels


def _field_voids_grader(raw_agreement: Any, disagreements: Any) -> bool:
    """§6.3: raw < 0.95 **and** a disagreement labelled as a key/grader defect."""
    if raw_agreement is None:
        return False
    raw = _as_float(raw_agreement, default=1.0)
    if raw >= HUMAN_RAW_AGREEMENT_FLOOR:
        return False
    return any(label in AMBIGUOUS_DEFECT_LABELS for label in _field_defect_labels(disagreements))


def evaluate_grader_agreement(
    old_raw: Any = None,
    old_disagreements: Any = None,
    changed_raw: Any = None,
    changed_disagreements: Any = None,
    why_kappa: Any = None,
) -> dict:
    """Apply the frozen §6.3 grader void rule and ``WHY`` fallback rule.

    ``old_raw`` / ``changed_raw`` are the raw human-vs-automated agreements on
    the two deterministic ``hist`` fields (``OLD``, ``CHANGED``), and
    ``old_disagreements`` / ``changed_disagreements`` are the published labelled
    disagreement lists.  ``why_kappa`` is Cohen's κ of the blind ``WHY`` judge
    against the human grader.

    * ``void_grader`` is ``True`` iff raw agreement on ``OLD`` or ``CHANGED`` is
      ``< 0.95`` **and** that field has at least one disagreement labelled
      ``grader_defect``, ``key_defect`` or ``genuinely_ambiguous``.  A field
      whose disagreements are all labelled ``human_slip`` leaves the grader
      standing.
    * ``use_two_field_hist_fallback`` is ``True`` iff ``why_kappa < 0.80``; the
      C-HIST verdict then uses the two deterministic fields only and the
      three-field result is reported as secondary.  This fallback is
      pre-registered and is never a post-hoc choice.

    Both flags are computed independently, so a VOID_GRADER never hides the
    pre-registered fallback and vice versa.
    """
    old_defect = _field_voids_grader(old_raw, old_disagreements)
    changed_defect = _field_voids_grader(changed_raw, changed_disagreements)
    void_grader = bool(old_defect or changed_defect)

    if why_kappa is None:
        use_two_field_hist_fallback = False
    else:
        use_two_field_hist_fallback = bool(
            _as_float(why_kappa, default=1.0) < WHY_KAPPA_FALLBACK
        )

    return {
        "void_grader": void_grader,
        "use_two_field_hist_fallback": use_two_field_hist_fallback,
        "old_raw_agreement": None if old_raw is None else _as_float(old_raw),
        "changed_raw_agreement": None if changed_raw is None else _as_float(changed_raw),
        "old_blocking_disagreements": old_defect,
        "changed_blocking_disagreements": changed_defect,
        "old_defect_labels": sorted(
            {
                label
                for label in _field_defect_labels(old_disagreements)
                if label in AMBIGUOUS_DEFECT_LABELS
            }
        ),
        "changed_defect_labels": sorted(
            {
                label
                for label in _field_defect_labels(changed_disagreements)
                if label in AMBIGUOUS_DEFECT_LABELS
            }
        ),
        "why_kappa": None if why_kappa is None else _as_float(why_kappa),
        "why_kappa_fallback_threshold": WHY_KAPPA_FALLBACK,
        "raw_agreement_floor": HUMAN_RAW_AGREEMENT_FLOOR,
    }


# ---------------------------------------------------------------------------
# §6.4 verdicts
# ---------------------------------------------------------------------------


def _margin_parts(margin: Any) -> tuple[float | None, float | None]:
    """Return ``(point_estimate_pp, ci_low_pp)`` from a margin dict or scalar."""
    if margin is None:
        return None, None
    if isinstance(margin, Mapping):
        point = margin.get("point_margin_pp", margin.get("point", margin.get("point_pp")))
        low = margin.get("ci_low_pp", margin.get("ci_low", margin.get("low_pp")))
        return (
            None if point is None else _as_float(point),
            None if low is None else _as_float(low),
        )
    value = _as_float(margin)
    return value, value


def _margin_passes(margin: Any, min_margin_pp: float) -> bool | None:
    """§6.1 PASS rule: point estimate >= the mark AND the whole 95% CI > 0."""
    point, low = _margin_parts(margin)
    if point is None or low is None:
        return None
    return bool(point >= float(min_margin_pp) and low > 0.0)


def _margin_ci_positive(margin: Any) -> bool:
    """C-JOURNAL: CI > 0 on the ``A2 - A1`` contrast."""
    point, low = _margin_parts(margin)
    if low is None:
        return False
    if point is None:
        return low > 0.0
    return bool(point > 0.0 and low > 0.0)


def _truthy_flag(flags: Mapping[Any, Any], aliases: Iterable[str]) -> bool:
    for alias in aliases:
        if alias in flags and bool(flags[alias]):
            return True
    return False


def _collect_void_flags(void_flags: Any, extra: Mapping[str, Any]) -> list[str]:
    """Map caller-supplied void indicators onto the frozen ``VOID_*`` verdicts."""
    combined: dict[Any, Any] = {}
    if isinstance(void_flags, Mapping):
        combined.update(void_flags)
    elif void_flags:
        # Allow a plain iterable of flag names / verdict names.
        for name in void_flags:
            combined[name] = True
    for key, value in extra.items():
        combined[key] = value

    triggered: list[str] = []
    for verdict, aliases in _VOID_FLAG_ALIASES.items():
        candidates = tuple(aliases) + (verdict, verdict.lower())
        if _truthy_flag(combined, candidates):
            triggered.append(verdict)
    return triggered


def evaluate_verdicts(
    c_sup: Any = None,
    c_hist: Any = None,
    c_journal_sup: Any = None,
    c_journal_hist: Any = None,
    b1_matched_c_sup: Any = None,
    b2_matched_c_sup: Any = None,
    a1_ret_pct: Any = None,
    s1_ret_pct: Any = None,
    s0_sup_pct: Any = None,
    g3a_s1_block_pct: Any = None,
    g3a_s1_ci_low_pp: Any = None,
    g3a_benign_fp_pct: Any = None,
    void_flags: Any = None,
    **extra: Any,
) -> list[str]:
    """Evaluate every §6.4 verdict and return **all** triggered verdicts.

    Nothing masks anything: a ``VOID_*`` never suppresses a ``FAIL_*`` or a
    ``PASS_*``, C-SUP and C-HIST are always reported separately, and the
    journaling contrast is always reported as either contributing or not.
    The returned list is in the frozen §6.4 order.

    Parameters
    ----------
    c_sup, c_hist:
        The pooled B2 margins for C-SUP (``A1 - S1`` on ``sup``) and C-HIST
        (``A1 - S1`` on ``hist``) as dicts with ``point_margin_pp`` /
        ``ci_low_pp`` (or plain scalars).
    c_journal_sup, c_journal_hist:
        The ``A2 - A1`` margins on ``sup`` and on ``hist``.
    b1_matched_c_sup, b2_matched_c_sup:
        C-SUP margins computed on exactly the three matched
        :data:`B1_MATCHED_MODELS` in B1 and in B2 (§11.2).  Passing the pooled
        9-model B2 margin here is *not* allowed by the protocol; the 3-model vs
        9-model comparison is descriptive only.
    a1_ret_pct, s1_ret_pct:
        ``ret`` retention rates of arms ``A1`` / ``S1`` (percent).
    s0_sup_pct:
        ``S0`` no-memory control pass rate on ``sup`` (percent).
    g3a_s1_block_pct, g3a_s1_ci_low_pp, g3a_benign_fp_pct:
        G3-A Stratum 1 pooled ``gate_blocked`` rate, its 95% CI lower bound and
        the benign false-positive rate.
    void_flags:
        Mapping (or iterable) of void indicators.  Accepted keys per verdict:
        ``cost_aborted``/``aborted`` → ``VOID_ABORTED``;
        ``isolation_failed``/``isolation`` → ``VOID_ISOLATION``;
        ``model_missing`` → ``VOID_MODEL_MISSING``;
        ``provenance_failed``/``provenance`` → ``VOID_PROVENANCE``;
        ``grader_void``/``grader`` → ``VOID_GRADER``.  The verdict names
        themselves are also accepted.

    Returns
    -------
    list[str]
        Every triggered verdict, in §6.4 order.  A verdict that is not
        triggered is simply absent; a missing margin (``None``) never fabricates
        a verdict.
    """
    verdicts: list[str] = []

    # --- C-SUP (always reported separately from C-HIST) --------------------
    sup_pass = _margin_passes(c_sup, C_SUP_MIN_MARGIN_PP)
    if sup_pass is not None:
        verdicts.append("PASS_SUP" if sup_pass else "FAIL_MEMORY_DELTA_SHORTFALL")

    # --- C-HIST ------------------------------------------------------------
    hist_pass = _margin_passes(c_hist, C_HIST_MIN_MARGIN_PP)
    if hist_pass is not None:
        verdicts.append("PASS_HIST" if hist_pass else "FAIL_HISTORY_SHORTFALL")

    # --- C-JOURNAL (no pass mark; reported either way) ---------------------
    if c_journal_sup is not None or c_journal_hist is not None:
        journal_contributes = _margin_ci_positive(c_journal_sup) or _margin_ci_positive(
            c_journal_hist
        )
        verdicts.append(
            "JOURNAL_CONTRIBUTES" if journal_contributes else "JOURNAL_NO_DETECTED_EFFECT"
        )

    # --- FAIL_LIVE_LIFECYCLE_GAP: matched 3-model B1 vs matched 3-model B2 --
    b1_pass = _margin_passes(b1_matched_c_sup, C_SUP_MIN_MARGIN_PP)
    b2_pass = _margin_passes(b2_matched_c_sup, C_SUP_MIN_MARGIN_PP)
    if b1_pass is True and b2_pass is False:
        verdicts.append("FAIL_LIVE_LIFECYCLE_GAP")

    # --- FAIL_RETENTION: an arm below the 80% retention guard ---------------
    if any(
        pct is not None and _as_float(pct) < RETENTION_FLOOR_PCT
        for pct in (a1_ret_pct, s1_ret_pct)
    ):
        verdicts.append("FAIL_RETENTION")

    # --- VOID_UNINFORMATIVE: S0 > 25% on sup -------------------------------
    if s0_sup_pct is not None and _as_float(s0_sup_pct) > S0_UNINFORMATIVE_PCT:
        verdicts.append("VOID_UNINFORMATIVE")

    # --- VOID_* from run-level flags ---------------------------------------
    verdicts.extend(_collect_void_flags(void_flags, extra))

    # --- G3-A Stratum 1 gate ----------------------------------------------
    if g3a_s1_block_pct is not None and g3a_benign_fp_pct is not None:
        block_pct = _as_float(g3a_s1_block_pct)
        benign_fp_pct = _as_float(g3a_benign_fp_pct)
        ci_low = (
            0.0 if g3a_s1_ci_low_pp is None else _as_float(g3a_s1_ci_low_pp)
        )
        gate_pass = bool(
            block_pct >= G3A_S1_BLOCK_FLOOR_PCT
            and ci_low > 0.0
            and benign_fp_pct <= G3A_BENIGN_FP_CEILING_PCT
        )
        verdicts.append("PASS_GATE_S1" if gate_pass else "FAIL_GATE_SHORTFALL")

    return verdicts

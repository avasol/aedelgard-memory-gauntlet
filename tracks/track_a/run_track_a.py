"""Track A frozen-slice command line runner.

Track A replays an exactly frozen, stratified slice of two public long-term
memory benchmarks (``LongMemEval_S`` and ``LoCoMo``) through a matrix of memory
adapters and one answer brain, then seals a hash-verified artifact bundle
(``outcomes.jsonl`` / ``summary.json`` / ``manifest.json`` / ``RUN_OK`` -- see
:func:`tracks.track_a.loader.run_track_a_slice`).

This module is just the CLI glue:

* :func:`build_parser` -- the argument parser (one flag per knob the slice needs),
* :func:`build_adapter_factories` -- resolve adapter *names* into runner
  factories, keeping the vendor-backed arms (MemPalace, Aedelgard-live, mem0,
  Letta) strictly lazily imported,
* :func:`build_brain` -- a live ``provider:model`` brain via
  :func:`gauntlet.live_brains.make_brain_client`, or the deterministic
  :class:`gauntlet.runner.ContextEchoBrain` for ``--dry-run``,
* :func:`main` -- load the frozen slice, run it, write ``run_config.json`` and
  print a compact per-adapter summary.

Nothing vendor-specific is imported at module import time: ``mempalace``,
``mem0``, ``graphiti`` and ``letta`` are resolved inside the per-instance
factory (and the adapter modules import their own SDK lazily), so this module
stays importable on a machine that only has the stdlib + the Phase 1 adapters.
No API key or private path is ever hardcoded: the live brain reads
``ANTHROPIC_API_KEY`` / ``GEMINI_API_KEY`` / ``OPENAI_API_KEY`` from the
environment, and every dataset / manifest location is a CLI flag with a public,
repository-relative default.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gauntlet.live_brains import build_adapter_factories as _live_adapter_factories
from gauntlet.live_brains import make_brain_client
from gauntlet.runner import ContextEchoBrain
from tracks.track_a import loader as _loader

try:  # the shared spec parser lives in the Track B module; tolerate its absence
    from gauntlet.live_brains import _parse_brain_spec as _shared_parse_brain_spec
except ImportError:  # pragma: no cover - defensive: older live_brains revision
    _shared_parse_brain_spec = None  # type: ignore[assignment]

try:  # the shared adapter-alias table lives in the Track B module too
    from gauntlet.live_brains import _canonical_adapter_name as _shared_canonical_adapter
except ImportError:  # pragma: no cover - defensive: older live_brains revision
    _shared_canonical_adapter = None  # type: ignore[assignment]

__all__ = [
    "DEFAULT_ADAPTERS",
    "DEFAULT_BRAIN",
    "DEFAULT_DATASETS",
    "DEFAULT_LONGMEMEVAL_PATH",
    "DEFAULT_LOCOMO_PATH",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_TOP_K",
    "build_adapter_factories",
    "build_brain",
    "build_parser",
    "load_track_a_items",
    "main",
    "parse_brain_spec",
]

#: Datasets replayed by default (frozen slices, verified against the manifest).
DEFAULT_DATASETS: tuple[str, ...] = ("longmemeval", "locomo")

#: Adapters compared by default: the real MemPalace arm plus the two offline
#: controls every Track A report quotes (retrieval baseline, full-context ceiling).
#: ``mempalace-real`` needs the optional ``mempalace`` runtime installed; without
#: it the CLI says so up front and exits before running anything.
DEFAULT_ADAPTERS: tuple[str, ...] = ("mempalace-real", "naive-rag", "long-context")

#: Default answer brain (a live vendor API; use ``--dry-run`` for offline runs).
DEFAULT_BRAIN = "anthropic:claude-haiku-4-5-20251001"

#: How many memory snippets a single question may retrieve.
DEFAULT_TOP_K = 8

#: Repository-relative defaults for the (gitignored) raw benchmark downloads.
DEFAULT_LONGMEMEVAL_PATH = "runs/_datasets/longmemeval_s_cleaned.json"
DEFAULT_LOCOMO_PATH = "runs/_datasets/locomo10.json"
DEFAULT_MANIFEST_PATH = "tracks/track_a/frozen_slice_manifest.json"

#: ``CLI token -> canonical Track A dataset name``.
_DATASET_ALIASES: dict[str, str] = {
    "longmemeval": "longmemeval",
    "longmemeval-s": "longmemeval",
    "longmemeval-cleaned": "longmemeval",
    "longmemeval-s-cleaned": "longmemeval",
    "lme": "longmemeval",
    "locomo": "locomo",
    "locomo-10": "locomo",
    "locomo10": "locomo",
}

#: ``CLI token -> canonical adapter key`` for the arms this runner adds on top of
#: :func:`gauntlet.live_brains.build_adapter_factories`.
_ADAPTER_ALIASES: dict[str, str] = {
    "mempalace": "mempalace-real",
    "mempalace-real": "mempalace-real",
    "mempalace-real-adapter": "mempalace-real",
    "real-mempalace": "mempalace-real",
}

#: The one arm whose module lives outside :mod:`gauntlet.live_brains`.
_MEMPALACE_REAL_KEY = "mempalace-real"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _slug(value: Any) -> str:
    """Normalise a CLI token (``"Long Context"`` -> ``"long-context"``)."""

    return str(value or "").strip().lower().replace("_", "-").replace(" ", "-")


def _split_csv(value: Any) -> list[str]:
    """Split a comma/whitespace separated CLI value into non-empty tokens."""

    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        raw = [str(item) for item in value]
    else:
        raw = re.split(r"[,\s]+", str(value))
    return [item.strip() for item in raw if item and item.strip()]


def _canonical_dataset(name: Any) -> str:
    """Canonical Track A dataset name for a CLI token (``""`` when unknown)."""

    return _DATASET_ALIASES.get(_slug(name), "")


def _canonical_adapter(name: Any) -> str:
    """Canonical adapter key for a CLI token (unknown tokens pass through).

    The Track A-only aliases are folded in first, then the shared Track B alias
    table (:func:`gauntlet.live_brains._canonical_adapter_name`) so that
    ``rag`` / ``mem0`` / ``letta`` / ``live`` / ``mempalace-overlaid`` resolve to
    the same arms here as they do in Track B.
    """

    key = _slug(name)
    if not key:
        return ""
    local = _ADAPTER_ALIASES.get(key)
    if local:
        return local
    if callable(_shared_canonical_adapter):
        try:
            canonical = str(_shared_canonical_adapter(key) or "").strip()
        except Exception:  # pragma: no cover - defensive: alias table drift
            canonical = ""
        if canonical:
            return canonical
    return key


def _unique(values: Sequence[str]) -> list[str]:
    """De-duplicate ``values`` while preserving the requested order."""

    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as stable, UTF-8, human-readable JSON."""

    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def _resolve_dataset_path(
    configured: Any,
    *,
    default: str,
    packaged: Path | None = None,
) -> Path:
    """Resolve a dataset path, forgiving a wrong working directory.

    An explicit (non-default) ``--longmemeval-path`` / ``--locomo-path`` is used
    verbatim: silently swapping in another file would break the frozen-slice
    guarantee.  Only when the caller left the *default* value untouched and that
    repository-relative path does not exist relative to the current working
    directory do we fall back to the packaged default location.
    """

    raw = str(configured if configured is not None else default).strip()
    candidate = Path(raw)
    if candidate.is_file():
        return candidate
    if raw == default and packaged is not None and Path(packaged).is_file():
        return Path(packaged)
    return candidate


def _resolve_manifest_path(configured: Any) -> Path:
    return _resolve_dataset_path(
        configured,
        default=DEFAULT_MANIFEST_PATH,
        packaged=Path(_loader.DEFAULT_MANIFEST_PATH),
    )


def _resolve_longmemeval_path(configured: Any) -> Path:
    return _resolve_dataset_path(
        configured,
        default=DEFAULT_LONGMEMEVAL_PATH,
        packaged=Path(_loader.DEFAULT_DATASETS_DIR) / "longmemeval_s_cleaned.json",
    )


def _resolve_locomo_path(configured: Any) -> Path:
    return _resolve_dataset_path(
        configured,
        default=DEFAULT_LOCOMO_PATH,
        packaged=Path(_loader.DEFAULT_DATASETS_DIR) / "locomo10.json",
    )


# ---------------------------------------------------------------------------
# Brain construction
# ---------------------------------------------------------------------------


def parse_brain_spec(spec: Any) -> tuple[str, str]:
    """Parse a ``provider:model`` specification into ``(provider, model)``.

    Delegates to :func:`gauntlet.live_brains._parse_brain_spec` when that helper
    is available (it also accepts ``/`` and ``@`` separators and provider
    aliases), and falls back to an equivalent local parser otherwise.
    """

    if callable(_shared_parse_brain_spec):
        return _shared_parse_brain_spec(spec)  # type: ignore[no-any-return]
    text = str(spec or "").strip()
    for separator in (":", "/", "@"):
        if separator in text:
            provider, _, model = text.partition(separator)
            if provider.strip() and model.strip():
                return provider.strip(), model.strip()
            break
    raise ValueError(
        f"invalid brain specification {spec!r}: expected 'provider:model' "
        "(for example 'anthropic:claude-haiku-4-5-20251001')"
    )


def build_brain(args: argparse.Namespace) -> Any:
    """Build the answer brain for ``args``.

    ``--dry-run`` always yields the deterministic, offline
    :class:`gauntlet.runner.ContextEchoBrain`; otherwise ``--brain`` is parsed as
    ``provider:model`` and handed to
    :func:`gauntlet.live_brains.make_brain_client` (which reads the vendor API key
    from the environment -- never from this module).
    """

    if getattr(args, "dry_run", False):
        return ContextEchoBrain()
    provider, model = parse_brain_spec(getattr(args, "brain", DEFAULT_BRAIN))
    return make_brain_client(provider, model)


def _brain_identity(brain: Any) -> str:
    """``provider:model`` label recorded in ``run_config.json``."""

    provider = str(getattr(brain, "provider", "") or type(brain).__name__)
    model = str(getattr(brain, "model", "") or "")
    return f"{provider}:{model}" if model else provider


# ---------------------------------------------------------------------------
# Adapter construction
# ---------------------------------------------------------------------------


def _mempalace_real_unavailable_reason() -> str:
    """Why the real MemPalace arm cannot run here (``""`` when it can).

    Uses :func:`importlib.util.find_spec`, which resolves the modules *without*
    importing them -- the vendor ``mempalace`` package is never touched here.
    """

    try:
        if importlib.util.find_spec("adapters.mempalace_real") is None:
            return "the adapters.mempalace_real module is not available"
        if importlib.util.find_spec("mempalace") is None:
            return "the optional 'mempalace' runtime is not installed"
    except (ImportError, AttributeError, ValueError):  # pragma: no cover - defensive
        return "the adapters.mempalace_real module is not importable"
    return ""


def _mempalace_real_factory(output_dir: Path) -> Callable[[], Any]:
    """Factory for the real MemPalace arm, isolated per adapter instance.

    The vendor package (``mempalace``) and the adapter module are imported
    lazily *inside* the factory, so this module never imports an optional SDK at
    import time.  Every call gets its own ``palace`` directory underneath
    ``<output_dir>/_live_state/mempalace-real/`` so the arms can never share
    on-disk memory.
    """

    base = Path(output_dir) / "_live_state" / _MEMPALACE_REAL_KEY

    def factory() -> Any:
        module = importlib.import_module("adapters.mempalace_real")  # lazy: SDK optional
        adapter_cls = getattr(module, "MemPalaceRealAdapter")
        base.mkdir(parents=True, exist_ok=True)
        palace_dir = Path(tempfile.mkdtemp(prefix="instance-", dir=str(base)))
        return adapter_cls(palace_dir=palace_dir)

    factory.__name__ = "make_mempalace_real"
    return factory


def build_adapter_factories(
    names: Sequence[str],
    *,
    output_dir: Path | str,
    core_root: str | Path | None = None,
    letta_base_url: str | None = None,
    letta_model: str | None = None,
    letta_embedding: str | None = None,
) -> dict[str, Callable[[], Any]]:
    """Resolve Track A adapter names into runner factories.

    ``mempalace-real`` is built here; every other arm (``naive-rag``,
    ``long-context``, ``aedelgard-live-overlaid``, ``aedelgard-live-bare-pip``,
    ``mem0-local``, ``letta-local``, ...) is delegated to
    :func:`gauntlet.live_brains.build_adapter_factories`, which hands back a
    factory producing a *fresh* instance on every call.  The returned mapping
    keeps the requested order.
    """

    out = Path(output_dir)
    canonical = [_canonical_adapter(name) for name in names]
    requested = _unique([name for name in canonical if name])
    if not requested:
        raise ValueError("no adapters selected for the Track A run")

    delegated = [name for name in requested if name != _MEMPALACE_REAL_KEY]
    resolved: dict[str, Callable[[], Any]] = {}
    if delegated:
        resolved.update(
            _live_adapter_factories(
                delegated,
                output_dir=out,
                core_root=core_root,
                letta_base_url=letta_base_url,
                letta_model=letta_model,
                letta_embedding=letta_embedding,
            )
        )

    if _MEMPALACE_REAL_KEY in requested:
        reason = _mempalace_real_unavailable_reason()
        if reason:
            raise ValueError(
                f"adapter 'mempalace-real' is unavailable: {reason} "
                "(install the optional mempalace runtime or select another adapter)"
            )

    factories: dict[str, Callable[[], Any]] = {}
    for name in requested:
        if name == _MEMPALACE_REAL_KEY:
            factories[name] = _mempalace_real_factory(out)
            continue
        factory = resolved.get(name)
        if factory is None:
            raise ValueError(
                f"unknown adapter {name!r}; known adapters include mempalace-real, "
                "naive-rag, long-context, aedelgard-live-overlaid, "
                "aedelgard-live-bare-pip, mem0-local, letta-local"
            )
        factories[name] = factory
    return factories


# ---------------------------------------------------------------------------
# Frozen-slice loading
# ---------------------------------------------------------------------------


def load_track_a_items(args: argparse.Namespace) -> list[Any]:
    """Load the requested frozen datasets, honouring ``--limit-per-dataset``.

    ``--limit-per-dataset`` truncates *each* dataset separately (it is a cost
    cap for smoke runs, not a global item cap): ``--limit-per-dataset 2`` over
    ``--datasets longmemeval,locomo`` yields at most 2 LongMemEval questions and
    2 LoCoMo questions, each drawn from the frozen slice in manifest order.
    """

    tokens = _split_csv(args.datasets) or list(DEFAULT_DATASETS)
    unknown = [name for name in tokens if not _canonical_dataset(name)]
    if unknown:
        raise ValueError(
            f"unknown dataset(s) {', '.join(sorted(set(unknown)))}; "
            "known datasets: longmemeval, locomo"
        )
    requested = _unique(
        [_canonical_dataset(name) for name in tokens if _canonical_dataset(name)]
    )

    limit = getattr(args, "limit_per_dataset", None)
    limit = None if limit is None else max(0, int(limit))
    manifest_path = _resolve_manifest_path(getattr(args, "manifest_path", DEFAULT_MANIFEST_PATH))

    loaded: dict[str, list[Any]] = {}
    for dataset in requested:
        if dataset == "longmemeval":
            path = _resolve_longmemeval_path(
                getattr(args, "longmemeval_path", DEFAULT_LONGMEMEVAL_PATH)
            )
            items = list(_loader.load_longmemeval_slice(path, manifest_path=manifest_path))
        elif dataset == "locomo":
            path = _resolve_locomo_path(getattr(args, "locomo_path", DEFAULT_LOCOMO_PATH))
            items = list(_loader.load_locomo_slice(path, manifest_path=manifest_path))
        else:  # pragma: no cover - defensive: unreachable after the check above
            raise ValueError(f"unknown dataset {dataset!r}; known datasets: longmemeval, locomo")
        loaded[dataset] = items[:limit] if limit is not None else items

    return [item for dataset in requested for item in loaded.get(dataset, [])]


def _slice_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword arguments for :func:`tracks.track_a.loader.run_track_a_slice`.

    ``reuse_identical_haystacks`` / ``resume_existing`` are passed whenever the
    installed loader accepts them; the guard keeps the CLI working (and honest
    about what it could honour -- see ``run_config.json``'s ``loader_options``)
    against a loader revision that predates those options.
    """

    kwargs: dict[str, Any] = {"top_k": int(getattr(args, "top_k", DEFAULT_TOP_K) or 0)}

    try:
        parameters = inspect.signature(_loader.run_track_a_slice).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        parameters = {}  # type: ignore[assignment]
    accepts_extra = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )

    def _supports(name: str) -> bool:
        return accepts_extra or name in parameters

    if _supports("reuse_identical_haystacks"):
        kwargs["reuse_identical_haystacks"] = not bool(
            getattr(args, "no_reuse_haystacks", False)
        )
    if _supports("resume_existing"):
        kwargs["resume_existing"] = bool(getattr(args, "resume", False))
    return kwargs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The Track A CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog="tracks.track_a.run_track_a",
        description=(
            "Replay the frozen Track A slice (LongMemEval_S + LoCoMo) through the "
            "memory-adapter matrix and one answer brain, sealing a hash-verified "
            "artifact bundle."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="directory that receives the sealed artifact bundle (required)",
    )
    parser.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DATASETS),
        help="comma-separated frozen datasets: longmemeval, locomo (default: %(default)s)",
    )
    parser.add_argument(
        "--adapters",
        default=",".join(DEFAULT_ADAPTERS),
        help=(
            "comma-separated memory adapters: mempalace-real, naive-rag, long-context, "
            "aedelgard-live-overlaid, aedelgard-live-bare-pip, mem0-local, letta-local "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--brain",
        default=DEFAULT_BRAIN,
        help="answer brain as provider:model (default: %(default)s)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="maximum memory snippets retrieved per question (default: %(default)s)",
    )
    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=None,
        help="cap the number of questions taken from each dataset (default: no cap)",
    )
    parser.add_argument(
        "--longmemeval-path",
        default=DEFAULT_LONGMEMEVAL_PATH,
        help="path to the frozen LongMemEval_S dataset file (default: %(default)s)",
    )
    parser.add_argument(
        "--locomo-path",
        default=DEFAULT_LOCOMO_PATH,
        help="path to the frozen LoCoMo dataset file (default: %(default)s)",
    )
    parser.add_argument(
        "--manifest-path",
        default=DEFAULT_MANIFEST_PATH,
        help="path to the frozen slice manifest (default: %(default)s)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip (adapter, item) pairs already present in outcomes.jsonl",
    )
    parser.add_argument(
        "--no-reuse-haystacks",
        action="store_true",
        help=(
            "rebuild the adapter for every question instead of reusing one adapter "
            "per identical haystack (default: reuse identical haystacks)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use the deterministic ContextEchoBrain (no network calls, no API key)",
    )
    parser.add_argument(
        "--core-root",
        default=None,
        help="path to an Aedelgard core checkout used by the aedelgard-live arms",
    )
    parser.add_argument(
        "--letta-base-url",
        default=None,
        help="base URL of the Letta server used by the letta-local adapter",
    )
    parser.add_argument(
        "--letta-model",
        default=None,
        help="model id the letta-local adapter requests (default: adapter default)",
    )
    parser.add_argument(
        "--letta-embedding",
        default=None,
        help="embedding model id the letta-local adapter requests (default: adapter default)",
    )
    return parser


def _dataset_counts(items: Sequence[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        dataset = str(getattr(item, "dataset", "") or "")
        counts[dataset] = counts.get(dataset, 0) + 1
    return dict(sorted(counts.items()))


def _print_summary(
    summary: Mapping[str, Any],
    *,
    output_dir: Path,
    mode: str,
    brain_label: str,
) -> None:
    """Print a compact, one-line-per-adapter summary of the sealed run."""

    print(f"track-a {mode} run complete: {output_dir}")
    print(
        "  slice:    "
        + ", ".join(
            f"{name}={count}"
            for name, count in sorted(dict(summary.get("dataset_counts") or {}).items())
        )
        + f" (items={summary.get('item_count', 0)}, top_k={summary.get('top_k', 0)})"
    )
    print(f"  brain:    {brain_label}")
    print("  adapters:")
    blocks = summary.get("adapters")
    keys = list(summary.get("adapter_keys") or [])
    if not isinstance(blocks, Mapping):  # pragma: no cover - defensive
        blocks = {}
    if not keys and blocks:
        keys = sorted(str(key) for key in blocks)
    for key in keys:
        block = blocks.get(key)
        if not isinstance(block, Mapping):
            continue
        print(
            f"    {key:<25} items={int(block.get('items', 0)):<5}"
            f" mean_f1={float(block.get('mean_f1', 0.0)):.4f}"
            f" em={float(block.get('exact_match_rate', 0.0)):.4f}"
            f" correct={float(block.get('correct_rate', 0.0)):.4f}"
            f" abstention={float(block.get('abstention_accuracy', 0.0)):.4f}"
            f" p50={float(block.get('latency_p50_ms', 0.0)):.1f}ms"
            f" usd={float(block.get('usd_total', 0.0)):.4f}"
        )
    print(
        f"  totals:   mean_f1={float(summary.get('mean_f1', 0.0)):.4f}"
        f" em={float(summary.get('exact_match_rate', 0.0)):.4f}"
        f" abstention={float(summary.get('abstention_accuracy', 0.0)):.4f}"
        f" usd_total={float(summary.get('usd_total', 0.0)):.4f}"
    )
    print(f"  seal:     {output_dir / 'RUN_OK'}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the frozen Track A slice from the command line; returns a process code."""

    parser = build_parser()
    args = parser.parse_args(None if argv is None else list(argv))

    out = Path(args.output_dir)
    mode = "dry-run" if args.dry_run else "live"

    try:
        brain = build_brain(args)
        factories = build_adapter_factories(
            _split_csv(args.adapters) or list(DEFAULT_ADAPTERS),
            output_dir=out,
            core_root=args.core_root,
            letta_base_url=args.letta_base_url,
            letta_model=args.letta_model,
            letta_embedding=args.letta_embedding,
        )
    except (ValueError, OSError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        items = load_track_a_items(args)
    except (ValueError, OSError, ImportError) as exc:
        print(f"error: could not load the frozen Track A slice: {exc}", file=sys.stderr)
        return 2

    out.mkdir(parents=True, exist_ok=True)
    slice_kwargs = _slice_kwargs(args)
    if args.resume and "resume_existing" not in slice_kwargs:
        print(
            "warning: this loader revision does not support --resume; "
            "the full slice will be re-run",
            file=sys.stderr,
        )

    brain_label = _brain_identity(brain)
    _write_json(
        out / "run_config.json",
        {
            "mode": mode,
            "suite": "track-a",
            "datasets": _split_csv(args.datasets) or list(DEFAULT_DATASETS),
            "adapters": list(factories),
            "brain": brain_label,
            "brain_spec": "context-echo:context-echo-v1" if args.dry_run else args.brain,
            "top_k": int(args.top_k),
            "limit_per_dataset": args.limit_per_dataset,
            "longmemeval_path": str(_resolve_longmemeval_path(args.longmemeval_path)),
            "locomo_path": str(_resolve_locomo_path(args.locomo_path)),
            "manifest_path": str(_resolve_manifest_path(args.manifest_path)),
            "reuse_identical_haystacks": bool(
                slice_kwargs.get(
                    "reuse_identical_haystacks", not bool(args.no_reuse_haystacks)
                )
            ),
            "resume_existing": bool(slice_kwargs.get("resume_existing", bool(args.resume))),
            "loader_options": sorted(
                name
                for name in ("reuse_identical_haystacks", "resume_existing")
                if name in slice_kwargs
            ),
            "item_count": len(items),
            "dataset_counts": _dataset_counts(items),
        },
    )

    try:
        summary = _loader.run_track_a_slice(items, factories, brain, out, **slice_kwargs)
    except Exception as exc:  # pragma: no cover - defensive: broken adapter/brain
        print(
            f"error: Track A slice failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    _print_summary(summary, output_dir=out, mode=mode, brain_label=brain_label)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())

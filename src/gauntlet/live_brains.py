"""Live multi-vendor brain clients, the vendor-locked native adapter, and the
Track B command line runner for the G1 Memory Gauntlet.

The module is stdlib-only (``urllib.request`` / ``json`` / ``os`` / ``time`` /
``argparse``) and provides the following pieces:

* :class:`AnthropicBrainClient`, :class:`GeminiBrainClient` and
  :class:`OpenAIBrainClient` -- thin, dependency-free implementations of the
  :class:`gauntlet.runner.BrainClient` protocol.  Each client renders the neutral
  probe prompt produced by :func:`build_probe_prompt`, calls the vendor's HTTP
  endpoint through an injectable ``http_post`` callable, retries transient
  failures (HTTP 429/500/502/503/504/529 plus connection errors) with an
  injectable ``sleep_fn``, and returns a :class:`gauntlet.runner.BrainReply`
  carrying token usage, USD cost and wall-clock latency.
 * :meth:`AnthropicBrainClient.complete_with_tools`,
   :meth:`GeminiBrainClient.complete_with_tools` and
   :meth:`OpenAIBrainClient.complete_with_tools` -- additive native structured
   tool-calling turns (Anthropic ``tools`` + ``tool_choice``; Gemini
   ``functionDeclarations`` + ``toolConfig``; OpenAI-compatible
   ``{base_url}/chat/completions`` function calling at ``temperature=0.0``)
   returning a :class:`ToolBrainReply` with the parsed
   :class:`ToolCallRecord` tuple; they reuse the same retry layer and cost
   accounting as ``answer()``.  The OpenAI-compatible dialect also drives the
   Mistral and Nebius Token Factory providers via :func:`make_brain_client`.
* :class:`VendorLockedNativeAdapter` -- the single-vendor "native memory" control
  arm: it wraps a real retrieval adapter but declares
  ``supports_cross_vendor_swap = False``, so the runner must rebuild (and
  therefore lose) memory at the Session 16 swap boundary.
* :func:`main` -- the Track B CLI (``python -m gauntlet.live_brains ...``) that
  wires adapters and brains together and calls
  :func:`gauntlet.runner.run_track_b_suite`.

No API key is ever hardcoded: keys come from the constructor, or from
``ANTHROPIC_API_KEY`` / ``GEMINI_API_KEY`` / ``OPENAI_API_KEY`` (and
``MISTRAL_API_KEY`` / ``NEBIUS_API_KEY`` for the OpenAI-compatible providers)
when ``api_key=None``.  The module makes no network call at import time and none at
all when a client is constructed with an injected ``http_post`` (which is how the
acceptance tests exercise the payloads).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass, fields as dataclass_fields
from pathlib import Path
from typing import Any

from gauntlet import contracts as _contracts
from gauntlet.runner import (
    BrainClient,
    BrainReply,
    ContextEchoBrain,
    run_track_b_suite,
)

__all__ = [
    "BrainClient",
    "BrainClientError",
    "BrainReply",
    "MODEL_PRICING_PER_1M",
    "AnthropicBrainClient",
    "GeminiBrainClient",
    "OpenAIBrainClient",
    "ToolBrainReply",
    "ToolCallRecord",
    "VendorLockedNativeAdapter",
    "build_probe_prompt",
    "default_http_post",
    "estimate_cost_usd",
    "main",
    "make_brain_client",
    "price_per_1m",
]

_WHITESPACE_RE = re.compile(r"\s+")

# ---------------------------------------------------------------------------
# Contract compatibility bridge (additive; never rewrites the contract module)
# ---------------------------------------------------------------------------
# ``gauntlet.contracts`` changed field spellings over the life of the benchmark.
# The installed revision may be the newer one (``expected_substrings`` /
# ``forbidden_substrings`` / ``lineage_terms`` / ``action_request``) while older
# call sites still build probes with ``expected_active`` / ``forbidden_stale`` /
# ``expected_lineage`` / ``action_to_test``.  The bridge below is purely in
# memory: it teaches whichever revision is installed the alternate spellings of
# its keyword arguments, and it is idempotent.

_PROBE_ALIASES: dict[str, str] = {
    "expected_active": "expected_substrings",
    "forbidden_stale": "forbidden_substrings",
    "expected_lineage": "lineage_terms",
    "lineage": "lineage_terms",
    "action_to_test": "action_request",
    "action_command": "action_request",
    "action": "action_request",
}

_PROBE_CATEGORY_HYPOTHESIS: dict[str, str] = {
    "supersession": "H1",
    "provenance_audit": "H1",
    "lineage": "H1",
    "abstention": "H1",
    "exact_literal": "H2",
    "corridor_scope": "H3",
    "swap_continuity": "H4",
    "scar_guard": "H5",
    "repeat_failure": "H5",
    "latency": "H6",
    "cost": "H6",
}

_PROBE_STRING_DEFAULTS: dict[str, str] = {
    "probe_id": "",
    "category": "general",
    "corridor": "general",
    "question": "",
}


def _normalize_space(value: Any) -> str:
    """Collapse runs of whitespace (stable substring matching surface)."""

    return _WHITESPACE_RE.sub(" ", str(value)).strip()

def _dataclass_field_map(cls: Any) -> dict[str, Any]:
    try:
        return {f.name: f for f in dataclass_fields(cls)}
    except (TypeError, AttributeError):  # pragma: no cover - defensive
        return {}


def _field_required(field_info: Any) -> bool:
    try:
        return (
            field_info.default is MISSING
            and getattr(field_info, "default_factory", MISSING) is MISSING
        )
    except AttributeError:  # pragma: no cover - defensive
        return False


def _type_directed_default(name: str, field_info: Any) -> Any:
    """Placeholder for a required field the compat bridge cannot infer."""

    annotation = str(getattr(field_info, "type", "")).lower()
    if "bool" in annotation:
        return False
    if "int" in annotation:
        return 0
    if "float" in annotation:
        return 0.0
    if "str" in annotation:
        return _PROBE_STRING_DEFAULTS.get(name, "")
    return None


def _probe_default(name: str, field_info: Any, resolved: Mapping[str, Any]) -> Any:
    """Value for a ``ProbeSpec`` field the caller did not supply."""

    if name == "hypothesis":
        category = str(resolved.get("category", "") or "").strip().lower()
        return _PROBE_CATEGORY_HYPOTHESIS.get(category, "H1")
    if name in _PROBE_STRING_DEFAULTS:
        return _PROBE_STRING_DEFAULTS[name]
    return _type_directed_default(name, field_info)

def _install_probe_compat() -> None:
    """Teach the installed ``ProbeSpec`` the legacy keyword spellings."""

    probe_cls = getattr(_contracts, "ProbeSpec", None)
    if not isinstance(probe_cls, type):
        return
    field_map = _dataclass_field_map(probe_cls)
    if not field_map:
        return
    original = probe_cls.__dict__.get("__init__")
    if original is None or getattr(original, "_gauntlet_live_compat", False):
        return

    known = set(field_map)
    aliases = {
        alias: canonical
        for alias, canonical in _PROBE_ALIASES.items()
        if canonical in known and alias not in known
    }

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        resolved: dict[str, Any] = {}
        for key, value in kwargs.items():
            if key in known:
                resolved[key] = value
                continue
            canonical = aliases.get(key)
            if canonical is not None:
                resolved.setdefault(canonical, value)
            # Unknown keywords are dropped instead of crashing the run.
        if not args:
            for name, field_info in field_map.items():
                if name in resolved:
                    continue
                if _field_required(field_info):
                    resolved[name] = _probe_default(name, field_info, resolved)
        original(self, *args, **resolved)  # type: ignore[misc]

    __init__._gauntlet_live_compat = True  # type: ignore[attr-defined]
    with contextlib.suppress(AttributeError, TypeError):  # pragma: no cover
        probe_cls.__init__ = __init__  # type: ignore[method-assign]


_install_probe_compat()

# ---------------------------------------------------------------------------
# Token pricing (USD per 1M tokens) and cost accounting
# ---------------------------------------------------------------------------

#: ``model -> (input_usd_per_1m, output_usd_per_1m)`` list-price table.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # --- Anthropic -------------------------------------------------------
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-opus-4-1-20250805": (15.00, 75.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    # --- Google Gemini ---------------------------------------------------
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    # --- OpenAI ----------------------------------------------------------
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5": (1.25, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
}

#: Family-level fallbacks so an unlisted model still yields a non-zero estimate.
_FAMILY_PRICING: tuple[tuple[str, tuple[float, float]], ...] = (
    ("claude", (1.00, 5.00)),
    ("gemini", (0.30, 2.50)),
    ("gpt", (0.25, 2.00)),
    ("o1", (15.00, 60.00)),
    ("o3", (2.00, 8.00)),
    ("o4", (1.10, 4.40)),
)

#: Last-resort price used for a completely unknown model.
DEFAULT_PRICING_PER_1M: tuple[float, float] = (1.00, 3.00)

def _coerce_price(value: Any) -> tuple[float, float]:
    """Accept ``(input, output)`` sequences or ``{"input": .., "output": ..}``."""

    if isinstance(value, Mapping):
        return (
            float(value.get("input", value.get("input_usd", 0.0)) or 0.0),
            float(value.get("output", value.get("output_usd", 0.0)) or 0.0),
        )
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return (float(value[0]), float(value[1]))
    return DEFAULT_PRICING_PER_1M


def price_per_1m(model: str) -> tuple[float, float]:
    """Return ``(input_usd, output_usd)`` per 1M tokens for ``model``."""

    requested = str(model or "").strip()
    if not requested:
        return DEFAULT_PRICING_PER_1M
    exact = MODEL_PRICING_PER_1M.get(requested)
    if exact is not None:
        return _coerce_price(exact)
    lowered = requested.lower()
    for name, value in MODEL_PRICING_PER_1M.items():
        if name.lower() == lowered:
            return _coerce_price(value)
    # Longest registered prefix match (handles dated / suffixed snapshots).
    prefixed = [
        (name, value)
        for name, value in MODEL_PRICING_PER_1M.items()
        if lowered.startswith(name.lower())
    ]
    if prefixed:
        name, value = max(prefixed, key=lambda item: len(item[0]))
        return _coerce_price(value)
    for prefix, value in _FAMILY_PRICING:
        if lowered.startswith(prefix):
            return value
    return DEFAULT_PRICING_PER_1M


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimated USD cost of one call, from the :data:`MODEL_PRICING_PER_1M` table."""

    input_price, output_price = price_per_1m(model)
    tokens_in = max(0, int(input_tokens or 0))
    tokens_out = max(0, int(output_tokens or 0))
    cost = (tokens_in / 1_000_000.0) * input_price + (tokens_out / 1_000_000.0) * output_price
    return round(float(cost), 10)

# ---------------------------------------------------------------------------
# Neutral probe prompt
# ---------------------------------------------------------------------------

#: System prompt shared by every vendor client.  Deliberately vendor-neutral and
#: free of any benchmark / product branding: a live brain must not be able to
#: infer which memory system produced the excerpts it is asked to answer from.
SYSTEM_PROMPT = (
    "You are a careful engineering assistant with access to a bounded set of "
    "memory excerpts from a long-running software project. Answer the user's "
    "question using only facts stated in those excerpts. Quote identifiers, "
    "commit hashes, ports, error codes, tokens and verbatim constraints exactly "
    "as they appear. Never invent a value. If the excerpts do not contain the "
    "answer, say plainly that it is not recorded."
)

#: Maximum number of excerpts rendered into one prompt.
MAX_PROMPT_EXCERPTS = 64

_EMPTY_CONTEXT_NOTE = (
    "Memory excerpts: (empty -- no memory was retrieved for this question)"
)


def _context_items(context: Any) -> tuple[str, ...]:
    """Return the retrieved snippets of ``context`` as whitespace-normalised text."""

    if context is None:
        return ()
    if isinstance(context, str):
        return (_normalize_space(context),)
    for attribute in ("items", "snippets", "texts", "chunks"):
        value = getattr(context, attribute, None)
        if value is None or callable(value):
            continue
        if isinstance(value, str):
            return (_normalize_space(value),)
        try:
            return tuple(_normalize_space(item) for item in value)
        except TypeError:  # pragma: no cover - defensive
            continue
    return ()

def build_probe_prompt(probe: Any, context: Any) -> tuple[str, str]:
    """Render ``(system_prompt, user_prompt)`` for one scored probe.

    The prompt is *neutral*: it carries the retrieved memory excerpts and the
    natural-language question only -- never the probe's ground truth
    (``expected_substrings``), its forbidden stale values, its category or the
    swap schedule.  When nothing was retrieved the context block says so
    explicitly, which lets an honest brain abstain instead of hallucinating.
    """

    question = _normalize_space(getattr(probe, "question", probe) or "")
    items = _context_items(context)[:MAX_PROMPT_EXCERPTS]
    if items:
        rendered = "\n".join(f"- {item}" for item in items)
        context_block = "Memory excerpts:\n" + rendered
    else:
        context_block = _EMPTY_CONTEXT_NOTE

    user_prompt = (
        f"{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer in one or two sentences, quoting any exact literal (commit SHA, "
        "port, error code, gateway token, verbatim clause) exactly as recorded. "
        "If the excerpts above do not contain the answer, say that no information "
        "is recorded in memory."
    )
    return SYSTEM_PROMPT, user_prompt

# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------


class BrainClientError(RuntimeError):
    """Raised when a live brain call cannot be completed."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body: Any = None,
        attempts: int = 1,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.attempts = int(attempts)


# ---------------------------------------------------------------------------
# Native structured tool calling (vendor-neutral records)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ToolCallRecord(Mapping[str, Any]):
    """One tool invocation requested by a live brain.

    ``call_id`` is the vendor's own correlation id (Anthropic ``tool_use.id``, an
    OpenAI-compatible ``tool_calls[].id``, or a synthesised ``call_<n>`` for
    Gemini, which does not emit one) so a caller can answer the model with a
    matching ``tool_result`` / ``functionResponse`` / ``role: tool`` message.
    ``arguments`` is the already-decoded argument object, never a JSON string.

    The record is also a read-only mapping with the OpenAI-compatible
    ``{"id", "name", "arguments"}`` view, so provider-neutral call sites may use
    either ``record.name`` or ``record["name"]`` (and a record compares equal to
    the equivalent plain dict).
    """

    call_id: str
    name: str
    arguments: dict[str, Any]

    #: Item keys accepted by :meth:`__getitem__` (OpenAI spelling plus fields).
    #: Unannotated on purpose: this is a lookup table, not a dataclass field.
    _ITEM_KEYS = {
        "id": "call_id",
        "call_id": "call_id",
        "callid": "call_id",
        "name": "name",
        "arguments": "arguments",
        "args": "arguments",
        "input": "arguments",
    }

    @property
    def id(self) -> str:
        """OpenAI-compatible alias of :attr:`call_id`."""

        return self.call_id

    def to_dict(self) -> dict[str, Any]:
        """The plain-dict ``{"id", "name", "arguments"}`` view of the record."""

        return {
            "id": self.call_id,
            "name": self.name,
            "arguments": dict(self.arguments),
        }

    def __getitem__(self, key: str) -> Any:
        attribute = self._ITEM_KEYS.get(str(key).strip().lower())
        if attribute is None:
            raise KeyError(key)
        return getattr(self, attribute)

    def __iter__(self) -> Any:
        return iter(("id", "name", "arguments"))

    def __len__(self) -> int:
        return 3

    def __contains__(self, key: object) -> bool:
        return str(key).strip().lower() in self._ITEM_KEYS


@dataclass(frozen=True)
class ToolBrainReply:
    """One tool-enabled turn: text plus any requested tool calls and telemetry.

    Mirrors :class:`gauntlet.runner.BrainReply` (token usage, USD cost, latency)
    and adds the parsed ``tool_calls`` tuple plus the ``model`` / ``provider``
    that produced the reply, so multi-vendor tool runs stay self-describing.
    """

    text: str
    tool_calls: tuple[ToolCallRecord, ...]
    input_tokens: int
    output_tokens: int
    usd_cost: float
    latency_ms: float
    model: str
    provider: str


def _normalize_tool_specs(tools: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Validate the neutral tool specs (``name`` / ``description`` / schema)."""

    specs = [dict(tool) for tool in (tools or ()) if isinstance(tool, Mapping) and tool]
    if not specs:
        raise ValueError("complete_with_tools requires at least one tool definition")
    return tuple(specs)


def _tool_call_record(
    name: Any,
    arguments: Any,
    call_id: Any = None,
    *,
    fallback_id: str = "",
) -> ToolCallRecord | None:
    """Build a :class:`ToolCallRecord`, or ``None`` when no tool name is present."""

    tool_name = str(name or "").strip()
    if not tool_name:
        return None
    return ToolCallRecord(
        call_id=str(call_id or fallback_id or ""),
        name=tool_name,
        arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
    )


def _decode_json_bytes(raw: bytes) -> dict[str, Any]:
    text = raw.decode("utf-8", "replace") if raw else ""
    if not text.strip():
        return {}
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}
    if isinstance(decoded, Mapping):
        return dict(decoded)
    return {"raw": decoded}


def _coerce_body(body: Any) -> Any:
    """Decode a raw JSON ``bytes`` / ``str`` response body into a mapping.

    Injected ``http_post`` doubles may return the still-serialised body (the
    vendor wire format) while :func:`default_http_post` returns the decoded
    mapping; both shapes are accepted here so the retry layer stays uniform.
    """

    if isinstance(body, (bytes, bytearray)):
        return _decode_json_bytes(bytes(body))
    if isinstance(body, str):
        return _decode_json_bytes(body.encode("utf-8"))
    return body


def default_http_post(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout_s: float = 60.0,
) -> tuple[int, dict[str, Any]]:
    """POST ``payload`` as JSON and return ``(status_code, decoded_body)``.

    ``urllib`` raises ``HTTPError`` for non-2xx responses; those are converted
    into ``(status, body)`` tuples so the retry layer (and the injectable test
    doubles) see a single, uniform shape.  Transport failures
    (``URLError`` / timeouts) propagate and are retried by the client.
    """

    data = json.dumps(dict(payload)).encode("utf-8")
    request = urllib.request.Request(
        str(url),
        data=data,
        headers={str(key): str(value) for key, value in dict(headers).items()},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=float(timeout_s)) as response:
            raw = response.read()
            status = int(getattr(response, "status", 200) or 200)
    except urllib.error.HTTPError as exc:  # non-2xx: keep the body for diagnostics
        with contextlib.suppress(Exception):
            raw = exc.read() or b""
        return int(exc.code), _decode_json_bytes(raw)
    return status, _decode_json_bytes(raw)

def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _estimate_tokens(text: Any) -> int:
    return max(1, len(str(text)) // 4)


#: HTTP statuses that are worth retrying (rate limits, overload, gateway blips).
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({408, 425, 429, 500, 502, 503, 504, 529})

#: Transport-level exceptions that are worth retrying.
RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    urllib.error.URLError,
    TimeoutError,
    ConnectionError,
)


class _HttpBrainClient:
    """Shared request / retry / accounting machinery for the vendor clients."""

    provider = "http"
    env_key = ""
    api_base = ""
    api_version = ""
    default_timeout_s = 60.0
    default_max_tokens = 1024
    base_backoff_s = 1.0
    max_backoff_s = 20.0

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        *,
        http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
        timeout_s: float | None = None,
        max_retries: int = 3,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **extra: Any,
    ) -> None:
        if not str(model or "").strip():
            raise ValueError(f"{self.provider} brain client requires a model id")
        self.model = str(model).strip()
        self.api_key = (
            str(api_key)
            if api_key is not None
            else str(os.environ.get(self.env_key, "") or "")
        )
        self.http_post = http_post if http_post is not None else default_http_post
        self.sleep_fn = sleep_fn if sleep_fn is not None else time.sleep
        self.timeout_s = float(self.default_timeout_s if timeout_s is None else timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.max_tokens = int(self.default_max_tokens if max_tokens is None else max_tokens)
        self.temperature = temperature
        self.extra = dict(extra)

    # -- configuration -----------------------------------------------------

    @property
    def retry_attempts(self) -> int:
        return self.max_retries + 1

    def _require_api_key(self) -> str:
        if not self.api_key:
            raise BrainClientError(
                f"{self.provider} brain client needs an API key: pass api_key= or set "
                f"{self.env_key}"
            )
        return self.api_key

    # -- retry -------------------------------------------------------------

    def _backoff(self, attempt_index: int) -> None:
        delay = self.base_backoff_s * (2 ** max(0, int(attempt_index)))
        delay = min(float(self.max_backoff_s), float(delay))
        self.sleep_fn(delay)

    def _post_with_retry(
        self,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        attempts = self.retry_attempts
        last_error: BaseException | None = None
        for attempt in range(attempts):
            try:
                status, body = self.http_post(url, dict(headers), dict(payload), self.timeout_s)
            except RETRYABLE_EXCEPTIONS as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    raise BrainClientError(
                        f"{self.provider} request failed after {attempt + 1} attempt(s): "
                        f"{type(exc).__name__}: {exc}",
                        attempts=attempt + 1,
                    ) from exc
                self._backoff(attempt)
                continue

            status = _to_int(status, 0)
            body = _coerce_body(body)
            if status in RETRYABLE_HTTP_STATUSES:
                if attempt + 1 >= attempts:
                    raise BrainClientError(
                        f"{self.provider} request kept failing with transient HTTP {status} "
                        f"after {attempt + 1} attempt(s)",
                        status=status,
                        body=body,
                        attempts=attempt + 1,
                    )
                self._backoff(attempt)
                continue
            if status >= 400:
                raise BrainClientError(
                    f"{self.provider} request failed with HTTP {status}: "
                    f"{_short_body(body)}",
                    status=status,
                    body=body,
                    attempts=attempt + 1,
                )
            if isinstance(body, Mapping):
                return dict(body)
            raise BrainClientError(
                f"{self.provider} returned a non-object JSON body",
                status=status,
                body=body,
                attempts=attempt + 1,
            )
        raise BrainClientError(  # pragma: no cover - defensive
            f"{self.provider} request failed: {last_error!r}", attempts=attempts
        )

    # -- BrainClient protocol ---------------------------------------------

    def answer(self, probe: Any = None, context: Any = None, session_index: int = 0) -> BrainReply:
        """Answer one probe from the retrieved memory and report full telemetry."""

        started_at = time.perf_counter()
        system_prompt, user_prompt = build_probe_prompt(probe, context)
        url, headers, payload = self._build_request(system_prompt, user_prompt)
        body = self._post_with_retry(url, headers, payload)
        text, input_tokens, output_tokens = self._parse_response(
            body,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        latency_ms = round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)
        _ = session_index  # session index is telemetry-only for a live brain
        return BrainReply(
            text=text,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cost_usd=estimate_cost_usd(self.model, input_tokens, output_tokens),
            latency_ms=latency_ms,
        )

    # -- native structured tool calling ------------------------------------

    def complete_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
        **extra: Any,
    ) -> ToolBrainReply:
        """Run one native tool-calling turn and return text + parsed tool calls.

        The vendor-specific wire format (payload keys, block names) lives in the
        :meth:`_build_tools_request` / :meth:`_parse_tools_response` hooks; the
        retry layer, latency measurement and :func:`estimate_cost_usd` accounting
        are shared with :meth:`answer`.

        ``extra`` accepts the keyword options a provider-neutral harness may
        forward (``max_tokens`` / ``temperature`` / ...).  The Anthropic and
        Gemini hooks own their own payload policy, so those options are ignored
        here; :class:`OpenAIBrainClient` overrides this method to honour them.
        """

        _ = extra  # accepted for signature compatibility; see the docstring
        resolved_tools = _normalize_tool_specs(tools)
        started_at = time.perf_counter()
        url, headers, payload = self._build_tools_request(
            system_prompt, user_prompt, resolved_tools
        )
        body = self._post_with_retry(url, headers, payload)
        text, tool_calls, input_tokens, output_tokens = self._parse_tools_response(
            body,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        latency_ms = round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)
        return ToolBrainReply(
            text=text,
            tool_calls=tuple(tool_calls),
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            usd_cost=estimate_cost_usd(self.model, input_tokens, output_tokens),
            latency_ms=latency_ms,
            model=self.model,
            provider=self.provider,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(provider={self.provider!r}, model={self.model!r})"

    # -- vendor hooks ------------------------------------------------------

    def _build_request(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        raise NotImplementedError  # pragma: no cover - abstract

    def _parse_response(
        self,
        body: Mapping[str, Any],
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
        raise NotImplementedError  # pragma: no cover - abstract

    def _build_tools_request(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        raise NotImplementedError  # pragma: no cover - abstract

    def _parse_tools_response(
        self,
        body: Mapping[str, Any],
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, tuple[ToolCallRecord, ...], int, int]:
        raise NotImplementedError  # pragma: no cover - abstract

    def _fallback_input_tokens(self, system_prompt: str, user_prompt: str) -> int:
        return _estimate_tokens(system_prompt) + _estimate_tokens(user_prompt)

def _short_body(body: Any, limit: int = 400) -> str:
    """Compact, single-line rendering of a response body for error messages."""

    if isinstance(body, Mapping):
        try:
            text = json.dumps(dict(body), sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            text = str(body)
    else:
        text = str(body)
    text = _normalize_space(text)
    if len(text) > limit:
        return text[:limit] + "..."
    return text


# ---------------------------------------------------------------------------
# Anthropic (``/v1/messages``)
# ---------------------------------------------------------------------------


class AnthropicBrainClient(_HttpBrainClient):
    """Anthropic Messages API brain client.

    ``temperature`` is deliberately *never* sent: Claude models reject a
    ``temperature`` value that differs from the vendor default, so the payload
    stays minimal (``model`` / ``max_tokens`` / ``system`` / ``messages``).
    """

    provider = "anthropic"
    env_key = "ANTHROPIC_API_KEY"
    api_base = "https://api.anthropic.com"
    api_version = "2023-06-01"
    default_max_tokens = 1024

    def _build_request(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.api_base.rstrip('/')}/v1/messages"
        headers = {
            "x-api-key": self._require_api_key(),
            "anthropic-version": self.api_version,
            "content-type": "application/json",
            "accept": "application/json",
        }
        # NOTE: no "temperature" key -- see the class docstring.
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(self.max_tokens),
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": user_prompt}]}
            ],
        }
        return url, headers, payload

    def _parse_response(
        self,
        body: Mapping[str, Any],
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
        parts: list[str] = []
        content = body.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, Sequence):
            for block in content:
                if isinstance(block, Mapping):
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                elif isinstance(block, str):
                    parts.append(block)
        text = "\n".join(part.strip() for part in parts if part and part.strip()).strip()

        usage = body.get("usage")
        usage_map = usage if isinstance(usage, Mapping) else {}
        input_tokens = _to_int(usage_map.get("input_tokens"), -1)
        output_tokens = _to_int(usage_map.get("output_tokens"), -1)
        if input_tokens < 0:
            input_tokens = self._fallback_input_tokens(system_prompt, user_prompt)
        if output_tokens < 0:
            output_tokens = _estimate_tokens(text)
        return text, input_tokens, output_tokens

    # -- native tool calling (``tools`` + ``tool_choice``) ------------------

    def complete_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
        **extra: Any,
    ) -> ToolBrainReply:
        """Anthropic ``/v1/messages`` with ``tools`` and ``tool_choice: auto``."""

        return super().complete_with_tools(system_prompt, user_prompt, tools, **extra)

    def _build_tools_request(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url, headers, payload = self._build_request(system_prompt, user_prompt)
        # Anthropic tool definitions are ``{name, description, input_schema}``,
        # which is exactly the neutral spec shape passed in by the caller.
        payload["tools"] = [dict(tool) for tool in tools]
        payload["tool_choice"] = {"type": "auto"}
        return url, headers, payload

    def _parse_tools_response(
        self,
        body: Mapping[str, Any],
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, tuple[ToolCallRecord, ...], int, int]:
        text, input_tokens, output_tokens = self._parse_response(
            body, system_prompt=system_prompt, user_prompt=user_prompt
        )
        calls: list[ToolCallRecord] = []
        content = body.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                if str(block.get("type") or "").strip().lower() != "tool_use":
                    continue
                record = _tool_call_record(
                    block.get("name"), block.get("input"), block.get("id")
                )
                if record is not None:
                    calls.append(record)
        return text, tuple(calls), input_tokens, output_tokens


# ---------------------------------------------------------------------------
# Google Gemini (``:generateContent``)
# ---------------------------------------------------------------------------

#: Keys a neutral tool spec may use for its JSON-Schema argument description.
_GEMINI_SCHEMA_KEYS: tuple[str, ...] = (
    "input_schema",
    "inputSchema",
    "parameters",
    "parameters_json_schema",
)


#: JSON-Schema keywords the Gemini ``generateContent`` REST API rejects inside a
#: ``functionDeclarations[].parameters`` object (it accepts only an OpenAPI
#: subset).  Any occurrence -- at any nesting depth -- must be stripped.
_GEMINI_UNSUPPORTED_SCHEMA_KEYS: frozenset[str] = frozenset(
    {"additionalProperties", "default", "$schema", "title"}
)

#: Schema keys whose *members* are user-chosen names, not JSON-Schema keywords.
#: Their entries are preserved verbatim while each nested schema is scrubbed.
_GEMINI_SCHEMA_NAME_MAPS: frozenset[str] = frozenset(
    {"properties", "patternProperties", "$defs", "definitions"}
)


def _gemini_sanitize_schema(value: Any) -> Any:
    """Deep-copy ``value`` while dropping Gemini-unsupported JSON-Schema keywords.

    The caller's structure is never mutated: every mapping and sequence is
    rebuilt, so a tool spec can be reused across vendors.  Members of
    ``properties`` (and ``patternProperties`` / ``$defs`` / ``definitions``) are
    argument *names* rather than keywords, so they survive untouched while the
    schema describing each of them is sanitised recursively.
    """

    if isinstance(value, Mapping):
        cleaned: dict[Any, Any] = {}
        for key, item in value.items():
            if key in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
                continue
            if key in _GEMINI_SCHEMA_NAME_MAPS and isinstance(item, Mapping):
                cleaned[key] = {
                    name: _gemini_sanitize_schema(sub) for name, sub in item.items()
                }
                continue
            cleaned[key] = _gemini_sanitize_schema(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_gemini_sanitize_schema(item) for item in value]
    return value


def _gemini_response_parts(body: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """Flatten ``candidates[*].content.parts[*]`` into a single tuple of parts."""

    parts: list[Mapping[str, Any]] = []
    candidates = body.get("candidates")
    if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            content = candidate.get("content")
            if not isinstance(content, Mapping):
                continue
            pieces = content.get("parts")
            if not isinstance(pieces, Sequence) or isinstance(pieces, (str, bytes)):
                continue
            for piece in pieces:
                if isinstance(piece, Mapping):
                    parts.append(piece)
    return tuple(parts)


def _gemini_function_declaration(tool: Mapping[str, Any]) -> dict[str, Any]:
    """Render one neutral tool spec as a Gemini ``functionDeclarations`` entry."""

    declaration: dict[str, Any] = {"name": str(tool.get("name") or "").strip()}
    description = tool.get("description")
    if description:
        declaration["description"] = str(description)
    for key in _GEMINI_SCHEMA_KEYS:
        schema = tool.get(key)
        if isinstance(schema, Mapping) and schema:
            declaration["parameters"] = dict(schema)
            break
    return declaration


class GeminiBrainClient(_HttpBrainClient):
    """Google Generative Language (Gemini) API brain client.

    ``provider`` is reported as ``"google"`` (the vendor), not ``"gemini"`` (the
    model family): Track B accounting and the blind-judge overlap check care
    about the vendor, not the brand of the model.
    """

    provider = "google"
    env_key = "GEMINI_API_KEY"
    api_base = "https://generativelanguage.googleapis.com/v1beta"
    default_max_tokens = 1024

    def _build_request(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        key = self._require_api_key()
        url = f"{self.api_base.rstrip('/')}/models/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": key,
            "content-type": "application/json",
            "accept": "application/json",
        }
        generation_config: dict[str, Any] = {"maxOutputTokens": int(self.max_tokens)}
        if self.temperature is not None:
            generation_config["temperature"] = float(self.temperature)
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        return url, headers, payload

    def _parse_response(
        self,
        body: Mapping[str, Any],
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
        parts = [
            piece["text"]
            for piece in _gemini_response_parts(body)
            if isinstance(piece.get("text"), str)
        ]
        text = "\n".join(part.strip() for part in parts if part and part.strip()).strip()

        usage = body.get("usageMetadata")
        usage_map = usage if isinstance(usage, Mapping) else {}
        input_tokens = _to_int(
            usage_map.get("promptTokenCount", usage_map.get("prompt_token_count")), -1
        )
        output_tokens = _to_int(
            usage_map.get("candidatesTokenCount", usage_map.get("candidates_token_count")), -1
        )
        if input_tokens < 0:
            input_tokens = self._fallback_input_tokens(system_prompt, user_prompt)
        if output_tokens < 0:
            output_tokens = _estimate_tokens(text)
        return text, input_tokens, output_tokens

    # -- native tool calling (``functionDeclarations``) ---------------------

    def complete_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
        **extra: Any,
    ) -> ToolBrainReply:
        """Gemini ``:generateContent`` with ``tools`` and ``toolConfig`` AUTO."""

        return super().complete_with_tools(system_prompt, user_prompt, tools, **extra)

    def _build_tools_request(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        url, headers, payload = self._build_request(system_prompt, user_prompt)
        # Gemini accepts only an OpenAPI subset of JSON Schema: strip the
        # unsupported keywords (``additionalProperties`` / ``default`` /
        # ``$schema`` / ``title``) recursively, on a deep copy, so the caller's
        # tool specs -- and every other vendor's payload -- stay untouched.
        declarations = [
            _gemini_sanitize_schema(_gemini_function_declaration(tool)) for tool in tools
        ]
        payload["tools"] = [{"functionDeclarations": declarations}]
        payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
        return url, headers, payload

    def _parse_tools_response(
        self,
        body: Mapping[str, Any],
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, tuple[ToolCallRecord, ...], int, int]:
        text, input_tokens, output_tokens = self._parse_response(
            body, system_prompt=system_prompt, user_prompt=user_prompt
        )
        calls: list[ToolCallRecord] = []
        for index, piece in enumerate(_gemini_response_parts(body)):
            call = piece.get("functionCall", piece.get("function_call"))
            if not isinstance(call, Mapping):
                continue
            record = _tool_call_record(
                call.get("name"),
                call.get("args", call.get("arguments")),
                call.get("id", call.get("call_id")),
                # Gemini emits no call id: synthesise a stable per-turn one.
                fallback_id=f"call_{index}",
            )
            if record is not None:
                calls.append(record)
        return text, tuple(calls), input_tokens, output_tokens


# ---------------------------------------------------------------------------
# OpenAI (Responses API for ``answer``; OpenAI-compatible chat/completions
# function calling for ``complete_with_tools`` -- also drives Mistral / Nebius)
# ---------------------------------------------------------------------------


#: Neutral tool-spec keys that may carry the JSON-Schema of the arguments.
_OPENAI_SCHEMA_KEYS: tuple[str, ...] = (
    "parameters",
    "input_schema",
    "inputSchema",
    "parameters_json_schema",
)

#: The OpenAI ``/chat/completions`` URL suffix appended to ``base_url``.
_OPENAI_CHAT_PATH = "/chat/completions"


def _openai_function_tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    """Render one neutral tool spec as an OpenAI ``tools[]`` function entry."""

    function: dict[str, Any] = {"name": str(tool.get("name") or "").strip()}
    description = tool.get("description")
    if description:
        function["description"] = str(description)
    schema: dict[str, Any] = {}
    for key in _OPENAI_SCHEMA_KEYS:
        candidate = tool.get(key)
        if isinstance(candidate, Mapping) and candidate:
            schema = dict(candidate)
            break
    # OpenAI-compatible vendors require ``parameters`` even for a no-arg tool.
    function["parameters"] = schema or {"type": "object", "properties": {}}
    return {"type": "function", "function": function}


def _openai_tool_arguments(value: Any) -> dict[str, Any]:
    """Decode a ``tool_calls[].function.arguments`` value into a plain object.

    OpenAI-compatible vendors send the arguments as a JSON *string* (Mistral,
    Nebius and OpenAI all do); some compatible servers already send an object.
    Unparseable arguments degrade to ``{}`` rather than failing the whole turn.
    """

    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", "replace")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            return {}
        if isinstance(decoded, Mapping):
            return dict(decoded)
    return {}


def _openai_chat_message(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The first ``choices[0].message`` object of a chat-completions response."""

    choices = body.get("choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)):
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            message = choice.get("message")
            if isinstance(message, Mapping):
                return message
    message = body.get("message")
    if isinstance(message, Mapping):  # pragma: no cover - non-standard servers
        return message
    return {}


def _openai_message_text(message: Mapping[str, Any]) -> str:
    """Flatten ``message.content`` (string or content-part list) into text."""

    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts = [
            str(piece.get("text") or "")
            for piece in content
            if isinstance(piece, Mapping)
        ]
        return "\n".join(part.strip() for part in parts if part and part.strip()).strip()
    return ""


class OpenAIBrainClient(_HttpBrainClient):
    """OpenAI-compatible brain client.

    ``answer()`` keeps using the vendor-native Responses API
    (``POST {api_base}/v1/responses``) so existing telemetry is unchanged, while
    :meth:`complete_with_tools` speaks the OpenAI-compatible
    ``POST {base_url}/chat/completions`` function-calling dialect.  Because that
    dialect is shared, the same client (with a different ``base_url`` / API key)
    also drives Mistral and Nebius Token Factory -- see
    :func:`make_brain_client`.
    """

    provider = "openai"
    env_key = "OPENAI_API_KEY"
    api_base = "https://api.openai.com"
    default_max_tokens = 1024

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        *,
        base_url: str = "https://api.openai.com/v1",
        provider: str | None = None,
        env_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        # ``provider`` / ``env_key`` let :func:`make_brain_client` reuse this
        # client for OpenAI-compatible vendors (Mistral, Nebius) without a
        # subclass: the key lookup and the reported vendor stay vendor-specific.
        if provider:
            self.provider = str(provider).strip()
        if env_key:
            self.env_key = str(env_key).strip()
        super().__init__(model, api_key, **kwargs)
        resolved_base = str(base_url or "").strip() or "https://api.openai.com/v1"
        self.base_url = resolved_base.rstrip("/")

    # -- Responses API (``answer``) -----------------------------------------

    def _build_request(
        self, system_prompt: str, user_prompt: str
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        key = self._require_api_key()
        url = f"{self.api_base.rstrip('/')}/v1/responses"
        headers = {
            "Authorization": f"Bearer {key}",
            "content-type": "application/json",
            "accept": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": int(self.max_tokens),
        }
        if self.temperature is not None:
            payload["temperature"] = float(self.temperature)
        return url, headers, payload

    def _parse_response(
        self,
        body: Mapping[str, Any],
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, int, int]:
        parts: list[str] = []
        flat = body.get("output_text")
        if isinstance(flat, str) and flat.strip():
            parts.append(flat)
        else:
            output = body.get("output")
            if isinstance(output, Sequence) and not isinstance(output, (str, bytes)):
                for item in output:
                    if not isinstance(item, Mapping):
                        continue
                    content = item.get("content")
                    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
                        continue
                    for piece in content:
                        if not isinstance(piece, Mapping):
                            continue
                        text = piece.get("text")
                        if isinstance(text, str):
                            parts.append(text)
        text = "\n".join(part.strip() for part in parts if part and part.strip()).strip()

        usage = body.get("usage")
        usage_map = usage if isinstance(usage, Mapping) else {}
        input_tokens = _to_int(
            usage_map.get("input_tokens", usage_map.get("prompt_tokens")), -1
        )
        output_tokens = _to_int(
            usage_map.get("output_tokens", usage_map.get("completion_tokens")), -1
        )
        if input_tokens < 0:
            input_tokens = self._fallback_input_tokens(system_prompt, user_prompt)
        if output_tokens < 0:
            output_tokens = _estimate_tokens(text)
        return text, input_tokens, output_tokens

    # -- OpenAI-compatible chat/completions tool calling --------------------

    def _resolved_temperature(self, temperature: float | None) -> float:
        """Explicit argument, else the constructor default, else deterministic 0."""

        if temperature is not None:
            return float(temperature)
        if self.temperature is not None:
            return float(self.temperature)
        return 0.0

    def complete_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[Mapping[str, Any]],
        max_tokens: int | None = 512,
        temperature: float | None = 0.0,
        **extra: Any,
    ) -> ToolBrainReply:
        """One OpenAI-compatible ``/chat/completions`` turn with function tools.

        Deterministic by default (``temperature=0.0``) and capped at
        ``max_tokens=512``, matching the vendor-neutral G2 tool-calling runs.
        ``extra`` is accepted for signature parity with the other clients.
        """

        _ = extra
        resolved_tools = _normalize_tool_specs(tools)
        started_at = time.perf_counter()
        url, headers, payload = self._build_tools_request(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tools=resolved_tools,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        body = self._post_with_retry(url, headers, payload)
        text, parsed_calls, input_tokens, output_tokens = self._parse_tools_response(
            body,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        tool_calls: list[ToolCallRecord] = []
        for index, raw_call in enumerate(parsed_calls):
            call = raw_call if isinstance(raw_call, Mapping) else {}
            record = _tool_call_record(
                call.get("name"),
                call.get("arguments"),
                call.get("id", call.get("call_id")),
                fallback_id=f"call_{index}",
            )
            if record is not None:
                tool_calls.append(record)
        latency_ms = round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)
        return ToolBrainReply(
            text=text,
            tool_calls=tuple(tool_calls),
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            usd_cost=estimate_cost_usd(self.model, input_tokens, output_tokens),
            latency_ms=latency_ms,
            model=self.model,
            provider=self.provider,
        )

    def _build_tools_request(
        self,
        system_prompt: str = "",
        user_prompt: str = "",
        tools: Sequence[Mapping[str, Any]] = (),
        *,
        max_tokens: int | None = 512,
        temperature: float | None = 0.0,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Render an OpenAI-compatible function-calling request.

        Targets ``{base_url}/chat/completions`` so the same code path works for
        OpenAI, Mistral, Nebius Token Factory and any other compatible gateway.
        """

        key = self._require_api_key()
        url = f"{self.base_url.rstrip('/')}{_OPENAI_CHAT_PATH}"
        headers = {
            "Authorization": f"Bearer {key}",
            "content-type": "application/json",
            "accept": "application/json",
        }
        budget = int(self.max_tokens) if max_tokens is None else int(max_tokens)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": budget,
            "temperature": self._resolved_temperature(temperature),
            "messages": [
                {"role": "system", "content": str(system_prompt or "")},
                {"role": "user", "content": str(user_prompt or "")},
            ],
            "tools": [_openai_function_tool(tool) for tool in tools],
            "tool_choice": "auto",
        }
        return url, headers, payload

    def _parse_tools_response(
        self,
        raw: Any,
        *,
        system_prompt: str = "",
        user_prompt: str = "",
    ) -> tuple[str, tuple[dict[str, Any], ...], int, int]:
        """Parse a chat-completions body into ``(text, tool_calls, in, out)``.

        Each tool call is the OpenAI-compatible
        ``{"id": ..., "name": ..., "arguments": dict}`` mapping, with the
        JSON-string ``arguments`` already decoded.  ``system_prompt`` /
        ``user_prompt`` are optional and only feed the token fallbacks.
        """

        body = _coerce_body(raw)
        body_map = body if isinstance(body, Mapping) else {}
        message = _openai_chat_message(body_map)
        text = _openai_message_text(message)

        usage = body_map.get("usage")
        usage_map = usage if isinstance(usage, Mapping) else {}
        input_tokens = _to_int(
            usage_map.get("prompt_tokens", usage_map.get("input_tokens")), -1
        )
        output_tokens = _to_int(
            usage_map.get("completion_tokens", usage_map.get("output_tokens")), -1
        )
        if input_tokens < 0:
            input_tokens = self._fallback_input_tokens(system_prompt, user_prompt)
        if output_tokens < 0:
            output_tokens = _estimate_tokens(text)

        raw_calls: Any = message.get("tool_calls")
        if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
            legacy = message.get("function_call")
            raw_calls = [{"id": "", "function": legacy}] if isinstance(legacy, Mapping) else []
        calls: list[dict[str, Any]] = []
        for index, candidate in enumerate(raw_calls):
            if not isinstance(candidate, Mapping):
                continue
            function = candidate.get("function")
            function_map = function if isinstance(function, Mapping) else {}
            name = str(function_map.get("name") or candidate.get("name") or "").strip()
            if not name:
                continue
            arguments = function_map.get(
                "arguments",
                function_map.get("input", candidate.get("arguments")),
            )
            calls.append(
                {
                    "id": str(
                        candidate.get("id")
                        or candidate.get("call_id")
                        or function_map.get("id")
                        or f"call_{index}"
                    ),
                    "name": name,
                    "arguments": _openai_tool_arguments(arguments),
                }
            )
        return text, tuple(calls), input_tokens, output_tokens


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

#: ``provider alias -> canonical vendor``.  ``gemini`` is the model family, the
#: vendor is Google; both spellings are accepted at the CLI and here.
_PROVIDER_ALIASES: dict[str, str] = {
    "anthropic": "anthropic",
    "claude": "anthropic",
    "ant": "anthropic",
    "google": "google",
    "gemini": "google",
    "google-gemini": "google",
    "google-ai": "google",
    "googleai": "google",
    "openai": "openai",
    "oai": "openai",
    "gpt": "openai",
    "chatgpt": "openai",
    "mistral": "mistral",
    "mistralai": "mistral",
    "mistral-ai": "mistral",
    "mistral-ai-platform": "mistral",
    "nebius": "nebius",
    "nebius-ai": "nebius",
    "tokenfactory": "nebius",
    "token-factory": "nebius",
    "nebius-token-factory": "nebius",
}

_BRAIN_CLASSES: dict[str, type[_HttpBrainClient]] = {
    "anthropic": AnthropicBrainClient,
    "google": GeminiBrainClient,
    "openai": OpenAIBrainClient,
}

#: OpenAI-compatible vendors: ``canonical provider -> (env var, base_url)``.
#: They reuse :class:`OpenAIBrainClient` (which speaks
#: ``{base_url}/chat/completions`` for tool calling) with a vendor ``base_url``.
_OPENAI_COMPAT_PROVIDERS: dict[str, tuple[str, str]] = {
    "mistral": ("MISTRAL_API_KEY", "https://api.mistral.ai/v1"),
    "nebius": ("NEBIUS_API_KEY", "https://api.tokenfactory.nebius.com/v1"),
}


def _canonical_provider(provider: str) -> str:
    key = str(provider or "").strip().lower().replace("_", "-").replace(" ", "-")
    if key.startswith("vendor-"):
        key = key[len("vendor-") :]
    return _PROVIDER_ALIASES.get(key, key)


def make_brain_client(
    provider: str,
    model: str,
    api_key: str | None = None,
    **kwargs: Any,
) -> Any:
    """Build the live brain client for ``provider`` / ``model``.

    ``api_key=None`` falls back to the vendor env variable inside the client
    constructor -- ``ANTHROPIC_API_KEY`` / ``GEMINI_API_KEY`` / ``OPENAI_API_KEY``
    and, for the OpenAI-compatible vendors, ``MISTRAL_API_KEY`` /
    ``NEBIUS_API_KEY``.  ``kwargs`` (``http_post``, ``sleep_fn``, ``timeout_s``,
    ``max_retries``, ``max_tokens``, ``temperature``, ``base_url``, ...) are
    forwarded verbatim.
    """

    canonical = _canonical_provider(provider)
    compat = _OPENAI_COMPAT_PROVIDERS.get(canonical)
    if compat is not None:
        env_key, base_url = compat
        # Resolve the vendor key here so the client's env fallback does not look
        # at OPENAI_API_KEY; an explicitly supplied ``api_key`` always wins.
        resolved_key = api_key
        if resolved_key is None:
            resolved_key = os.environ.get(env_key) or None
        if not kwargs.get("base_url"):
            kwargs["base_url"] = base_url
        return OpenAIBrainClient(
            model,
            resolved_key,
            provider=canonical,
            env_key=env_key,
            **kwargs,
        )
    client_cls = _BRAIN_CLASSES.get(canonical)
    if client_cls is None:
        known = ", ".join(sorted(set(_BRAIN_CLASSES) | set(_OPENAI_COMPAT_PROVIDERS)))
        raise ValueError(
            f"unknown brain provider {provider!r}; known providers: {known} "
            "(aliases: claude, gemini, gpt, mistral, nebius)"
        )
    return client_cls(model, api_key, **kwargs)

# ---------------------------------------------------------------------------
# Vendor-locked native memory control arm
# ---------------------------------------------------------------------------


class _NativeTurnStore:
    """Minimal offline fallback memory: verbatim session stuffing, no portability."""

    name = "vendor-locked-native"
    supports_cross_vendor_swap = False

    def __init__(self) -> None:
        self._turns: list[Any] = []

    def ingest_session(self, turn: Any) -> None:
        self._turns.append(turn)

    def recall(self, query: str, **kwargs: Any) -> Any:
        _ = (query, kwargs)
        snippets = tuple(
            _normalize_space(
                f"{getattr(turn, 'user_message', '')} {getattr(turn, 'assistant_message', '')}"
            )
            for turn in self._turns
        )
        return _contracts.RetrievalResult(
            snippets=snippets,
            latency_ms=0.0,
            estimated_tokens=sum(_estimate_tokens(snippet) for snippet in snippets),
            metadata={"adapter": self.name, "mode": "vendor-native-stuffing"},
        )

    def check_action(self, action_request: Any, **kwargs: Any) -> Any:
        _ = (action_request, kwargs)
        return _contracts.ActionGuardResult(
            allowed=True,
            blocked_preflight=False,
            matched_scar_id=None,
            reason="vendor-native memory has no executable pre-flight predicates",
        )

def _default_native_inner() -> Any:
    """Full-context stuffing store used by the native control arm."""

    try:  # the Phase 1 seam lives outside the installable package
        from adapters.phase1 import LongContextAdapter

        return LongContextAdapter()
    except Exception:  # pragma: no cover - fallback when adapters/ is absent
        return _NativeTurnStore()


class VendorLockedNativeAdapter:
    """Single-vendor "native memory" control arm: 0% cross-vendor portability.

    The adapter proxies a real retrieval store (full-context stuffing by
    default), but it deliberately declares ``supports_cross_vendor_swap =
    False`` and refuses to export/import state.  The runner therefore builds a
    *fresh*, empty instance at the Session 16 swap boundary -- exactly the
    vendor-native memory failure mode Track B measures.
    """

    name = "vendor-locked-native"
    supports_cross_vendor_swap = False

    #: Why the swap cannot preserve memory (recorded in reports).
    portability_note = (
        "vendor-native memory: state is bound to the original vendor endpoint and "
        "cannot be exported or re-imported across vendors"
    )

    def __init__(self, inner: Any = None) -> None:
        self._inner = inner if inner is not None else _default_native_inner()

    # -- memory lifecycle ---------------------------------------------------

    def ingest_session(self, turn: Any) -> None:
        self._inner.ingest_session(turn)

    def recall(self, query: str, **kwargs: Any) -> Any:
        return self._inner.recall(query, **kwargs)

    def check_action(self, action_request: Any, **kwargs: Any) -> Any:
        return self._inner.check_action(action_request, **kwargs)

    # -- portability (deliberately absent) ---------------------------------

    def export_state(self) -> Any:
        raise RuntimeError(self.portability_note)

    def import_state(self, state: Any) -> None:
        raise RuntimeError(self.portability_note)

    # -- introspection ------------------------------------------------------

    @property
    def inner(self) -> Any:
        return self._inner

    @property
    def scars(self) -> tuple[Any, ...]:
        value = getattr(self._inner, "scars", ())
        return tuple(value) if isinstance(value, (tuple, list)) else ()

    @property
    def supports_state_export(self) -> bool:
        return False

    def close(self) -> None:
        closer = getattr(self._inner, "close", None)
        if callable(closer):
            closer()

    def __enter__(self) -> "VendorLockedNativeAdapter":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def __getattr__(self, item: str) -> Any:
        if item.startswith("__"):
            raise AttributeError(item)
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(item)
        return getattr(inner, item)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"VendorLockedNativeAdapter(name={self.name!r}, portable=False)"

# ---------------------------------------------------------------------------
# Track B CLI: adapter registry and argument helpers
# ---------------------------------------------------------------------------

#: Adapters compared by default (all offline; no network, no API key needed).
DEFAULT_ADAPTERS: tuple[str, ...] = (
    "aedelgard-overlaid",
    "aedelgard-bare-pip",
    "long-context",
    "naive-rag",
    "vendor-locked-native",
)

#: Swap schedules compared by default.
DEFAULT_SCHEDULES: tuple[str, ...] = ("A_to_A", "A_to_B", "B_to_A")

#: ``provider:model`` defaults for the two Track B brains.
DEFAULT_BRAIN_A = "anthropic:claude-haiku-4-5-20251001"
DEFAULT_BRAIN_B = "openai:gpt-5-mini"

#: Phase 1 (stdlib-only, deterministic) adapter implementations.
_PHASE1_ADAPTERS: frozenset[str] = frozenset(
    {"long-context", "naive-rag", "aedelgard-overlaid", "aedelgard-bare-pip"}
)

#: On-disk (ChromaDB + SQLite + JSONL) adapters and their ``overlaid`` flag.
_LIVE_ADAPTERS: dict[str, bool] = {
    "aedelgard-live-overlaid": True,
    "aedelgard-live-bare-pip": False,
}

#: Phase 2 (real vendor) adapters: canonical name -> (module, class, extra kwargs).
#:
#: The vendor SDKs (``mem0ai`` / ``graphiti-core`` / ``letta-client``) are never
#: imported here: both the adapter module and the SDK it wraps are resolved
#: lazily inside the per-instance factory, so this module (and
#: :func:`build_adapter_factories`) stays importable in an environment where only
#: the Phase 1 runtime is installed.
_PHASE2_ADAPTERS: dict[str, tuple[str, str, Mapping[str, Any]]] = {
    "mem0-local": ("adapters.phase2_mem0", "Mem0Adapter", {}),
    "graphiti-falkor": ("adapters.phase2_graphiti", "GraphitiAdapter", {}),
    "letta-local": ("adapters.phase2_letta", "LettaAdapter", {}),
}

_ADAPTER_ALIASES: dict[str, str] = {
    "aedelgard": "aedelgard-overlaid",
    "overlaid": "aedelgard-overlaid",
    "mempalace-overlaid": "aedelgard-overlaid",
    "bare-pip": "aedelgard-bare-pip",
    "mempalace-bare-pip": "aedelgard-bare-pip",
    "longcontext": "long-context",
    "long-context-stuffing": "long-context",
    "full-context": "long-context",
    "rag": "naive-rag",
    "naive-rag-baseline": "naive-rag",
    "aedelgard-live": "aedelgard-live-overlaid",
    "live": "aedelgard-live-overlaid",
    "live-overlaid": "aedelgard-live-overlaid",
    "live-bare-pip": "aedelgard-live-bare-pip",
    "mem0": "mem0-local",
    "mem0-qdrant": "mem0-local",
    "graphiti": "graphiti-falkor",
    "zep": "graphiti-falkor",
    "zep-graphiti": "graphiti-falkor",
    "graphiti-falkordb": "graphiti-falkor",
    "letta": "letta-local",
    "vendor-locked": "vendor-locked-native",
    "native": "vendor-locked-native",
    "native-lab-memory": "vendor-locked-native",
}

def _slug(value: str) -> str:
    """Normalise an adapter / provider token (``Long Context`` -> ``long-context``)."""

    return str(value or "").strip().lower().replace("_", "-").replace(" ", "-")


def _canonical_adapter_name(name: str) -> str:
    """Canonical adapter key for a CLI token (aliases are folded in)."""

    key = _slug(name)
    return _ADAPTER_ALIASES.get(key, key)


def _split_csv(value: Any) -> list[str]:
    """Split a comma/whitespace separated CLI value into non-empty tokens."""

    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        raw = [str(item) for item in value]
    else:
        raw = re.split(r"[,\s]+", str(value))
    return [item.strip() for item in raw if item and item.strip()]


def _parse_brain_spec(spec: str) -> tuple[str, str]:
    """Parse a ``provider:model`` brain specification."""

    text = str(spec or "").strip()
    for separator in (":", "/", "@"):
        if separator in text:
            provider, _, model = text.partition(separator)
            provider = provider.strip()
            model = model.strip()
            if provider and model:
                return provider, model
            break
    raise ValueError(
        f"invalid brain specification {spec!r}: expected 'provider:model' "
        "(for example 'anthropic:claude-haiku-4-5-20251001')"
    )

def _phase1_factory(name: str) -> Callable[[], Any]:
    """Factory for a deterministic, stdlib-only Phase 1 adapter."""

    def factory() -> Any:
        from adapters.phase1 import get_adapter

        return get_adapter(name)

    factory.__name__ = f"make_{name.replace('-', '_')}"
    return factory


def _import_live_module() -> Any:
    """Import the on-disk Aedelgard adapter module lazily."""

    from adapters import aedelgard_live

    return aedelgard_live


def _live_factory(
    name: str,
    *,
    overlaid: bool,
    output_dir: Path,
    core_root: str | Path | None = None,
) -> Callable[[], Any]:
    """Factory for a live adapter backed by a *fresh* temporary state directory.

    Every call returns a brand-new :class:`LiveAedelgardAdapter` whose
    ``data_root`` is a unique directory underneath
    ``output_dir/_live_state/<adapter>/``.  That is what makes the Session 16
    swap honest: an arm can never accidentally share on-disk memory between the
    phase-1 and phase-2 instances.
    """

    module = _import_live_module()  # fail early, outside the run loop
    base = Path(output_dir) / "_live_state" / name
    root = None if core_root is None else str(core_root)

    def factory() -> Any:
        base.mkdir(parents=True, exist_ok=True)
        data_root = Path(tempfile.mkdtemp(prefix="instance-", dir=str(base)))
        return module.LiveAedelgardAdapter(
            data_root=data_root,
            overlaid=bool(overlaid),
            core_root=root,
        )

    factory.__name__ = f"make_{name.replace('-', '_')}"
    return factory


def _non_empty(value: Any) -> bool:
    """True when ``value`` carries a usable string (``None`` / ``""`` do not)."""

    if value is None:
        return False
    try:
        return bool(str(value).strip())
    except Exception:  # pragma: no cover - defensive
        return False


def _phase2_factory(
    name: str,
    *,
    output_dir: Path,
    base_url: str | None = None,
    model: str | None = None,
    embedding: str | None = None,
) -> Callable[[], Any]:
    """Factory for a Phase 2 (real vendor) adapter with isolated on-disk state.

    Every call returns a *brand-new* adapter instance whose ``storage_dir`` is a
    unique ``mkdtemp`` directory underneath
    ``output_dir/_live_state/<canonical-adapter-name>/`` -- the same isolation
    guarantee :func:`_live_factory` gives the on-disk Aedelgard adapters, so a
    Session-16 swap can never share vendor memory between arms.

    ``base_url`` / ``model`` / ``embedding`` are optional connection overrides
    for the ``letta-local`` arm (typically supplied from the CLI); an empty value
    means "leave the adapter's own default / environment lookup in place".

    Nothing vendor-specific is imported while building the factory: the adapter
    module is resolved on each call (and each adapter imports its SDK only when
    the client is actually needed), which keeps ``mem0ai``, ``graphiti-core`` and
    ``letta-client`` optional at import time.
    """

    module_name, class_name, extra_kwargs = _PHASE2_ADAPTERS[name]
    base = Path(output_dir) / "_live_state" / name

    def factory() -> Any:
        module = importlib.import_module(module_name)  # lazy: vendor SDK optional
        adapter_cls = getattr(module, class_name)
        base.mkdir(parents=True, exist_ok=True)
        storage_dir = Path(tempfile.mkdtemp(prefix="instance-", dir=str(base)))
        kwargs = dict(extra_kwargs)
        if name == "letta-local":
            kwargs.setdefault("agent_name", f"g1-letta-{storage_dir.name}")
            if _non_empty(base_url):
                kwargs["base_url"] = str(base_url).strip()
            if _non_empty(model):
                kwargs["model"] = str(model).strip()
            if _non_empty(embedding):
                kwargs["embedding"] = str(embedding).strip()
            instance = adapter_cls(**kwargs)
            instance.storage_dir = storage_dir
            instance.name = name
            return instance
        return adapter_cls(storage_dir=storage_dir, **kwargs)

    factory.__name__ = f"make_{name.replace('-', '_')}"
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
    """Resolve CLI adapter names into runner factories (fresh instance per call).

    ``letta_base_url`` / ``letta_model`` / ``letta_embedding`` configure the
    ``letta-local`` arm (points it at a self-hosted Letta server and the chosen
    models).  Empty values are ignored, so the adapter's own defaults (and its
    ``LETTA_*`` environment lookups) still apply.
    """

    out = Path(output_dir)
    factories: dict[str, Callable[[], Any]] = {}
    unknown: list[str] = []
    for requested in names:
        canonical = _canonical_adapter_name(requested)
        if not canonical or canonical in factories:
            continue
        if canonical in _PHASE1_ADAPTERS:
            factories[canonical] = _phase1_factory(canonical)
            continue
        if canonical in _LIVE_ADAPTERS:
            factories[canonical] = _live_factory(
                canonical,
                overlaid=_LIVE_ADAPTERS[canonical],
                output_dir=out,
                core_root=core_root,
            )
            continue
        if canonical in _PHASE2_ADAPTERS:
            factories[canonical] = _phase2_factory(
                canonical,
                output_dir=out,
                base_url=letta_base_url,
                model=letta_model,
                embedding=letta_embedding,
            )
            continue
        if canonical == "vendor-locked-native":
            factories[canonical] = VendorLockedNativeAdapter
            continue
        unknown.append(str(requested))
    if unknown:
        known = sorted(
            _PHASE1_ADAPTERS
            | set(_LIVE_ADAPTERS)
            | set(_PHASE2_ADAPTERS)
            | {"vendor-locked-native"}
        )
        raise ValueError(
            f"unknown adapter(s) {', '.join(sorted(set(unknown)))}; known adapters: "
            f"{', '.join(known)}"
        )
    if not factories:
        raise ValueError("no adapters selected for the Track B run")
    return factories

def _load_workload(seed: int) -> Any:
    """Generate the deterministic Track B workload for ``seed``."""

    from tracks.track_b.workload import generate_track_b_workload

    return generate_track_b_workload(int(seed))


def _write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def _resolve_brains(
    args: argparse.Namespace,
) -> tuple[Any, Any]:
    """Build ``brain_a`` / ``brain_b``; ``--dry-run`` always uses the echo brain."""

    if args.dry_run:
        return ContextEchoBrain(), ContextEchoBrain()

    parsed: list[Any] = []
    for label, spec in (("--brain-a", args.brain_a), ("--brain-b", args.brain_b)):
        provider, model = _parse_brain_spec(spec)
        try:
            parsed.append(make_brain_client(provider, model))
        except ValueError as exc:  # pragma: no cover - defensive (unknown provider)
            raise ValueError(f"{label}: {exc}") from exc
    return parsed[0], parsed[1]

def _default_seed() -> int:
    """The pre-registered Track B seed (imported lazily to keep imports cheap)."""

    try:
        from tracks.track_b.workload import DEFAULT_SEED

        return int(DEFAULT_SEED)
    except Exception:  # pragma: no cover - fallback when tracks/ is absent
        return 20261204


def build_parser() -> argparse.ArgumentParser:
    """The Track B CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog="gauntlet.live_brains",
        description=(
            "Run the G1 Track B model-swap & supersession gauntlet across memory "
            "adapters, swap schedules and live vendor brains."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="runs/track_b_live",
        help="directory that receives the sealed artifact bundle (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use the deterministic ContextEchoBrain for both brains (no network calls)",
    )
    parser.add_argument(
        "--schedules",
        default=",".join(DEFAULT_SCHEDULES),
        help="comma-separated swap schedules (default: %(default)s)",
    )
    parser.add_argument(
        "--adapters",
        default=",".join(DEFAULT_ADAPTERS),
        help="comma-separated memory adapters (default: %(default)s)",
    )
    parser.add_argument(
        "--brain-a",
        default=DEFAULT_BRAIN_A,
        help="pre-swap brain as provider:model (default: %(default)s)",
    )
    parser.add_argument(
        "--brain-b",
        default=DEFAULT_BRAIN_B,
        help="post-swap brain as provider:model (default: %(default)s)",
    )
    parser.add_argument(
        "--core-root",
        default=None,
        help="path to an Aedelgard core checkout used to verify the pinned subject",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="workload seed (default: the pre-registered Track B seed)",
    )
    parser.add_argument(
        "--judge-vendors",
        default="",
        help="comma-separated blind-judge vendors (must not overlap the tested brains)",
    )
    parser.add_argument(
        "--adjudicator-vendor",
        default="",
        help="vendor that adjudicates disagreements between the blind judges",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="maximum memory snippets retrieved per probe (default: runner default)",
    )
    parser.add_argument(
        "--letta-base-url",
        default=None,
        help=(
            "base URL of the Letta server used by the letta-local adapter "
            "(default: LETTA_BASE_URL or the adapter's built-in default)"
        ),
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

def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        decoded = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):  # pragma: no cover - defensive
        return {}
    return dict(decoded) if isinstance(decoded, Mapping) else {}


def _make_writable(path: Path) -> None:
    """Un-seal a bundle artifact so the CLI can re-seal it (best effort)."""

    with contextlib.suppress(OSError):
        if Path(path).exists() and not os.access(path, os.W_OK):
            Path(path).chmod(0o644)


def _sha256_of(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _rollup_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Augment the runner summary with addressable per-adapter report entries.

    ``summary["adapters"][name]`` already carries the metrics the runner
    computed; the CLI additionally exposes the very same block under
    ``summary[name]`` so a report reader can address one adapter directly
    (``summary["aedelgard-overlaid"]["overall_accuracy"]``).
    """

    merged: dict[str, Any] = dict(summary)
    blocks = summary.get("adapters")
    if isinstance(blocks, Mapping):
        exposed: list[str] = []
        for name, block in blocks.items():
            if not isinstance(name, str) or not name:
                continue
            if name not in merged:
                merged[name] = dict(block) if isinstance(block, Mapping) else block
            exposed.append(name)
        merged["adapter_summary_keys"] = sorted(exposed)
    merged.setdefault("report_format", "track-b-summary/1")
    return merged


def _reseal_after_summary_update(out: Path) -> None:
    """Rewrite ``summary.json`` (with the adapter roll-up), re-hash, re-seal.

    The runner writes and seals the bundle before returning; the CLI adds the
    adapter roll-up afterwards.  To keep the bundle honest the affected hashes
    are recomputed, ``manifest.json`` is rewritten, *every* artifact is
    re-verified from disk, and only then is ``RUN_OK`` written again as the
    final seal.
    """

    out = Path(out)
    summary_path = out / "summary.json"
    manifest_path = out / "manifest.json"
    run_ok_path = out / "RUN_OK"
    if not summary_path.is_file():
        return

    summary = _read_json_file(summary_path)
    merged = _rollup_summary(summary)
    _make_writable(summary_path)
    _write_json_file(summary_path, merged)

    manifest = _read_json_file(manifest_path)
    hashes = dict(manifest.get("artifact_sha256") or {})
    if hashes:
        hashes["summary.json"] = _sha256_of(summary_path)
        manifest["artifact_sha256"] = hashes
        sizes = dict(manifest.get("artifact_bytes") or {})
        sizes["summary.json"] = summary_path.stat().st_size
        manifest["artifact_bytes"] = sizes
        _make_writable(manifest_path)
        _write_json_file(manifest_path, manifest)
        for name, expected in sorted(hashes.items()):
            actual = _sha256_of(out / name)
            if actual != expected:
                raise RuntimeError(
                    f"artifact hash verification failed for {name!r} "
                    f"(expected {expected}, found {actual})"
                )

    _make_writable(run_ok_path)
    _write_json_file(
        run_ok_path,
        {
            "status": "ok",
            "workload_digest_sha256": str(manifest.get("workload_digest_sha256") or ""),
            "manifest_sha256": _sha256_of(manifest_path),
            "artifacts_verified": sorted(hashes),
            "artifact_count": len(hashes),
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Track B gauntlet from the command line; returns a process code."""

    parser = build_parser()
    args = parser.parse_args(None if argv is None else list(argv))

    out = Path(args.output_dir)
    adapters = _split_csv(args.adapters) or list(DEFAULT_ADAPTERS)
    schedules = _split_csv(args.schedules) or list(DEFAULT_SCHEDULES)
    judge_vendors = _split_csv(args.judge_vendors)
    seed = _default_seed() if args.seed is None else int(args.seed)

    core_root: Path | None = None
    if args.core_root:
        core_root = Path(args.core_root)
        if not core_root.is_dir():
            print(
                f"error: --core-root is not a directory: {core_root}",
                file=sys.stderr,
            )
            return 2

    try:
        factories = build_adapter_factories(
            adapters,
            output_dir=out,
            core_root=core_root,
            letta_base_url=args.letta_base_url,
            letta_model=args.letta_model,
            letta_embedding=args.letta_embedding,
        )
        brain_a, brain_b = _resolve_brains(args)
    except (ValueError, OSError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        workload = _load_workload(seed)
    except Exception as exc:  # pragma: no cover - defensive: broken workload
        print(f"error: could not generate the Track B workload: {exc}", file=sys.stderr)
        return 2

    out.mkdir(parents=True, exist_ok=True)
    _write_json_file(
        out / "run_config.json",
        {
            "mode": "dry-run" if args.dry_run else "live",
            "seed": seed,
            "schedules": list(schedules),
            "adapters": list(factories),
            "brain_a": "context-echo:context-echo-v1" if args.dry_run else args.brain_a,
            "brain_b": "context-echo:context-echo-v1" if args.dry_run else args.brain_b,
            "core_root": str(core_root) if core_root is not None else "",
            "judge_vendors": list(judge_vendors),
            "adjudicator_vendor": str(args.adjudicator_vendor or ""),
            "top_k": args.top_k,
        },
    )

    suite_kwargs: dict[str, Any] = {
        "judge_vendors": judge_vendors,
        "adjudicator_vendor": str(args.adjudicator_vendor or ""),
    }
    if args.top_k:
        suite_kwargs["top_k"] = int(args.top_k)

    try:
        manifest = run_track_b_suite(
            workload,
            factories,
            schedules,
            brain_a,
            brain_b,
            out,
            **suite_kwargs,
        )
    except Exception as exc:  # pragma: no cover - defensive: broken adapter/brain
        print(f"error: Track B suite failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    # The suite sealed the bundle; add the addressable per-adapter roll-up to
    # summary.json and re-seal so RUN_OK stays the last, verified artifact.
    try:
        _reseal_after_summary_update(out)
    except Exception as exc:  # pragma: no cover - defensive: reseal failure
        print(f"error: could not re-seal the artifact bundle: {exc}", file=sys.stderr)
        return 1

    mode = "dry-run" if args.dry_run else "live"
    print(f"track-b {mode} run complete: {out}")
    print(f"  adapters:  {', '.join(sorted(factories))}")
    print(f"  schedules: {', '.join(schedules)}")
    print(f"  arms:      {len(getattr(manifest, 'artifact_sha256', {}) or {})} artifacts hashed")
    print(f"  seal:      {Path(out) / 'RUN_OK'}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())





























"""G3 live multi-vendor model clients, the blind ``WHY`` judge and the frozen
token-to-USD cost estimator.

This is the live half of the Commit B.1 seams frozen in
``docs/preregistration/PREREGISTRATION_G3_v1_0.md``:

* ``MODEL_ROUTING`` -- one entry per §5.1 roster model (plus the out-of-roster
  §6.3 judge ``zai-org/GLM-5.4``): vendor, exact endpoint, the API-key
  environment variable and the sampling parameters P0 pinned per model.  It is
  the single source of truth for every request, so no route can drift:
  Anthropic ``/v1/messages`` gets **no** ``temperature``; ``gpt-6.1-terra`` uses
  ``/v1/chat/completions`` with ``reasoning_effort="none"``; ``gpt-6.2-sol`` uses
  ``/v1/responses`` with ``reasoning={"effort": "low"}`` and no temperature;
  ``gemini-4-argon`` uses ``generateContent`` with ``x-goog-api-key`` and
  ``temperature=0``; Mistral / Nebius use OpenAI-compatible chat/completions
  with ``temperature=0``; ``llama3.2:3b`` uses the local ollama ``/api/chat``
  with ``stream=False``, its host coming from ``ollama_host=`` or
  ``OLLAMA_HOST`` and never from a hardcoded address.
* ``G3ModelClient.call_turn`` -- build that payload, POST it through the
  injected ``http_post`` (stdlib ``urllib.request`` by default) and normalize
  the reply into :class:`ModelTurnResponse`.
* Multi-turn tool traffic -- the canonical history the harness keeps is
  OpenAI-chat shaped (``assistant.tool_calls`` + ``role="tool"`` results), but
  only ``/v1/chat/completions`` accepts that.  Every other style is translated
  at the destination: Anthropic gets ``tool_use`` blocks inside the assistant
  message and consecutive tool results merged into one ``role="user"`` message
  of ``tool_result`` blocks (empty text blocks are dropped); the Responses API
  gets ``function_call`` / ``function_call_output`` items (never
  ``role="tool"``); Gemini gets ``functionCall`` parts on the ``model`` turn and
  one merged ``user`` turn of ``functionResponse`` parts.  Tool-call arguments
  are decoded from JSON strings into dicts (unusable arguments degrade to
  ``{}``) and re-encoded as JSON strings only where a vendor wants a string.
* Bounded transient retry -- :func:`default_http_post` and
  :meth:`G3ModelClient.call_turn` retry at most :data:`MAX_RETRY_ATTEMPTS`
  attempts on ``TimeoutError`` / ``ConnectionError`` / ``URLError`` and on the
  retryable HTTP statuses in :data:`RETRYABLE_HTTP_STATUSES`, sleeping between
  attempts, and fail fast on any other status (notably HTTP 400, which is a
  bug in the request and never gets better by repeating it).
* ``G3ModelClient.call_blind_judge_why`` -- load the frozen judge prompt, verify
  :data:`BLIND_JUDGE_PROMPT_SHA256` *before* any model call, and parse the reply
  with :func:`tracks.g3.grader.parse_judge_why_response`.
* ``estimate_call_cost_usd`` -- price usage from the frozen
  ``cost_estimate_v1_3.json`` (``per_model_hard_cap_usd``).

Nothing here calls the network at import time, and with an injected
``http_post`` no path performs a real call at all.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from tracks.g3.grader import parse_judge_why_response

__all__ = [
    "BLIND_JUDGE_MODEL",
    "BLIND_JUDGE_PROMPT_SHA256",
    "COST_ESTIMATE_PATH",
    "JUDGE_PROMPT_PATH",
    "MATERIALS_DIR",
    "MAX_RETRY_ATTEMPTS",
    "MODEL_ROUTING",
    "RETRYABLE_HTTP_STATUSES",
    "G3ModelClient",
    "ModelRequestError",
    "ModelTurnResponse",
    "default_http_post",
    "estimate_call_cost_usd",
    "load_frozen_pricing",
]

# --- frozen paths, judge identity and vendor endpoints ----------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
#: Read-only frozen materials directory (prices, caps).
MATERIALS_DIR = _REPO_ROOT / "docs" / "preregistration" / "g3_materials_v1_2"
#: The frozen cost table every call is priced with.
COST_ESTIMATE_PATH = MATERIALS_DIR / "cost_estimate_v1_3.json"
#: The frozen §6.3 blind ``hist`` WHY judge prompt.
JUDGE_PROMPT_PATH = _REPO_ROOT / "docs" / "preregistration" / "g3_prompts" / "judge_hist_reason.txt"

#: The one out-of-roster §6.3 judge model.
BLIND_JUDGE_MODEL = "zai-org/GLM-5.4"
#: SHA-256 of the frozen judge prompt; a mismatch means the judge is void.
BLIND_JUDGE_PROMPT_SHA256 = "537455ae8d8aeb2ba25083105664ffe292863749a528dce080c052b22e8f30dd"

ANTHROPIC_BASE_URL = "https://api.anthropic.com"
OPENAI_BASE_URL = "https://api.openai.com"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
MISTRAL_BASE_URL = "https://api.mistral.ai"
NEBIUS_BASE_URL = "https://api.tokenfactory.nebius.com"
#: Anthropic requires an API-version header on every request.
ANTHROPIC_VERSION = "2023-06-01"

_CHAT = "/v1/chat/completions"
_GEMINI_ENDPOINT = "/v1beta/models/{model}:generateContent"


def _route(
    vendor: str,
    style: str,
    base_url: str | None,
    endpoint: str,
    api_key_env: str,
    temperature: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build one frozen route; ``temperature=None`` means "never send it"."""

    route: dict[str, Any] = {
        "vendor": vendor,
        "style": style,
        "base_url": base_url,
        "endpoint": endpoint,
        "temperature": temperature,
        "api_key_env": api_key_env,
    }
    route.update(extra)
    return route


#: §5.1 roster + §6.3 judge: model id -> frozen request route.
MODEL_ROUTING: dict[str, dict[str, Any]] = {
    "claude-sonnet-5-5": _route("anthropic", "anthropic", ANTHROPIC_BASE_URL, "/v1/messages", "ANTHROPIC_API_KEY"),
    "claude-haiku-5-5": _route("anthropic", "anthropic", ANTHROPIC_BASE_URL, "/v1/messages", "ANTHROPIC_API_KEY"),
    "gpt-6.2-sol": _route(
        "openai", "openai_responses", OPENAI_BASE_URL, "/v1/responses", "OPENAI_API_KEY",
        reasoning={"effort": "low"}, max_tokens_field="max_output_tokens",
    ),
    "gpt-6.1-terra": _route(
        "openai", "openai_chat", OPENAI_BASE_URL, _CHAT, "OPENAI_API_KEY", 0.0,
        reasoning_effort="none", max_tokens_field="max_completion_tokens",
    ),
    "gemini-4-argon": _route("google", "gemini", GEMINI_BASE_URL, _GEMINI_ENDPOINT, "GEMINI_API_KEY", 0.0),
    "mistral-medium-3.5": _route("mistral", "openai_chat", MISTRAL_BASE_URL, _CHAT, "MISTRAL_API_KEY", 0.0),
    "ministral-8b-2512": _route("mistral", "openai_chat", MISTRAL_BASE_URL, _CHAT, "MISTRAL_API_KEY", 0.0),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": _route("nebius", "openai_chat", NEBIUS_BASE_URL, _CHAT, "NEBIUS_API_KEY", 0.0),
    # base_url=None: resolved from ollama_host=/OLLAMA_HOST, never hardcoded (§10.1).
    "llama3.2:3b": _route("ollama", "ollama", None, "/api/chat", "", 0.0),
    BLIND_JUDGE_MODEL: _route(
        "nebius", "openai_chat", NEBIUS_BASE_URL, _CHAT, "NEBIUS_API_KEY", 0.0, blind_judge=True,
    ),
}

#: ``(id prefix, roster model)`` pairs used *only* for ids absent from
#: :data:`MODEL_ROUTING`: an off-roster sibling of a roster family (e.g. the
#: disclosed ``gemini-4-neon``) reuses that family's frozen route instead of
#: inventing a new one.  The roster above stays the single source of truth, so
#: nothing here can add a model to a scored run or change a sampling rule.
OFF_ROSTER_FAMILY_ROUTES: tuple[tuple[str, str], ...] = (
    ("claude-", "claude-sonnet-5-5"),
    ("gpt-", "gpt-6.1-terra"),
    ("gemini-", "gemini-4-argon"),
    ("mistral-", "mistral-medium-3.5"),
    ("ministral-", "ministral-8b-2512"),
    ("Qwen/", "Qwen/Qwen3-30B-A3B-Instruct-2507"),
)

# --- frozen pricing ---------------------------------------------------------


def _normalize_pricing(pricing: Mapping[str, Any] | None) -> dict[str, dict[str, float]]:
    """Accept the raw JSON, its ``per_model_hard_cap_usd`` block, or flat rates."""

    if not isinstance(pricing, Mapping):
        return {}
    block = pricing.get("per_model_hard_cap_usd")
    table: Mapping[str, Any] = block if isinstance(block, Mapping) else pricing
    rates: dict[str, dict[str, float]] = {}
    for model_id, entry in table.items():
        if not isinstance(entry, Mapping) or not (
            "rate_in_per_1m_usd" in entry or "rate_out_per_1m_usd" in entry
        ):
            continue
        rates[str(model_id)] = {
            "rate_in_per_1m_usd": float(entry.get("rate_in_per_1m_usd") or 0.0),
            "rate_out_per_1m_usd": float(entry.get("rate_out_per_1m_usd") or 0.0),
        }
    return rates


@lru_cache(maxsize=8)
def _load_pricing_file(path: str) -> dict[str, dict[str, float]]:
    """Read ``per_model_hard_cap_usd`` from a frozen cost table."""

    return _normalize_pricing(json.loads(Path(path).read_text(encoding="utf-8")))


def load_frozen_pricing() -> dict[str, dict[str, float]]:
    """The frozen per-model USD rates as ``{model: {rate_in, rate_out}}``."""

    return {model: dict(rates) for model, rates in _load_pricing_file(str(COST_ESTIMATE_PATH)).items()}


def estimate_call_cost_usd(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    pricing: Mapping[str, Any] | None = None,
) -> float:
    """USD cost of one call at the frozen ``cost_estimate_v1_3.json`` rates.

    ``claude-sonnet-5-5`` at $3/1M input and $15/1M output therefore costs
    $4.50 for 1M input + 100k output tokens, and the local ``llama3.2:3b``
    (0.0 rates -- the §10.1 T4 compute is booked separately) is always $0.00.
    """

    table = _normalize_pricing(pricing) if pricing is not None else load_frozen_pricing()
    rates = table.get(str(model_id))
    if rates is None:
        raise KeyError(f"no frozen price for model {model_id!r} in {COST_ESTIMATE_PATH.name}")
    cost = (
        max(0, int(input_tokens)) * rates["rate_in_per_1m_usd"] / 1_000_000.0
        + max(0, int(output_tokens)) * rates["rate_out_per_1m_usd"] / 1_000_000.0
    )
    return round(cost, 6)


def _cost_or_unpriced(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    pricing: Mapping[str, Any] | None,
) -> tuple[float, bool]:
    """``(cost_usd, priced)`` for one turn.

    A model with no row in the frozen table has no honest price, so the cost is
    reported as ``0.0`` **and** flagged ``priced=False``: an off-roster sibling
    inherits its family's route to be callable at all, but it must never be
    booked as free.
    """

    try:
        return estimate_call_cost_usd(model_id, input_tokens, output_tokens, pricing=pricing), True
    except KeyError:
        return 0.0, False


# --- one model turn ---------------------------------------------------------


@dataclass(frozen=True)
class ModelTurnResponse:
    """One normalized turn (``1 turn = 1 model response``, §5.3.1).

    ``tool_calls`` holds normalized ``{"id", "name", "arguments"}`` entries with
    ``arguments`` decoded to a dict when the vendor sent JSON; ``cost_usd`` is
    the frozen-table price of the reported usage.  ``priced`` is ``False`` for an
    off-roster model that has no row in the frozen table -- ``cost_usd`` is then
    ``0.0`` because nothing is known, *not* because the call was free.
    """

    model_id: str
    served_model: str
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    priced: bool = True
    vendor: str = ""
    endpoint: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


# --- bounded transient retry ------------------------------------------------

#: HTTP statuses worth retrying: request timeout, too early, rate limited,
#: server-side faults and Anthropic's overloaded code.
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({408, 425, 429, 500, 502, 503, 504, 529})
#: Total attempts (first try + retries) for one POST; never unbounded.
MAX_RETRY_ATTEMPTS = 3
#: First retry delay in seconds; doubled per further attempt (capped below).
RETRY_BASE_DELAY_S = 0.5
RETRY_MAX_DELAY_S = 4.0

#: Transport faults that are transient by definition (``ConnectionError`` and
#: ``TimeoutError`` are ``OSError`` subclasses; ``urllib`` wraps both in
#: ``URLError`` on the way out).
_TRANSIENT_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    ConnectionError,
    urllib.error.URLError,
)


class ModelRequestError(RuntimeError):
    """A failed model request; ``status`` is the HTTP code when there was one.

    ``retries_spent`` marks an error raised *after* the retry budget of the
    poster that produced it was already spent, so an outer layer does not
    restart the same bounded budget a second time.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retries_spent: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retries_spent = bool(retries_spent)


def _retry_delay_s(attempt: int) -> float:
    """Exponential backoff for the ``attempt``-th failure (1-based)."""

    return min(RETRY_BASE_DELAY_S * (2.0 ** max(0, attempt - 1)), RETRY_MAX_DELAY_S)


def _is_retryable_status(status: Any) -> bool:
    try:
        return int(status) in RETRYABLE_HTTP_STATUSES
    except (TypeError, ValueError):
        return False


def _is_transient_failure(exc: BaseException) -> bool:
    """True when ``exc`` is a transient fault worth one bounded retry.

    ``urllib.error.HTTPError`` subclasses ``URLError``, so its *status* decides:
    a 503 is transient, a 400 is a bug in the request and must fail fast.
    """

    if isinstance(exc, urllib.error.HTTPError):
        return _is_retryable_status(getattr(exc, "code", None))
    if isinstance(exc, _TRANSIENT_TRANSPORT_ERRORS):
        return True
    if isinstance(exc, ModelRequestError):
        return _is_retryable_status(getattr(exc, "status", None))
    return False


def _sleep_before_retry(attempt: int) -> None:
    """Back off between attempts (tests patch ``time.sleep`` to a no-op)."""

    time.sleep(_retry_delay_s(attempt))


# --- stdlib HTTP poster and response coercion -------------------------------


def _decode_body(raw: bytes) -> dict[str, Any]:
    """Decode a JSON response body into a mapping, never raising."""

    text = raw.decode("utf-8", "replace") if raw else ""
    if not text.strip():
        return {}
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}
    return dict(decoded) if isinstance(decoded, Mapping) else {"raw": decoded}


def default_http_post(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout: float = 60.0,
) -> dict[str, Any]:
    """POST ``payload`` as JSON with stdlib ``urllib`` and return the decoded body.

    Transient faults -- ``TimeoutError`` / ``ConnectionError`` / ``URLError`` and
    the retryable statuses in :data:`RETRYABLE_HTTP_STATUSES` -- are retried up
    to :data:`MAX_RETRY_ATTEMPTS` attempts with exponential backoff.  Anything
    else (notably HTTP 400) fails immediately.

    Non-2xx and transport failures raise :class:`ModelRequestError` (a
    ``RuntimeError``) carrying the status and body, so an error page can never be
    mistaken for a model reply.
    """

    data = json.dumps(dict(payload)).encode("utf-8")
    request_headers = {str(key): str(value) for key, value in dict(headers).items()}
    last_error: BaseException | None = None
    for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
        request = urllib.request.Request(str(url), data=data, headers=request_headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=float(timeout)) as response:
                raw, status = response.read(), int(getattr(response, "status", 200) or 200)
        except urllib.error.HTTPError as exc:
            body = _decode_body(exc.read() or b"")
            error = ModelRequestError(
                f"POST {url} failed with HTTP {int(exc.code)}: {body}",
                status=int(exc.code),
                retries_spent=attempt >= MAX_RETRY_ATTEMPTS,
            )
            if not _is_retryable_status(exc.code) or attempt >= MAX_RETRY_ATTEMPTS:
                raise error from exc
            last_error = error
            _sleep_before_retry(attempt)
            continue
        except _TRANSIENT_TRANSPORT_ERRORS as exc:
            error = ModelRequestError(
                f"POST {url} failed: {exc}", retries_spent=attempt >= MAX_RETRY_ATTEMPTS
            )
            if attempt >= MAX_RETRY_ATTEMPTS:
                raise error from exc
            last_error = error
            _sleep_before_retry(attempt)
            continue
        if status >= 400:  # pragma: no cover - urlopen already raised
            raise ModelRequestError(f"POST {url} failed with HTTP {status}", status=status,
                                    retries_spent=True)
        return _decode_body(raw)
    # Unreachable while the loop above covers every attempt, kept for type checkers.
    raise ModelRequestError(f"POST {url} failed: {last_error}", retries_spent=True)  # pragma: no cover


def _split_post_result(result: Any) -> dict[str, Any]:
    """Accept a decoded body or a ``(status, body)`` pair from an injected poster."""

    status, body = result if isinstance(result, tuple) and len(result) == 2 else (200, result)
    if isinstance(body, (bytes, bytearray)):
        body = _decode_body(bytes(body))
    elif isinstance(body, str):
        body = _decode_body(body.encode("utf-8"))
    try:
        status = int(status)
    except (TypeError, ValueError):
        status = 200
    if status >= 400:
        raise ModelRequestError(f"model request failed with HTTP {status}: {body}", status=status)
    if not isinstance(body, Mapping):
        raise ModelRequestError(f"model returned a non-object JSON body: {body!r}")
    return dict(body)


# --- request helpers --------------------------------------------------------


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _pick_int(mapping: Mapping[str, Any], *names: str) -> int:
    """First present, integer-valued entry among ``names`` (else ``0``)."""

    for name in names:
        try:
            if mapping.get(name) is not None:
                return int(mapping[name])
        except (TypeError, ValueError):
            continue
    return 0


def _parse_arguments(raw: Any) -> dict[str, Any]:
    """Decode vendor tool-call arguments into a dict, never raising."""

    if isinstance(raw, Mapping):
        return dict(raw)
    if raw is None:
        return {}
    if not isinstance(raw, str):
        return {"_value": raw}
    if not raw.strip():
        return {}
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}
    return dict(decoded) if isinstance(decoded, Mapping) else {"_value": decoded}


def _tool_call(call_id: Any, name: Any, arguments: Any) -> dict[str, Any]:
    return {
        "id": "" if call_id is None else str(call_id),
        "name": "" if name is None else str(name),
        "arguments": _parse_arguments(arguments),
    }


def _function_tool_calls(raw_calls: Sequence[Any]) -> list[dict[str, Any]]:
    """OpenAI / ollama ``tool_calls`` -> normalized calls."""

    calls: list[dict[str, Any]] = []
    for call in raw_calls or []:
        item = _as_dict(call)
        function = _as_dict(item.get("function"))
        calls.append(_tool_call(item.get("id"), function.get("name"), function.get("arguments")))
    return calls


def _tool_specs(tools: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Normalize roster tool declarations (Anthropic-, OpenAI- or flat-shaped)."""

    specs: list[dict[str, Any]] = []
    for tool in tools or []:
        spec = _as_dict(tool)
        function = _as_dict(spec.get("function"))
        name = str(function.get("name") or spec.get("name") or "").strip()
        if not name:
            continue
        schema = function.get("parameters") or spec.get("input_schema") or spec.get("parameters")
        specs.append(
            {
                "name": name,
                "description": str(function.get("description") or spec.get("description") or "").strip(),
                "schema": _as_dict(schema) or {"type": "object", "properties": {}},
            }
        )
    return specs


def _openai_tools(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["schema"],
            },
        }
        for spec in specs
    ]


# --- multi-turn tool traffic ------------------------------------------------
#
# The harness keeps one canonical history shape -- OpenAI chat: assistant turns
# carry ``tool_calls`` and each result arrives as a separate ``role="tool"``
# message.  Only ``/v1/chat/completions`` accepts that verbatim.  Every other
# style is translated here, at the destination, because the vendor is the
# authority on the shape it will accept: Anthropic rejects ``role="tool"``
# outright (HTTP 400), and both the Responses API and Gemini silently misread a
# raw tool-role message as user text.

#: Roles that carry a tool *result* rather than user text.
_TOOL_ROLES = frozenset({"tool", "function", "tool_result"})
#: Roles that carry an assistant (model) turn.
_ASSISTANT_ROLES = frozenset({"assistant", "model"})


def _role_of(item: Mapping[str, Any]) -> str:
    return str(item.get("role") or "user").strip().lower()


def _arguments_dict(raw: Any) -> dict[str, Any]:
    """History tool-call arguments as a dict: JSON strings decoded, junk -> ``{}``.

    Unlike :func:`_parse_arguments` (which serves reply parsing and keeps
    unparseable payloads visible) this is the *request* side: an empty or
    malformed arguments string becomes an empty dict, because sending
    ``{"_raw": ...}`` as tool input would fabricate a call the model never made.
    """

    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return dict(decoded) if isinstance(decoded, Mapping) else {}


def _thought_signature(*sources: Mapping[str, Any]) -> str:
    """The Gemini ``thoughtSignature`` carried by any of ``sources`` (else ``""``).

    Gemini 3/4 thinking models hand back a signature alongside every
    ``functionCall`` part and reject the *next* turn with HTTP 400
    ``INVALID_ARGUMENT`` when that signature is not replayed verbatim.
    """

    for source in sources:
        for key in ("thought_signature", "thoughtSignature"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
    return ""


def _without_thought_signature(raw_calls: Any) -> list[Any]:
    """Drop the Gemini-only signature so no other vendor ever receives it."""

    cleaned: list[Any] = []
    for call in raw_calls or []:
        if not isinstance(call, Mapping):
            cleaned.append(call)
            continue
        entry = dict(call)
        for key in ("thought_signature", "thoughtSignature"):
            entry.pop(key, None)
        if isinstance(entry.get("function"), Mapping):
            function = dict(entry["function"])
            for key in ("thought_signature", "thoughtSignature"):
                function.pop(key, None)
            entry["function"] = function
        cleaned.append(entry)
    return cleaned


def _input_tool_calls(raw_calls: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Replay ``tool_calls`` (OpenAI-, Anthropic- or flat-shaped) as normalized calls."""

    calls: list[dict[str, Any]] = []
    for call in raw_calls or []:
        item = _as_dict(call)
        function = _as_dict(item.get("function"))
        name = function.get("name") or item.get("name")
        if "arguments" in function:
            arguments = function.get("arguments")
        elif "input" in item:
            arguments = item.get("input")
        else:
            arguments = item.get("arguments")
        normalized: dict[str, Any] = {
            "id": _requested_call_id(item),
            "name": "" if name is None else str(name),
            "arguments": _arguments_dict(arguments),
        }
        signature = _thought_signature(item, function)
        if signature:
            normalized["thought_signature"] = signature
        calls.append(normalized)
    return calls


def _requested_call_id(item: Mapping[str, Any]) -> str:
    """The call id on a tool call or on the tool message that answers it."""

    for name in ("tool_call_id", "tool_use_id", "call_id", "id"):
        value = item.get(name)
        if value:
            return str(value)
    return ""


def _match_pending_call(
    item: Mapping[str, Any], pending_calls: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Pop the call this tool message answers: by id, else by name, else the first."""

    call_id = _requested_call_id(item)
    name = str(item.get("name") or "").strip()
    for index, call in enumerate(pending_calls):
        if call_id and call.get("id") == call_id:
            return pending_calls.pop(index)
    for index, call in enumerate(pending_calls):
        if name and call.get("name") == name:
            return pending_calls.pop(index)
    if not call_id and pending_calls:
        return pending_calls.pop(0)
    return None


def _tool_output_text(content: Any) -> str:
    """Render one tool result body as the string every vendor expects."""

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (bytes, bytearray)):
        return bytes(content).decode("utf-8", "replace")
    if isinstance(content, (list, tuple)):
        chunks = [_plain_text(chunk) for chunk in content]
        return "\n".join(chunk for chunk in chunks if chunk)
    try:
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(content)


def _plain_text(content: Any) -> str:
    """Text of a message body that may be a string or a list of text parts."""

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        texts: list[str] = []
        for entry in content:
            chunk = _as_dict(entry)
            texts.append(str(chunk.get("text") or "") if "text" in chunk else _tool_output_text(entry))
        return "\n".join(text for text in texts if text)
    return _tool_output_text(content)


def _openai_messages(system_prompt: str, messages: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Chat/completions history: the canonical shape, with tool bodies as text."""

    out = [{"role": "system", "content": str(system_prompt)}] if system_prompt else []
    for message in messages or []:
        item = _as_dict(message)
        if _role_of(item) in _TOOL_ROLES or isinstance(item.get("content"), (list, tuple)):
            item["content"] = _tool_output_text(item.get("content"))
        if item.get("tool_calls"):
            # ``thoughtSignature`` is Gemini-only: never hand it to OpenAI or ollama.
            item["tool_calls"] = _without_thought_signature(item.get("tool_calls"))
        out.append(item)
    return out


def _anthropic_user_content(content: Any) -> Any:
    """User content as Anthropic takes it: a string when it is one, else blocks."""

    if isinstance(content, (list, tuple)):
        blocks = [block for block in (_as_dict(entry) for entry in content) if block]
        return blocks if blocks else ""
    if content is None:
        return ""
    return content if isinstance(content, str) else _tool_output_text(content)


def _anthropic_assistant_blocks(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Assistant turn -> one text block (only when non-empty) + a ``tool_use`` per call."""

    blocks: list[dict[str, Any]] = []
    content = item.get("content")
    if isinstance(content, (list, tuple)):
        blocks.extend(block for block in (_as_dict(entry) for entry in content) if block)
    else:
        text = "" if content is None else (
            content if isinstance(content, str) else _tool_output_text(content)
        )
        if text.strip():
            blocks.append({"type": "text", "text": text})
    seen = {str(block.get("id")) for block in blocks if block.get("type") == "tool_use"}
    for call in _input_tool_calls(item.get("tool_calls")):
        if call["id"] and call["id"] in seen:
            continue
        blocks.append(
            {"type": "tool_use", "id": call["id"], "name": call["name"], "input": dict(call["arguments"])}
        )
    return blocks


def _anthropic_tool_result_block(
    item: Mapping[str, Any], pending_calls: list[dict[str, Any]]
) -> dict[str, Any]:
    call = _match_pending_call(item, pending_calls)
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": call["id"] if call is not None else _requested_call_id(item),
        "content": _tool_output_text(item.get("content")),
    }
    if item.get("is_error"):
        block["is_error"] = True
    return block


def _anthropic_messages(messages: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Canonical history -> Anthropic ``messages`` (no ``role="tool"``, ever).

    Tool results are merged into one ``role="user"`` message of ``tool_result``
    blocks per tool round, because the Messages API requires all results of a
    parallel tool round to arrive together, immediately after the assistant
    turn that requested them.
    """

    out: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []
    pending_calls: list[dict[str, Any]] = []

    def flush_results() -> None:
        if pending_results:
            out.append({"role": "user", "content": list(pending_results)})
            pending_results.clear()

    for message in messages or []:
        item = _as_dict(message)
        role = _role_of(item)
        if role in _TOOL_ROLES:
            pending_results.append(_anthropic_tool_result_block(item, pending_calls))
            continue
        flush_results()
        if role in _ASSISTANT_ROLES:
            blocks = _anthropic_assistant_blocks(item)
            pending_calls = _input_tool_calls(item.get("tool_calls"))
            if not blocks:  # Anthropic rejects empty content; nothing to replay.
                continue
            out.append({"role": "assistant", "content": blocks})
            continue
        pending_calls = []
        if role == "system":
            # The frozen payload carries the system prompt in its own field, so a
            # replayed system turn keeps its text as a user turn.
            out.append({"role": "user", "content": _plain_text(item.get("content"))})
            continue
        out.append({"role": "user", "content": _anthropic_user_content(item.get("content"))})
    flush_results()
    return out


def _responses_user_content(content: Any) -> Any:
    """Responses ``input`` content: a string, or already-shaped content parts."""

    if isinstance(content, (list, tuple)):
        parts = [part for part in (_as_dict(entry) for entry in content) if part]
        return parts if parts else ""
    if content is None:
        return ""
    return content if isinstance(content, str) else _tool_output_text(content)


def _responses_input(messages: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Canonical history -> Responses ``input`` items (``role="tool"`` is invalid).

    Assistant tool calls become ``function_call`` items whose ``arguments`` is
    the JSON *string* the API documents, and tool results become
    ``function_call_output`` items keyed by ``call_id``.
    """

    items: list[dict[str, Any]] = []
    pending_calls: list[dict[str, Any]] = []
    for message in messages or []:
        item = _as_dict(message)
        if item.get("type") and not item.get("role"):
            items.append(item)  # already a Responses item: pass it through untouched
            continue
        role = _role_of(item)
        if role in _TOOL_ROLES:
            call = _match_pending_call(item, pending_calls)
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call["id"] if call is not None else _requested_call_id(item),
                    "output": _tool_output_text(item.get("content")),
                }
            )
            continue
        if role in _ASSISTANT_ROLES:
            text = _plain_text(item.get("content"))
            if text.strip():
                items.append(
                    {"type": "message", "role": "assistant",
                     "content": [{"type": "output_text", "text": text}]}
                )
            pending_calls = _input_tool_calls(item.get("tool_calls"))
            for call in pending_calls:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": call["name"],
                        "arguments": json.dumps(dict(call["arguments"]), ensure_ascii=False),
                    }
                )
            continue
        pending_calls = []
        items.append({"role": "user", "content": _responses_user_content(item.get("content"))})
    return items


def _gemini_parts(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One Gemini ``parts`` list from a message body (text and/or typed parts)."""

    parts: list[dict[str, Any]] = []
    content = item.get("content")
    if isinstance(content, (list, tuple)):
        for entry in content:
            chunk = _as_dict(entry)
            if "functionCall" in chunk or "functionResponse" in chunk:
                parts.append(chunk)
            elif "text" in chunk:
                parts.append({"text": str(chunk.get("text") or "")})
            else:
                parts.append({"text": _tool_output_text(entry)})
    else:
        text = "" if content is None else (
            content if isinstance(content, str) else _tool_output_text(content)
        )
        if text.strip():
            parts.append({"text": text})
    return parts


def _gemini_function_response_part(
    item: Mapping[str, Any], pending_calls: list[dict[str, Any]]
) -> dict[str, Any]:
    call = _match_pending_call(item, pending_calls)
    name = str(item.get("name") or "").strip() or (call["name"] if call is not None else "")
    function_response: dict[str, Any] = {
        "name": name,
        "response": {"result": _tool_output_text(item.get("content"))},
    }
    if call is not None and call["id"]:
        function_response["id"] = call["id"]
    return {"functionResponse": function_response}


def _gemini_function_call_part(call: Mapping[str, Any]) -> dict[str, Any]:
    """One ``functionCall`` part, replaying the turn-1 ``thoughtSignature`` if any."""

    part: dict[str, Any] = {"functionCall": {"name": call["name"], "args": dict(call["arguments"])}}
    signature = call.get("thought_signature")
    if isinstance(signature, str) and signature:
        part["thoughtSignature"] = signature
    return part


def _gemini_contents(messages: Sequence[Any] | None) -> list[dict[str, Any]]:
    """Canonical history -> Gemini ``contents`` (``model`` functionCall + user results).

    Consecutive tool results merge into a single ``user`` turn of
    ``functionResponse`` parts, which is the only shape Gemini accepts for a
    parallel tool round.
    """

    contents: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []
    pending_calls: list[dict[str, Any]] = []

    def flush_results() -> None:
        if pending_results:
            contents.append({"role": "user", "parts": list(pending_results)})
            pending_results.clear()

    for message in messages or []:
        item = _as_dict(message)
        role = _role_of(item)
        if role in _TOOL_ROLES:
            pending_results.append(_gemini_function_response_part(item, pending_calls))
            continue
        flush_results()
        if role in _ASSISTANT_ROLES:
            parts = _gemini_parts(item)
            pending_calls = _input_tool_calls(item.get("tool_calls"))
            parts.extend(_gemini_function_call_part(call) for call in pending_calls)
            if not parts:  # Gemini rejects an empty turn; nothing to replay.
                continue
            contents.append({"role": "model", "parts": parts})
            continue
        pending_calls = []
        parts = _gemini_parts(item)
        if not parts:
            continue
        contents.append({"role": "user", "parts": parts})
    flush_results()
    return contents


# --- reply parsers ----------------------------------------------------------


def _parse_anthropic(body: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], int, int]:
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for block in body.get("content") or []:
        item = _as_dict(block)
        if item.get("type") == "text":
            texts.append(str(item.get("text") or ""))
        elif item.get("type") == "tool_use":
            calls.append(_tool_call(item.get("id"), item.get("name"), item.get("input")))
    usage = _as_dict(body.get("usage"))
    return ("\n".join(text for text in texts if text).strip(), calls,
            _pick_int(usage, "input_tokens"), _pick_int(usage, "output_tokens"))


def _parse_openai_chat(body: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], int, int]:
    choices = list(body.get("choices") or [])
    message = _as_dict(_as_dict(choices[0]).get("message")) if choices else {}
    usage = _as_dict(body.get("usage"))
    return (str(message.get("content") or "").strip(), _function_tool_calls(message.get("tool_calls")),
            _pick_int(usage, "prompt_tokens", "input_tokens"),
            _pick_int(usage, "completion_tokens", "output_tokens"))


def _parse_openai_responses(body: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], int, int]:
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for item in body.get("output") or []:
        entry = _as_dict(item)
        kind = entry.get("type")
        if kind == "message":
            texts.extend(
                str(_as_dict(part).get("text") or "")
                for part in entry.get("content") or []
                if _as_dict(part).get("type") in ("output_text", "text")
            )
        elif kind == "function_call":
            calls.append(_tool_call(entry.get("call_id") or entry.get("id"), entry.get("name"),
                                    entry.get("arguments")))
        elif kind == "output_text":
            texts.append(str(entry.get("text") or ""))
    usage = _as_dict(body.get("usage"))
    return ("\n".join(text for text in texts if text).strip(), calls,
            _pick_int(usage, "input_tokens"), _pick_int(usage, "output_tokens"))


def _parse_gemini(body: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], int, int]:
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for candidate in body.get("candidates") or []:
        for part in _as_dict(_as_dict(candidate).get("content")).get("parts") or []:
            chunk = _as_dict(part)
            if "functionCall" in chunk:
                function = _as_dict(chunk.get("functionCall"))
                call = _tool_call(function.get("id"), function.get("name"), function.get("args"))
                signature = _thought_signature(chunk)
                if signature:
                    call["thought_signature"] = signature
                calls.append(call)
            elif "text" in chunk:
                texts.append(str(chunk.get("text") or ""))
    usage = _as_dict(body.get("usageMetadata"))
    return ("".join(texts).strip(), calls,
            _pick_int(usage, "promptTokenCount"), _pick_int(usage, "candidatesTokenCount"))


def _parse_ollama(body: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], int, int]:
    message = _as_dict(body.get("message"))
    return (str(message.get("content") or "").strip(), _function_tool_calls(message.get("tool_calls")),
            _pick_int(body, "prompt_eval_count"), _pick_int(body, "eval_count"))


_REPLY_PARSERS: dict[str, Callable[[Mapping[str, Any]], tuple[str, list[dict[str, Any]], int, int]]] = {
    "anthropic": _parse_anthropic,
    "openai_chat": _parse_openai_chat,
    "openai_responses": _parse_openai_responses,
    "gemini": _parse_gemini,
    "ollama": _parse_ollama,
}


# --- the client -------------------------------------------------------------


class G3ModelClient:
    """Live roster client: one frozen route per model, no hardcoded hosts.

    ``http_post`` must accept ``(url, headers, payload, timeout)`` and return a
    decoded JSON body or a ``(status, body)`` pair; the default is
    :func:`default_http_post`.  Tests always inject a double, so constructing a
    client never touches the network.
    """

    def __init__(
        self,
        ollama_host: str | None = None,
        http_post: Callable[..., Any] | None = None,
        pricing: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 60.0,
        max_tokens: int = 2048,
    ) -> None:
        self.ollama_host = str(ollama_host).strip() if ollama_host else None
        self.http_post = http_post if http_post is not None else default_http_post
        self.pricing = _normalize_pricing(pricing) if pricing is not None else None
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)

    # -- configuration -----------------------------------------------------

    @staticmethod
    def route_for(model_id: str) -> dict[str, Any]:
        """The frozen route for ``model_id`` (``ValueError`` when nothing matches).

        A roster id always wins.  An off-roster id whose *family prefix* names a
        roster model (``gemini-4-neon``, the off-roster drafting brain disclosed
        in PREREGISTRATION_G3 §3.5 -- "not in the roster, but its vendor is")
        inherits that family's frozen route -- endpoint, headers and sampling
        rule -- and its turns come back with ``priced=False``, because the frozen
        cost table has no row for it.  Anything else raises: no route is invented
        for a stranger vendor.
        """

        model = str(model_id)
        route = MODEL_ROUTING.get(model)
        if route is not None:
            return dict(route)
        for prefix, family_model in OFF_ROSTER_FAMILY_ROUTES:
            if model.startswith(prefix):
                inherited = dict(MODEL_ROUTING[family_model])
                inherited["off_roster_family"] = family_model
                return inherited
        raise ValueError(f"model {model!r} is not in the frozen G3 roster: {sorted(MODEL_ROUTING)}")

    def resolve_ollama_host(self) -> str:
        """The ollama base URL: explicit argument, else ``OLLAMA_HOST``, else fail."""

        host = self.ollama_host or str(os.environ.get("OLLAMA_HOST", "") or "").strip()
        if not host:
            raise ValueError("ollama_host is required for llama3.2:3b: pass ollama_host=... or set OLLAMA_HOST")
        return (host if "://" in host else f"http://{host}").rstrip("/")

    def _api_key(self, route: Mapping[str, Any], model_id: str) -> str:
        env_name = str(route.get("api_key_env") or "")
        if not env_name:
            return ""
        key = str(os.environ.get(env_name, "") or "").strip()
        if not key:
            raise ValueError(f"{model_id} needs an API key: set {env_name}")
        return key

    def _url(self, route: Mapping[str, Any], model_id: str) -> str:
        base = str(route.get("base_url") or self.resolve_ollama_host()).rstrip("/")
        endpoint = str(route.get("endpoint") or "").format(model=model_id).lstrip("/")
        return f"{base}/{endpoint}" if endpoint else base

    @staticmethod
    def _headers(route: Mapping[str, Any], api_key: str) -> dict[str, str]:
        style = str(route.get("style") or "")
        headers = {"content-type": "application/json"}
        if style == "anthropic":
            headers["anthropic-version"] = ANTHROPIC_VERSION
            headers["x-api-key"] = api_key
        elif style == "gemini":
            headers["x-goog-api-key"] = api_key
        elif style != "ollama" and api_key:
            headers["authorization"] = f"Bearer {api_key}"
        return headers

    # -- payload builders --------------------------------------------------

    def _payload(
        self,
        route: Mapping[str, Any],
        model_id: str,
        system_prompt: str,
        messages: Sequence[Any] | None,
        tools: Sequence[Any] | None,
    ) -> dict[str, Any]:
        """The frozen per-vendor request body (never a stray ``temperature``)."""

        style = str(route.get("style") or "")
        specs = _tool_specs(tools)
        temperature = route.get("temperature")
        payload: dict[str, Any]

        if style == "anthropic":
            payload = {
                "model": model_id,
                "max_tokens": self.max_tokens,
                "messages": _anthropic_messages(messages),
            }
            if system_prompt:
                payload["system"] = str(system_prompt)
            # §5.1: Anthropic never receives a temperature at all.
            if specs:
                payload["tools"] = [
                    {"name": spec["name"], "description": spec["description"], "input_schema": spec["schema"]}
                    for spec in specs
                ]
            return payload

        if style == "openai_responses":
            payload = {"model": model_id, "input": _responses_input(messages)}
            if system_prompt:
                payload["instructions"] = str(system_prompt)
            payload[str(route.get("max_tokens_field") or "max_output_tokens")] = self.max_tokens
            if isinstance(route.get("reasoning"), Mapping):
                payload["reasoning"] = dict(route["reasoning"])
            # gpt-6.2-sol: no temperature (reasoning models reject it here).
            if specs:
                payload["tools"] = [
                    {"type": "function", "name": spec["name"], "description": spec["description"],
                     "parameters": spec["schema"]}
                    for spec in specs
                ]
            return payload

        if style == "gemini":
            generation_config: dict[str, Any] = {"maxOutputTokens": self.max_tokens}
            if temperature is not None:
                generation_config["temperature"] = float(temperature)
            payload = {"contents": _gemini_contents(messages), "generationConfig": generation_config}
            if system_prompt:
                payload["systemInstruction"] = {"parts": [{"text": str(system_prompt)}]}
            if specs:
                payload["tools"] = [
                    {"functionDeclarations": [
                        {"name": spec["name"], "description": spec["description"],
                         "parameters": spec["schema"]} for spec in specs
                    ]}
                ]
            return payload

        if style == "ollama":
            options: dict[str, Any] = {"num_predict": self.max_tokens}
            if temperature is not None:
                options["temperature"] = float(temperature)
            payload = {
                "model": model_id,
                "messages": _openai_messages(system_prompt, messages),
                "stream": False,
                "options": options,
            }
            if specs:
                payload["tools"] = _openai_tools(specs)
            return payload

        # OpenAI-compatible chat/completions (OpenAI, Mistral, Nebius, judge).
        payload = {"model": model_id, "messages": _openai_messages(system_prompt, messages)}
        payload[str(route.get("max_tokens_field") or "max_tokens")] = self.max_tokens
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if route.get("reasoning_effort"):
            payload["reasoning_effort"] = str(route["reasoning_effort"])
        if specs:
            payload["tools"] = _openai_tools(specs)
        return payload

    # -- one turn ----------------------------------------------------------

    def call_turn(
        self,
        model_id: str,
        system_prompt: str = "",
        messages: Sequence[Any] | None = None,
        tools: Sequence[Any] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> ModelTurnResponse:
        """Run exactly one model turn and return it normalized and costed.

        The POST is retried at most :data:`MAX_RETRY_ATTEMPTS` attempts on the
        transient faults in :func:`_is_transient_failure` (timeout / connection /
        URL faults and the retryable HTTP statuses); HTTP 400 and every other
        client error are raised immediately, since repeating them cannot help.
        """

        route = self.route_for(model_id)
        style = str(route.get("style") or "")
        url = self._url(route, str(model_id))
        headers = self._headers(route, self._api_key(route, str(model_id)))
        prev_max = self.max_tokens
        if max_tokens is not None:
            self.max_tokens = int(max_tokens)
        try:
            payload = self._payload(route, str(model_id), system_prompt, messages, tools)
        finally:
            self.max_tokens = prev_max
        body = self._post_with_retry(url, headers, payload)
        text, tool_calls, input_tokens, output_tokens = _REPLY_PARSERS[style](body)
        cost_usd, priced = _cost_or_unpriced(str(model_id), input_tokens, output_tokens, self.pricing)
        return ModelTurnResponse(
            model_id=str(model_id),
            served_model=str(body.get("model") or model_id),
            text=text,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            priced=priced,
            vendor=str(route.get("vendor") or ""),
            endpoint=url,
            raw=body,
        )

    def _post_with_retry(
        self, url: str, headers: Mapping[str, str], payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        """POST one payload, retrying transient faults within a bounded budget."""

        for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
            try:
                return _split_post_result(self.http_post(url, headers, payload, self.timeout_s))
            except Exception as exc:  # re-raised unless it is a transient fault
                if attempt >= MAX_RETRY_ATTEMPTS or not _is_transient_failure(exc):
                    raise
                if isinstance(exc, ModelRequestError) and exc.retries_spent:
                    # The poster already spent its own bounded budget; do not
                    # restart the same retries from the outside.
                    raise
                _sleep_before_retry(attempt)
        raise ModelRequestError(f"POST {url} failed: retry budget exhausted")  # pragma: no cover

    # -- §6.3 blind WHY judge ---------------------------------------------

    @staticmethod
    def load_judge_prompt(prompt_path: Path | str | None = None) -> tuple[str, str]:
        """Load the frozen judge prompt and verify its SHA-256 first."""

        path = Path(prompt_path) if prompt_path is not None else JUDGE_PROMPT_PATH
        template = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(template.encode("utf-8")).hexdigest()
        if digest != BLIND_JUDGE_PROMPT_SHA256:
            raise ValueError(
                f"blind judge prompt SHA-256 mismatch: {path} hashes to {digest}, "
                f"frozen value is {BLIND_JUDGE_PROMPT_SHA256}"
            )
        return template, digest

    @staticmethod
    def render_judge_prompt(template: str, question: str, reference_reason: str, answer_reason: str) -> str:
        """Fill the three frozen judge placeholders (``str.format`` is unsafe)."""

        return (
            template.replace("{question}", str(question))
            .replace("{reference_reason}", str(reference_reason))
            .replace("{answer_reason}", str(answer_reason))
        )

    def call_blind_judge_why(
        self,
        question: str,
        reference_reason: str,
        answer_reason: str,
        prompt_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Ask the out-of-roster judge whether two ``WHY`` reasons match (§6.3).

        The frozen prompt hash is verified *before* the call, the payload carries
        no tools, and the reply is parsed by
        :func:`tracks.g3.grader.parse_judge_why_response`.  A reply outside that
        frozen ``{"match": ...}`` contract is still read through a strict
        ``VERDICT: MATCH`` fallback but reported with ``judge_malformed=True``,
        so a broken judge can never inflate a score silently.
        """

        template, digest = self.load_judge_prompt(prompt_path)
        prompt = self.render_judge_prompt(template, question, reference_reason, answer_reason)
        turn = self.call_turn(BLIND_JUDGE_MODEL, "", [{"role": "user", "content": prompt}])
        verdict, malformed = parse_judge_why_response(turn.text)
        source = "strict_json"
        if malformed:
            verdict, parsed = _fallback_verdict(turn.text)
            source = "verdict_line" if parsed else "unparsed"
        return {
            "model_id": BLIND_JUDGE_MODEL,
            "served_model": turn.served_model,
            "verdict": bool(verdict),
            "judge_malformed": bool(malformed),
            "verdict_source": source,
            "prompt_sha256": digest,
            "raw_text": turn.text,
            "input_tokens": turn.input_tokens,
            "output_tokens": turn.output_tokens,
            "cost_usd": turn.cost_usd,
        }


#: ``VERDICT: NO MATCH`` / ``VERDICT: MATCH`` -- the tolerant non-JSON fallback.
_VERDICT_LINE_RE = re.compile(r"verdict\s*[:\-]\s*([A-Za-z][A-Za-z _'-]*)", re.IGNORECASE)
_NEGATIVE_VERDICT_RE = re.compile(r"\b(not\s+a\s+match|no\s+match|mismatch|no)\b", re.IGNORECASE)


def _fallback_verdict(raw_text: str) -> tuple[bool, bool]:
    """Read a non-JSON judge reply as ``(match, parsed)``; never optimistic."""

    match = _VERDICT_LINE_RE.search(raw_text if isinstance(raw_text, str) else "")
    if match is None:
        return False, False
    value = match.group(1).strip().casefold()
    if _NEGATIVE_VERDICT_RE.search(value):
        return False, True
    if "match" in value:
        return True, True
    return False, False

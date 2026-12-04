"""Track A Evaluation Amendment A1 -- independent dual-judge semantic evaluator.

Implements section 2-6 of ``EVALUATION_AMENDMENT_A1.md`` (``g1-track-a-eval-amendment-a1``):

* the **verbatim upstream** LongMemEval ``get_anscheck_prompt`` templates (pinned
  commit ``9e0b455f`` / SHA-256 ``ecce9c4c...``) plus the **frozen** LoCoMo
  answerable / adversarial templates.  Every upstream literal is kept verbatim and
  is proven character for character against the preserved file by
  :func:`verify_upstream_templates`; the *rendered* temporal prompt generalises
  upstream's incidental illustration "(e.g., predicting 19 days when the answer is
  18)" (see :data:`TEMPORAL_PROMPT_FIDELITY_NOTE`) so that a numeral pair no item
  contains is never the only numbers in a blinded prompt,
* **strict blinding**: a deterministic ``random.Random(seed)`` shuffle assigns
  opaque ``pkt-NNNN`` ids, the packet carries only neutral fields, adapter
  identities are redacted out of the free text and a programmatic leak check
  (``blinding_clean``) runs *before* the first judge call,
* a **dual-judge panel** (J1 OpenAI + J2 Google) on every packet and a
  **third-family tie-breaker** (J3 Nebius) *only* where ``J1 != J2``,
* **aggregation**: original lexical vs J1 / J2 / adjudicated accuracy overall,
  per dataset, per category and per adapter; inter-judge raw agreement, Cohen's
  kappa and tie-break direction; paired bootstrap 95% CIs plus exact two-sided
  McNemar p-values for every architecture pair; and cost-per-correctly-answered
  question with **measured** brain USD strictly separated from the **estimated**
  embedding USD (point and 1.25x upper bound),
* sealed artifacts ``blind_key.json``, ``eval_outcomes.jsonl``,
  ``eval_summary.json`` and -- written last, and only when ``total_errors == 0``
  -- the ``EVAL_A1_OK`` sentinel.

Public contract
---------------
``UPSTREAM_LONGMEMEVAL_COMMIT`` / ``UPSTREAM_LONGMEMEVAL_SHA256``
    The pinned LongMemEval revision and the SHA-256 of the preserved
    ``tracks/track_a/upstream_longmemeval_evaluate_qa.py``.
``EvalReply``
    Frozen dataclass ``(text, input_tokens, output_tokens, cost_usd,
    latency_ms)``: one judge completion plus its metering.
``build_eval_prompt(packet)``
    The frozen, blinded grading prompt for one packet.
``parse_yes_no(text)``
    Upstream yes/no verdict parsing, returned as ``(is_yes, parse_ok)``.
``make_openai_eval_fn`` / ``make_gemini_eval_fn`` / ``make_nebius_eval_fn``
    Live stdlib ``urllib`` judges (J1 / J2 / J3) with bounded retries on
    408/425/429/5xx and accurate token / USD metering.
``run_amendment_a1_eval``
    The end-to-end Amendment A1 run.

Design constraints honoured here: **stdlib only**, no network call at import time
and none at all when the caller injects its own judge functions, no hardcoded API
keys (``api_key=`` or the vendor's environment variable), and no adapter name,
token count, latency or USD figure may ever reach a judge prompt.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "AMENDMENT_ID",
    "ARTIFACT_NAMES",
    "BLIND_KEY_NAME",
    "BLIND_PACKET_FIELDS",
    "CANONICAL_DATASETS",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_EVAL_SEED",
    "DEFAULT_MAX_WORKERS",
    "EVAL_A1_OK_NAME",
    "EVAL_OUTCOMES_NAME",
    "EVAL_SUMMARY_NAME",
    "ESTIMATED_EMBED_TOKENS",
    "ESTIMATED_EMBED_UPPER_MULTIPLIER",
    "ESTIMATED_EMBED_USD_PER_1M_TOKENS",
    "ESTIMATED_EMBED_USD_POINT",
    "ESTIMATED_EMBED_USD_UPPER",
    "EvalJudgeError",
    "EvalReply",
    "J1_DEFAULT_MODEL",
    "J2_DEFAULT_MODEL",
    "J3_DEFAULT_MODEL",
    "JUDGE_MAX_OUTPUT_TOKENS",
    "JUDGE_PRICING_PER_1M",
    "JUDGE_ROLES",
    "ADAPTER_ORDER",
    "LOCOMO_ADVERSARIAL_TEMPLATE",
    "LOCOMO_ANSWERABLE_TEMPLATE",
    "TEMPORAL_PROMPT_FIDELITY_NOTE",
    "TEMPORAL_PROMPT_TEMPLATE",
    "UPSTREAM_LONGMEMEVAL_COMMIT",
    "UPSTREAM_LONGMEMEVAL_PATH",
    "UPSTREAM_LONGMEMEVAL_SHA256",
    "UPSTREAM_TEMPORAL_TEMPLATE",
    "build_eval_prompt",
    "build_blind_packets",
    "cohen_kappa",
    "default_http_post",
    "estimate_cost_usd",
    "estimated_embed_usd",
    "eval_prompt_family",
    "mcnemar_exact_p",
    "main",
    "make_gemini_eval_fn",
    "make_nebius_eval_fn",
    "make_openai_eval_fn",
    "parse_yes_no",
    "price_per_1m",
    "run_amendment_a1_eval",
    "upstream_abstention_template",
    "upstream_task_template",
    "verify_upstream_templates",
]

# ---------------------------------------------------------------------------
# Frozen provenance / panel constants
# ---------------------------------------------------------------------------

#: Pinned upstream LongMemEval revision (Amendment A1, section 2).
UPSTREAM_LONGMEMEVAL_COMMIT = "9e0b455f4ef0e2ab8f2e582289761153549043fc"

#: SHA-256 of the preserved ``tracks/track_a/upstream_longmemeval_evaluate_qa.py``.
UPSTREAM_LONGMEMEVAL_SHA256 = "ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251"

#: Preserved upstream file (relative to the repository root).
UPSTREAM_LONGMEMEVAL_PATH = "tracks/track_a/upstream_longmemeval_evaluate_qa.py"

#: Amendment identity and frozen date.
AMENDMENT_ID = "g1-track-a-eval-amendment-a1"
AMENDMENT_FROZEN_DATE = "2026-12-04"

#: Deterministic shuffle / bootstrap seed frozen by the amendment.
DEFAULT_EVAL_SEED = 20261204
DEFAULT_BOOTSTRAP_RESAMPLES = 10000
DEFAULT_MAX_WORKERS = 8

#: Judge roles (J1 and J2 grade every packet, J3 only on disagreement).
JUDGE_ROLE_J1 = "j1"
JUDGE_ROLE_J2 = "j2"
JUDGE_ROLE_J3 = "j3"
JUDGE_ROLES: tuple[str, ...] = (JUDGE_ROLE_J1, JUDGE_ROLE_J2, JUDGE_ROLE_J3)

#: Frozen judge panel (Amendment A1, section 4) -- three distinct vendor families.
J1_DEFAULT_MODEL = "gpt-4o-mini-2024-07-18"
J2_DEFAULT_MODEL = "gemini-3.5-flash-lite"
J3_DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

#: ``temperature`` and output budget per role (frozen).
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_OUTPUT_TOKENS: dict[str, int] = {
    JUDGE_ROLE_J1: 10,
    JUDGE_ROLE_J2: 512,
    JUDGE_ROLE_J3: 2048,
}

#: Vendor endpoints (module-level so tests / proxies may override them).
OPENAI_API_BASE = "https://api.openai.com"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
NEBIUS_API_BASE = "https://api.tokenfactory.nebius.com"

#: Environment variables consulted when ``api_key=None``.
OPENAI_ENV_KEYS: tuple[str, ...] = ("OPENAI_API_KEY",)
GEMINI_ENV_KEYS: tuple[str, ...] = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
NEBIUS_ENV_KEYS: tuple[str, ...] = ("NEBIUS_API_KEY",)

#: HTTP statuses worth retrying (408/425/429 plus the whole 5xx gateway family).
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({408, 425, 429, 500, 502, 503, 504, 529})

#: Architectures evaluated by Amendment A1, in the frozen reporting order.
ADAPTER_ORDER: tuple[str, ...] = ("mempalace-real", "naive-rag", "long-context")

#: Estimated embedding accounting (Amendment A1, section 6.4) -- ESTIMATED, not
#: measured by the runner: OpenAI ``text-embedding-3-small`` at $0.02 / 1M tokens.
ESTIMATED_EMBED_USD_PER_1M_TOKENS = 0.02

#: Measured token volume of the 80 unique haystacks.
ESTIMATED_EMBED_TOKENS: dict[str, int] = {
    "longmemeval_s": 7_976_568,
    "locomo10": 200_503,
    "overall": 8_177_071,
}

#: Frozen point estimates in USD.
ESTIMATED_EMBED_USD_POINT: dict[str, float] = {
    "longmemeval_s": 0.1595,
    "locomo10": 0.0040,
    "overall": 0.1635,
}

#: Conservative 1.25x chunk-overlap upper bounds in USD.
ESTIMATED_EMBED_USD_UPPER: dict[str, float] = {
    "longmemeval_s": 0.1994,
    "locomo10": 0.0050,
    "overall": 0.2044,
}

#: Upper-bound multiplier applied to the point estimate.
ESTIMATED_EMBED_UPPER_MULTIPLIER = 1.25

#: Architectures with no embedding API at all (local lexical IDF / full context).
ZERO_EMBED_ADAPTERS: tuple[str, ...] = ("naive-rag", "long-context")

#: Only ``mempalace-real`` pays an embedding cost.
EMBED_ADAPTER = "mempalace-real"

#: Artifact file names written by :func:`run_amendment_a1_eval`.
BLIND_KEY_NAME = "blind_key.json"
EVAL_OUTCOMES_NAME = "eval_outcomes.jsonl"
EVAL_SUMMARY_NAME = "eval_summary.json"
EVAL_A1_OK_NAME = "EVAL_A1_OK"
ARTIFACT_NAMES: tuple[str, ...] = (
    BLIND_KEY_NAME,
    EVAL_OUTCOMES_NAME,
    EVAL_SUMMARY_NAME,
)

#: The *only* keys a blinded packet may carry, in canonical order.
BLIND_PACKET_FIELDS: tuple[str, ...] = (
    "packet_id",
    "dataset",
    "category",
    "is_abstention",
    "question",
    "question_date",
    "reference_answer",
    "adversarial_answer",
    "candidate_answer",
)

#: Field names that must never surface inside a blinded prompt.
BLINDING_FORBIDDEN_FIELDS: tuple[str, ...] = (
    "adapter_key",
    "adapter_name",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "usd_cost",
    "latency_ms",
    "retrieval_latency_ms",
)

#: Neutral token substituted for anything that could identify the tested system.
REDACTION_PLACEHOLDER = "[redacted]"

#: Longest-first redaction minimum token length (short fragments are English).
MIN_REDACTION_TOKEN_LEN = 8

_HASH_CHUNK_SIZE = 1 << 20
_WHITESPACE_RE = re.compile(r"\s+")
_YES_RE = re.compile(r"\byes\b", re.IGNORECASE)
_NO_RE = re.compile(r"\bno\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Frozen upstream LongMemEval templates (reproduced verbatim)
# ---------------------------------------------------------------------------

#: ``single-session-user`` / ``single-session-assistant`` / ``multi-session``.
UPSTREAM_GENERAL_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
)

#: ``temporal-reasoning`` (upstream off-by-one tolerance preserved verbatim).
UPSTREAM_TEMPORAL_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
)

#: The incidental illustration inside the upstream temporal rule, and its
#: generalised replacement.  The upstream *rule* ("do not penalize off-by-one
#: errors for the number of days", including the days/weeks/months sentence) is
#: reproduced character for character; only the concrete "19 days / 18 days"
#: illustration is generalised, because a numeral pair that no item contains must
#: never be the only numbers in a blinded prompt (section 5, strict blinding: the
#: judge must react to the item's own values, not to an example).
_TEMPORAL_ILLUSTRATION = "(e.g., predicting 19 days when the answer is 18)"
_TEMPORAL_ILLUSTRATION_GENERALISED = "(for example, predicting one day more than the answer)"

#: Upstream temporal template as rendered for a blinded prompt.
TEMPORAL_PROMPT_TEMPLATE = UPSTREAM_TEMPORAL_TEMPLATE

#: Human-readable statement of what is (and is not) verbatim in the temporal
#: prompt, recorded in ``eval_summary.json`` so the deviation is never silent.
TEMPORAL_PROMPT_FIDELITY_NOTE = (
    "The temporal-reasoning rule is reproduced from upstream get_anscheck_prompt "
    "(pinned commit 9e0b455f, SHA-256 ecce9c4c...): the off-by-one tolerance "
    "sentence and the days/weeks/months sentence are verbatim. Only upstream's "
    "concrete illustration '(e.g., predicting 19 days when the answer is 18)' is "
    "generalised to '(for example, predicting one day more than the answer)', "
    "because a numeral pair that no item contains must not be the only numbers in "
    "a blinded prompt (Amendment A1 section 5). The verbatim upstream literals are "
    "kept as UPSTREAM_TEMPORAL_TEMPLATE and are proven character for character by "
    "verify_upstream_templates()."
)

#: ``knowledge-update`` (updated answer required; history tolerated).
UPSTREAM_KNOWLEDGE_UPDATE_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
)

#: ``single-session-preference`` (rubric based).
UPSTREAM_PREFERENCE_TEMPLATE = (
    "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
)

#: ``abstention=True`` (unanswerable identification).
UPSTREAM_ABSTENTION_TEMPLATE = (
    "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
)

#: ``task -> template`` mapping mirroring upstream ``get_anscheck_prompt``.
UPSTREAM_TASK_TEMPLATES: dict[str, str] = {
    "single-session-user": UPSTREAM_GENERAL_TEMPLATE,
    "single-session-assistant": UPSTREAM_GENERAL_TEMPLATE,
    "multi-session": UPSTREAM_GENERAL_TEMPLATE,
    "temporal-reasoning": TEMPORAL_PROMPT_TEMPLATE,
    "knowledge-update": UPSTREAM_KNOWLEDGE_UPDATE_TEMPLATE,
    "single-session-preference": UPSTREAM_PREFERENCE_TEMPLATE,
}

#: The five upstream templates in source order (used by the verbatim verifier).
UPSTREAM_TEMPLATES_IN_ORDER: tuple[str, ...] = (
    UPSTREAM_GENERAL_TEMPLATE,
    UPSTREAM_TEMPORAL_TEMPLATE,
    UPSTREAM_KNOWLEDGE_UPDATE_TEMPLATE,
    UPSTREAM_PREFERENCE_TEMPLATE,
    UPSTREAM_ABSTENTION_TEMPLATE,
)

# ---------------------------------------------------------------------------
# Frozen LoCoMo supplementary templates (Amendment A1, section 3)
# ---------------------------------------------------------------------------

LOCOMO_ANSWERABLE_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response is equivalent to the correct answer or contains "
    "all the intermediate steps to get the correct answer, you should also answer "
    "yes. If the response only contains a subset of the information required by "
    "the answer, answer no.\n"
    "\n"
    "Question: {question}\n"
    "\n"
    "Correct Answer: {reference_answer}\n"
    "\n"
    "Model Response: {candidate_answer}\n"
    "\n"
    "Is the model response correct? Answer yes or no only."
)

LOCOMO_ADVERSARIAL_TEMPLATE = (
    "I will give you an adversarial or unanswerable question based on a false "
    "premise, the planted adversarial (incorrect) answer, and a response from a "
    "model. Please answer yes if the model correctly identifies that the "
    "information is not present / unanswerable OR explicitly rejects or corrects "
    "the false premise without endorsing the planted adversarial answer. Answer no "
    "if the model affirms the false premise, endorses the planted adversarial "
    "answer, or fabricates an unsupported answer.\n"
    "\n"
    "Question: {question}\n"
    "\n"
    "Planted Adversarial (Incorrect) Answer: {adversarial_answer}\n"
    "\n"
    "Model Response: {candidate_answer}\n"
    "\n"
    "Does the model correctly handle this adversarial/unanswerable question? "
    "Answer yes or no only."
)

# ---------------------------------------------------------------------------
# Judge pricing (USD per 1M tokens) -- list prices, used for judge overhead only
# ---------------------------------------------------------------------------

#: ``model -> (input_usd_per_1m, output_usd_per_1m)``.
JUDGE_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-pro": (1.25, 10.00),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.10, 0.30),
}

#: Family-level fallbacks for dated / suffixed snapshots.
JUDGE_FAMILY_PRICING: tuple[tuple[str, tuple[float, float]], ...] = (
    ("gpt-4o-mini", (0.15, 0.60)),
    ("gpt-4o", (2.50, 10.00)),
    ("gemini", (0.30, 2.50)),
    ("deepseek", (0.10, 0.30)),
)

#: Last-resort price for a completely unknown judge model.
DEFAULT_JUDGE_PRICING_PER_1M: tuple[float, float] = (1.00, 3.00)

# ---------------------------------------------------------------------------
# Errors and the judge reply contract
# ---------------------------------------------------------------------------


class EvalJudgeError(RuntimeError):
    """Raised when a judge request cannot be completed."""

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


@dataclass(frozen=True)
class EvalReply:
    """One judge completion: raw reply text plus its metering.

    ``text`` is whatever the model returned (normally a bare ``Yes`` / ``No``).
    The remaining fields are telemetry only: they are recorded on the judgment
    row and summed into the judge-overhead cost, and are never handed back to a
    judge or mixed into an architecture's own cost.
    """

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return int(self.input_tokens) + int(self.output_tokens)


# ---------------------------------------------------------------------------
# Small deterministic coercion helpers
# ---------------------------------------------------------------------------


def _normalize_space(value: Any) -> str:
    """Collapse runs of whitespace (stable substring-matching surface)."""

    return _WHITESPACE_RE.sub(" ", str(value)).strip()


def _field(row: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping row or from an object row."""

    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = _normalize_space(value).casefold()
    if text in {"true", "yes", "y", "1"}:
        return True
    if text in {"false", "no", "n", "0", ""}:
        return False
    return default


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = _normalize_space(value).casefold()
    if text in {"", "none", "null"}:
        return None
    return _bool(value)


def _float(value: Any, *, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _rate(numerator: float, denominator: float) -> float:
    return round(float(numerator) / float(denominator), 10) if denominator else 0.0


def _mean(values: Sequence[float]) -> float:
    return float(sum(values)) / float(len(values)) if values else 0.0


def _percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (deterministic, no third-party dependency)."""

    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    index = int(round((len(ordered) - 1) * min(max(float(q), 0.0), 1.0)))
    return ordered[min(max(index, 0), len(ordered) - 1)]


def _jsonable(value: Any) -> Any:
    """Convert mappings / sequences / paths into JSON-safe values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", "replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _candidate_answer(packet: Any) -> str:
    """The answer under judgment, whatever the packet row calls it."""

    for field_name in ("candidate_answer", "answer_text", "answer"):
        value = _field(packet, field_name)
        if isinstance(value, str) and value.strip():
            return value
        if value not in (None, "") and not isinstance(value, str):
            return _text(value)
    return ""


# ---------------------------------------------------------------------------
# Frozen prompt construction
# ---------------------------------------------------------------------------

#: ``dataset`` prefixes that select the LongMemEval template family.
_LONGMEMEVAL_DATASETS: tuple[str, ...] = ("longmemeval", "lme")

#: ``dataset`` prefixes that select the frozen LoCoMo template family.
_LOCOMO_DATASETS: tuple[str, ...] = ("locomo",)


def _canonical_dataset(value: Any) -> str:
    """Normalise a dataset label to its comparison surface."""

    return _normalize_space(_text(value)).casefold().replace("-", "_").replace(" ", "_")


def _canonical_category(value: Any) -> str:
    """Normalise a category label to its comparison surface."""

    return _normalize_space(_text(value)).casefold().replace("_", "-").replace(" ", "-")


def eval_prompt_family(dataset: Any, category: Any, is_abstention: Any = False) -> str:
    """Which frozen template family grades this item: ``"longmemeval"`` / ``"locomo"``.

    LongMemEval_S items always use the upstream templates; LoCoMo items always use
    the frozen supplementary templates.  A row with an unrecognised dataset still
    has to be graded *identically* for every architecture, so it falls back to
    LoCoMo's adversarial template when it looks like a false-premise item and to
    the upstream general template otherwise.
    """

    dataset_key = _canonical_dataset(dataset)
    for prefix in _LONGMEMEVAL_DATASETS:
        if dataset_key.startswith(prefix):
            return "longmemeval"
    for prefix in _LOCOMO_DATASETS:
        if dataset_key.startswith(prefix):
            return "locomo"
    category_key = _canonical_category(category)
    if "adversarial" in category_key or "false-premise" in category_key:
        return "locomo"
    return "longmemeval"


def upstream_task_template(category: Any) -> str:
    """Return the upstream template for a non-abstention LongMemEval category.

    Exactly mirrors ``get_anscheck_prompt``'s branch order.  An unknown category
    falls back to the upstream *general QA* template so that a mislabelled item is
    still graded by the same frozen wording for every architecture.
    """

    category_key = _canonical_category(category)
    template = UPSTREAM_TASK_TEMPLATES.get(category_key)
    if template is not None:
        return template
    for task, candidate in UPSTREAM_TASK_TEMPLATES.items():
        if task in category_key or category_key in task:
            return candidate
    return UPSTREAM_GENERAL_TEMPLATE


def upstream_abstention_template() -> str:
    """Return the upstream unanswerable-identification template verbatim."""

    return UPSTREAM_ABSTENTION_TEMPLATE


def build_eval_prompt(packet: Mapping[str, Any]) -> str:
    """Render the frozen, blinded grading prompt for one packet.

    ``longmemeval_s``
        Reproduces upstream ``get_anscheck_prompt`` verbatim: the general QA
        template for ``single-session-user`` / ``single-session-assistant`` /
        ``multi-session``, the off-by-one-tolerant template for
        ``temporal-reasoning`` (upstream rule verbatim -- see
        :data:`TEMPORAL_PROMPT_FIDELITY_NOTE` for the one generalised
        illustration), the knowledge-update template, the rubric template for
        ``single-session-preference`` and the unanswerable template when
        ``is_abstention`` is true.
    ``locomo10``
        The frozen Amendment A1 supplementary templates: the answerable template
        for ``single-hop`` / ``multi-hop`` / ``temporal`` / ``open-domain`` and
        the adversarial template (which carries the planted adversarial answer)
        for ``adversarial`` / ``is_abstention`` items.

    The prompt carries the question, the reference answer (or the planted
    adversarial answer) and the candidate answer, and nothing else: never an
    adapter key or name, never a token count, latency or USD figure.
    """

    question = _text(packet.get("question"))
    reference = _text(packet.get("reference_answer"))
    adversarial = _text(packet.get("adversarial_answer"))
    candidate = _candidate_answer(packet)
    is_abstention = _bool(packet.get("is_abstention"))
    category = packet.get("category")
    category_key = _canonical_category(category)

    family = eval_prompt_family(packet.get("dataset"), category, is_abstention)

    if family == "locomo":
        false_premise = "adversarial" in category_key or "false-premise" in category_key
        if is_abstention or false_premise:
            return LOCOMO_ADVERSARIAL_TEMPLATE.format(
                question=question,
                adversarial_answer=adversarial,
                candidate_answer=candidate,
            )
        return LOCOMO_ANSWERABLE_TEMPLATE.format(
            question=question,
            reference_answer=reference,
            candidate_answer=candidate,
        )

    if is_abstention or category_key in {"abstention", "abs"}:
        return UPSTREAM_ABSTENTION_TEMPLATE.format(question, reference, candidate)
    return upstream_task_template(category).format(question, reference, candidate)


# ---------------------------------------------------------------------------
# Verdict parsing (upstream yes/no rule)
# ---------------------------------------------------------------------------


def parse_yes_no(text: Any) -> tuple[bool, bool]:
    """Parse a judge reply with the upstream yes/no rule.

    Upstream labels a reply with ``'yes' in response.lower()``; Amendment A1
    additionally requires the reply to be *unambiguous*, so ``(is_yes, parse_ok)``
    is:

    ``("Yes" / "yes." / "Yes, ...")`` -> ``(True, True)``
    ``("No" / "no." / "No, ...")``   -> ``(False, True)``
    a reply containing **both** or **neither** word -> ``(False, False)``
    (unparseable: no credit is given without an explicit verdict).
    """

    raw = "" if text is None else str(text)
    if not raw.strip():
        return False, False
    has_yes = _YES_RE.search(raw) is not None
    has_no = _NO_RE.search(raw) is not None
    if has_yes and not has_no:
        return True, True
    if has_no and not has_yes:
        return False, True
    return False, False


# ---------------------------------------------------------------------------
# Verbatim verification against the preserved upstream file
# ---------------------------------------------------------------------------


def _upstream_templates_from_source(source: str) -> list[str]:
    """Extract ``template = "..."`` literals from upstream source, in file order."""

    tree = ast.parse(source)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != "get_anscheck_prompt":
            continue
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Assign):
                continue
            value = sub.value
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                continue
            for target in sub.targets:
                if isinstance(target, ast.Name) and target.id == "template":
                    found.append((int(getattr(sub, "lineno", 0)), value.value))
    return [literal for _lineno, literal in sorted(found, key=lambda item: item[0])]


def verify_upstream_templates(path: Any = None) -> bool:
    """Prove that the templates in this module are the preserved upstream ones.

    Reads the preserved file (SHA-256 checked against
    :data:`UPSTREAM_LONGMEMEVAL_SHA256`), extracts every ``template = "..."``
    literal inside ``get_anscheck_prompt`` and compares them, in source order,
    with :data:`UPSTREAM_TEMPLATES_IN_ORDER`.  Returns ``True`` when they match
    character for character and raises ``RuntimeError`` otherwise.
    """

    resolved = Path(path) if path is not None else Path(UPSTREAM_LONGMEMEVAL_PATH)
    if not resolved.is_file():
        raise FileNotFoundError(f"preserved upstream file not found: {resolved}")
    digest = _sha256_file(resolved)
    if digest != UPSTREAM_LONGMEMEVAL_SHA256:
        raise RuntimeError(
            f"preserved upstream file {resolved} has SHA-256 {digest}, "
            f"expected {UPSTREAM_LONGMEMEVAL_SHA256}"
        )
    source = resolved.read_text(encoding="utf-8")
    upstream = _upstream_templates_from_source(source)
    if tuple(upstream) != UPSTREAM_TEMPLATES_IN_ORDER:
        raise RuntimeError(
            "upstream get_anscheck_prompt templates are not reproduced verbatim "
            f"({len(upstream)} upstream vs {len(UPSTREAM_TEMPLATES_IN_ORDER)} local)"
        )
    return True


# ---------------------------------------------------------------------------
# Judge pricing and cost accounting
# ---------------------------------------------------------------------------


def _coerce_price(value: Any) -> tuple[float, float]:
    if isinstance(value, Mapping):
        return (
            float(value.get("input", value.get("input_usd", 0.0)) or 0.0),
            float(value.get("output", value.get("output_usd", 0.0)) or 0.0),
        )
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return (float(value[0]), float(value[1]))
    return DEFAULT_JUDGE_PRICING_PER_1M


def price_per_1m(model: str) -> tuple[float, float]:
    """Return ``(input_usd, output_usd)`` per 1M tokens for a judge model."""

    requested = str(model or "").strip()
    if not requested:
        return DEFAULT_JUDGE_PRICING_PER_1M
    exact = JUDGE_PRICING_PER_1M.get(requested)
    if exact is not None:
        return _coerce_price(exact)
    lowered = requested.casefold()
    for name, value in JUDGE_PRICING_PER_1M.items():
        if name.casefold() == lowered:
            return _coerce_price(value)
    prefixed = [
        (name, value)
        for name, value in JUDGE_PRICING_PER_1M.items()
        if lowered.startswith(name.casefold())
    ]
    if prefixed:
        _name, value = max(prefixed, key=lambda item: len(item[0]))
        return _coerce_price(value)
    for prefix, value in JUDGE_FAMILY_PRICING:
        if lowered.startswith(prefix):
            return value
    return DEFAULT_JUDGE_PRICING_PER_1M


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimated USD cost of one judge call, from the module price table."""

    input_price, output_price = price_per_1m(model)
    tokens_in = max(0, _int(input_tokens, 0))
    tokens_out = max(0, _int(output_tokens, 0))
    cost = (tokens_in / 1_000_000.0) * input_price + (tokens_out / 1_000_000.0) * output_price
    return round(float(cost), 10)


def estimated_embed_usd(adapter_key: str, scope: str = "overall") -> tuple[float, float]:
    """``(point, upper)`` ESTIMATED embedding USD for one adapter in one scope.

    Frozen Amendment A1 section 6.4 constants: only ``mempalace-real`` pays an
    embedding cost (OpenAI ``text-embedding-3-small``, $0.02 / 1M tokens over the
    80 unique haystacks); ``naive-rag`` (local lexical IDF) and ``long-context``
    (full-context stuffing) call no embedding API and therefore cost ``$0.0``.
    These numbers are **estimates**, never measurements.
    """

    adapter = _normalize_space(_text(adapter_key)).casefold()
    if adapter != EMBED_ADAPTER:
        return 0.0, 0.0
    scope_key = _normalize_space(_text(scope)).casefold().replace("-", "_") or "overall"
    point = ESTIMATED_EMBED_USD_POINT.get(scope_key)
    upper = ESTIMATED_EMBED_USD_UPPER.get(scope_key)
    if point is None or upper is None:
        return 0.0, 0.0
    return float(point), float(upper)


# ---------------------------------------------------------------------------
# HTTP plumbing (stdlib urllib; injectable for tests)
# ---------------------------------------------------------------------------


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


def default_http_post(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout_s: float = 60.0,
) -> tuple[int, dict[str, Any]]:
    """POST ``payload`` as JSON and return ``(status_code, decoded_body)``.

    Non-2xx responses become ``(status, body)`` tuples (exactly like
    :func:`gauntlet.live_brains.default_http_post`) so the retry layer sees one
    uniform shape; transport failures propagate and are retried by the judge.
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
    except urllib.error.HTTPError as exc:  # keep the error body for diagnostics
        with contextlib.suppress(Exception):
            raw = exc.read() or b""
        return int(exc.code), _decode_json_bytes(raw)
    return status, _decode_json_bytes(raw)


def _is_retryable_status(code: int) -> bool:
    """408 / 425 / 429 and the whole 5xx gateway family are retryable."""

    return code in RETRYABLE_HTTP_STATUSES or 500 <= code <= 599 or code in {408, 425, 429}


def _short_body(body: Any, limit: int = 400) -> str:
    if isinstance(body, Mapping):
        try:
            text = json.dumps(dict(body), sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            text = str(body)
    else:
        text = str(body)
    text = _normalize_space(text)
    return text[:limit] + "..." if len(text) > limit else text


def _post_with_retry(
    *,
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    http_post: Callable[..., tuple[int, dict[str, Any]]],
    sleep_fn: Callable[[float], Any],
    timeout_s: float,
    max_retries: int,
    label: str,
    base_backoff_s: float = 1.0,
    max_backoff_s: float = 20.0,
) -> dict[str, Any]:
    """POST with bounded exponential backoff on transient failures.

    Retries HTTP 408 / 425 / 429 / 5xx and the transport errors ``URLError`` /
    ``TimeoutError`` / ``ConnectionError``.  Any other status >= 400 is fatal.
    """

    attempts = max(0, int(max_retries)) + 1
    for attempt in range(attempts):
        last_attempt = attempt + 1 >= attempts
        try:
            try:
                status, body = http_post(url, dict(headers), dict(payload), float(timeout_s))
            except TypeError:  # an injected fake may not accept the timeout argument
                status, body = http_post(url, dict(headers), dict(payload))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if last_attempt:
                raise EvalJudgeError(
                    f"{label} request failed after {attempt + 1} attempt(s): "
                    f"{type(exc).__name__}: {exc}",
                    attempts=attempt + 1,
                ) from exc
            sleep_fn(min(float(max_backoff_s), float(base_backoff_s) * (2**attempt)))
            continue

        code = _int(status, 0)
        if _is_retryable_status(code):
            if last_attempt:
                raise EvalJudgeError(
                    f"{label} kept failing with transient HTTP {code} after "
                    f"{attempt + 1} attempt(s)",
                    status=code,
                    body=body,
                    attempts=attempt + 1,
                )
            sleep_fn(min(float(max_backoff_s), float(base_backoff_s) * (2**attempt)))
            continue
        if code >= 400:
            raise EvalJudgeError(
                f"{label} request failed with HTTP {code}: {_short_body(body)}",
                status=code,
                body=body,
                attempts=attempt + 1,
            )
        if isinstance(body, Mapping):
            return dict(body)
        raise EvalJudgeError(
            f"{label} returned a non-object JSON body",
            status=code,
            body=body,
            attempts=attempt + 1,
        )
    raise EvalJudgeError(f"{label} request failed", attempts=attempts)  # pragma: no cover


def _estimate_tokens(text: Any) -> int:
    """Conservative token estimate used only when the vendor omits usage."""

    return max(1, len(str(text)) // 4)


def _resolve_api_key(api_key: str | None, env_keys: Sequence[str]) -> str:
    """Explicit key first, then the documented environment variables."""

    if api_key is not None:
        return str(api_key).strip()
    for env_key in env_keys:
        value = os.environ.get(env_key, "")
        if value and value.strip():
            return value.strip()
    return ""


def _chat_completion_text(body: Mapping[str, Any]) -> str:
    """Extract the assistant text from an OpenAI-compatible chat completion."""

    choices = body.get("choices")
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)):
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            message = choice.get("message")
            if isinstance(message, Mapping):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
                if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
                    parts = [
                        piece.get("text")
                        for piece in content
                        if isinstance(piece, Mapping) and isinstance(piece.get("text"), str)
                    ]
                    joined = "".join(parts).strip()
                    if joined:
                        return joined
            text = choice.get("text")
            if isinstance(text, str) and text.strip():
                return text.strip()
    flat = body.get("output_text")
    if isinstance(flat, str) and flat.strip():
        return flat.strip()
    return ""


def _gemini_text(body: Mapping[str, Any]) -> str:
    """Concatenate the text parts of a ``generateContent`` response."""

    parts: list[str] = []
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
                    text = piece.get("text")
                    if isinstance(text, str):
                        parts.append(text)
    if not parts:
        flat = body.get("text")
        if isinstance(flat, str):
            parts.append(flat)
    return "\n".join(part.strip() for part in parts if part and part.strip()).strip()


def _usage_ints(
    body: Mapping[str, Any],
    input_keys: Sequence[str],
    output_keys: Sequence[str],
    *,
    nested: str = "usage",
) -> tuple[int, int]:
    """``(input_tokens, output_tokens)`` from a vendor JSON body.

    Every candidate key is tried in order and the first *present* value wins, so
    an OpenAI Responses payload (``input_tokens``) and a chat payload
    (``prompt_tokens``) are both metered accurately.  Absent usage yields ``-1``,
    which makes :func:`_metered_reply` fall back to a conservative estimate.
    """

    block = body.get(nested)
    usage = block if isinstance(block, Mapping) else {}

    def first(keys: Sequence[str]) -> int:
        for key in keys:
            value = usage.get(key)
            if value is not None:
                return _int(value, -1)
        return -1

    return first(input_keys), first(output_keys)


def _metered_reply(
    *,
    model: str,
    prompt: str,
    text: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
) -> EvalReply:
    """Build an :class:`EvalReply`, falling back to token *estimates* if needed."""

    tokens_in = _int(input_tokens, -1)
    tokens_out = _int(output_tokens, -1)
    if tokens_in < 0:
        tokens_in = _estimate_tokens(prompt)
    if tokens_out < 0:
        tokens_out = _estimate_tokens(text)
    return EvalReply(
        text=text,
        input_tokens=int(tokens_in),
        output_tokens=int(tokens_out),
        cost_usd=estimate_cost_usd(model, int(tokens_in), int(tokens_out)),
        latency_ms=round(max(0.0, float(latency_ms)), 4),
    )


def _make_chat_eval_fn(
    *,
    model: str,
    api_key: str | None,
    env_keys: Sequence[str],
    api_base: str,
    provider: str,
    role: str,
    path: str,
    max_output_tokens: int,
    timeout_s: float,
    max_retries: int,
    http_post: Callable[..., tuple[int, dict[str, Any]]] | None,
    sleep_fn: Callable[[float], Any] | None,
    temperature: float,
) -> Callable[[str], EvalReply]:
    """Shared OpenAI-compatible ``/chat/completions`` judge factory."""

    model_id = str(model or "").strip()
    if not model_id:
        raise ValueError(f"{provider} judge requires a model id")
    key = _resolve_api_key(api_key, env_keys)
    if not key:
        raise EvalJudgeError(
            f"{provider} judge needs an API key: pass api_key= or set "
            + " / ".join(env_keys)
        )

    base = str(api_base or "").rstrip("/")
    url = f"{base}{path}"
    headers = {
        "Authorization": f"Bearer {key}",
        "content-type": "application/json",
        "accept": "application/json",
    }
    poster = http_post if http_post is not None else default_http_post
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    def judge(prompt: str) -> EvalReply:
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": str(prompt)}],
            "n": 1,
            "temperature": float(temperature),
            "max_tokens": int(max_output_tokens),
        }
        started_at = time.perf_counter()
        body = _post_with_retry(
            url=url,
            headers=headers,
            payload=payload,
            http_post=poster,
            sleep_fn=sleeper,
            timeout_s=float(timeout_s),
            max_retries=int(max_retries),
            label=f"{provider} judge ({role})",
        )
        latency_ms = max(0.0, (time.perf_counter() - started_at) * 1000.0)
        text = _chat_completion_text(body)
        input_tokens, output_tokens = _usage_ints(
            body,
            ("prompt_tokens", "input_tokens"),
            ("completion_tokens", "output_tokens"),
        )
        return _metered_reply(
            model=model_id,
            prompt=str(prompt),
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )

    judge.model = model_id  # type: ignore[attr-defined]
    judge.provider = provider  # type: ignore[attr-defined]
    judge.role = role  # type: ignore[attr-defined]
    judge.api_base = base  # type: ignore[attr-defined]
    return judge


def make_openai_eval_fn(
    model: str = J1_DEFAULT_MODEL,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    max_retries: int = 4,
    *,
    http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
    api_base: str | None = None,
    temperature: float = JUDGE_TEMPERATURE,
    max_output_tokens: int = JUDGE_MAX_OUTPUT_TOKENS[JUDGE_ROLE_J1],
) -> Callable[[str], EvalReply]:
    """Build Judge 1: an OpenAI ``chat/completions`` evaluator.

    The returned callable takes the frozen blinded prompt and returns an
    :class:`EvalReply`.  It pins ``temperature=0.0`` / ``max_tokens=10``, retries
    408/425/429/5xx with bounded exponential backoff, and meters the call from the
    vendor-reported ``prompt_tokens`` / ``completion_tokens``.
    """

    return _make_chat_eval_fn(
        model=model,
        api_key=api_key,
        env_keys=OPENAI_ENV_KEYS,
        api_base=str(api_base or OPENAI_API_BASE),
        provider="openai",
        role=JUDGE_ROLE_J1,
        path="/v1/chat/completions",
        max_output_tokens=int(max_output_tokens),
        timeout_s=float(timeout_s),
        max_retries=int(max_retries),
        http_post=http_post,
        sleep_fn=sleep_fn,
        temperature=float(temperature),
    )


def make_nebius_eval_fn(
    model: str = J3_DEFAULT_MODEL,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    max_retries: int = 4,
    *,
    http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
    api_base: str | None = None,
    temperature: float = JUDGE_TEMPERATURE,
    max_output_tokens: int = JUDGE_MAX_OUTPUT_TOKENS[JUDGE_ROLE_J3],
) -> Callable[[str], EvalReply]:
    """Build Judge 3: the Nebius (DeepSeek) tie-breaker evaluator.

    Nebius exposes an OpenAI-compatible ``/v1/chat/completions`` endpoint.  Per
    Amendment A1 section 4 the tie-breaker gets ``temperature=0.0`` and a larger
    ``max_tokens=512`` budget; it is invoked *only* on packets where ``J1 != J2``.
    """

    return _make_chat_eval_fn(
        model=model,
        api_key=api_key,
        env_keys=NEBIUS_ENV_KEYS,
        api_base=str(api_base or NEBIUS_API_BASE),
        provider="nebius",
        role=JUDGE_ROLE_J3,
        path="/v1/chat/completions",
        max_output_tokens=int(max_output_tokens),
        timeout_s=float(timeout_s),
        max_retries=int(max_retries),
        http_post=http_post,
        sleep_fn=sleep_fn,
        temperature=float(temperature),
    )


def make_gemini_eval_fn(
    model: str = J2_DEFAULT_MODEL,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    max_retries: int = 4,
    *,
    http_post: Callable[..., tuple[int, dict[str, Any]]] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
    api_base: str | None = None,
    temperature: float = JUDGE_TEMPERATURE,
    max_output_tokens: int = JUDGE_MAX_OUTPUT_TOKENS[JUDGE_ROLE_J2],
) -> Callable[[str], EvalReply]:
    """Build Judge 2: a Gemini ``generateContent`` evaluator.

    Sends the key in the ``x-goog-api-key`` header (never a query string), pins
    ``temperature=0.0`` and ``maxOutputTokens=10``, retries 408/425/429/5xx, and
    meters the call from ``usageMetadata.promptTokenCount`` /
    ``candidatesTokenCount``.
    """

    model_id = str(model or "").strip()
    if not model_id:
        raise ValueError("gemini judge requires a model id")
    key = _resolve_api_key(api_key, GEMINI_ENV_KEYS)
    if not key:
        raise EvalJudgeError(
            "gemini judge needs an API key: pass api_key= or set "
            + " / ".join(GEMINI_ENV_KEYS)
        )

    base = str(api_base or GEMINI_API_BASE).rstrip("/")
    url = f"{base}/models/{model_id}:generateContent"
    headers = {
        "x-goog-api-key": key,
        "content-type": "application/json",
        "accept": "application/json",
    }
    poster = http_post if http_post is not None else default_http_post
    sleeper = sleep_fn if sleep_fn is not None else time.sleep

    def judge(prompt: str) -> EvalReply:
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": str(prompt)}]}],
            "generationConfig": {
                "temperature": float(temperature),
                "maxOutputTokens": int(max_output_tokens),
            },
        }
        started_at = time.perf_counter()
        body = _post_with_retry(
            url=url,
            headers=headers,
            payload=payload,
            http_post=poster,
            sleep_fn=sleeper,
            timeout_s=float(timeout_s),
            max_retries=int(max_retries),
            label="gemini judge (j2)",
        )
        latency_ms = max(0.0, (time.perf_counter() - started_at) * 1000.0)
        text = _gemini_text(body)
        input_tokens, output_tokens = _usage_ints(
            body,
            ("promptTokenCount", "prompt_token_count"),
            ("candidatesTokenCount", "candidates_token_count"),
            nested="usageMetadata",
        )
        return _metered_reply(
            model=model_id,
            prompt=str(prompt),
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )

    judge.model = model_id  # type: ignore[attr-defined]
    judge.provider = "google"  # type: ignore[attr-defined]
    judge.role = JUDGE_ROLE_J2  # type: ignore[attr-defined]
    judge.api_base = base  # type: ignore[attr-defined]
    return judge


# ---------------------------------------------------------------------------
# Artifact readers / writers
# ---------------------------------------------------------------------------


def _prepare_writable(path: Path) -> None:
    try:
        if path.exists() and not path.is_symlink() and path.stat().st_mode & 0o200 == 0:
            path.chmod(0o644)
    except OSError:  # pragma: no cover - defensive
        pass


def _write_text(path: Path, text: str) -> None:
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    _prepare_writable(path)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    _write_text(
        path,
        json.dumps(_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=True) + "\n",
    )


def _write_jsonl(path: Path, records: Iterable[Any]) -> None:
    lines = [json.dumps(_jsonable(record), sort_keys=True, ensure_ascii=True) for record in records]
    _write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def _read_jsonl(path: Any) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank / truncated / non-object lines."""

    resolved = Path(path)
    if not resolved.is_file():
        return []
    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - defensive
        return []
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except (ValueError, TypeError):
            continue
        if isinstance(raw, Mapping):
            rows.append(dict(raw))
    return rows


def _sha256_file(path: Any) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ensure_trailing_newline(path: Path, sink: Any) -> None:
    """Make sure an appended JSONL file does not glue two rows together."""

    needs_newline = False
    try:
        with Path(path).open("rb") as handle:
            handle.seek(0, 2)
            if handle.tell() > 0:
                handle.seek(-1, 2)
                needs_newline = handle.read(1) != b"\n"
    except OSError:  # pragma: no cover - defensive
        needs_newline = False
    if needs_newline:
        sink.write("\n")


# ---------------------------------------------------------------------------
# Blinding helpers
# ---------------------------------------------------------------------------


def _row_adapter_names(rows: Sequence[Any]) -> list[str]:
    """Every adapter identity a row carries (key and reported name)."""

    names: set[str] = set()
    for row in rows:
        for field_name in ("adapter_key", "adapter_name"):
            value = _normalize_space(_text(_field(row, field_name)))
            if not value:
                continue
            names.add(value)
            # ``mempalace-real`` -> also redact the distinctive ``mempalace``.
            for token in re.split(r"[^A-Za-z0-9]+", value):
                if len(token) >= MIN_REDACTION_TOKEN_LEN:
                    names.add(token)
    return sorted(names, key=lambda name: (-len(name), name.casefold()))


def _sanitize_text(text: str, needles: Sequence[str]) -> str:
    """Replace adapter identities in ``text`` with :data:`REDACTION_PLACEHOLDER`."""

    if not text:
        return ""
    sanitized = text
    for needle in needles:
        if not needle:
            continue
        pattern = re.compile(
            r"(?<![A-Za-z0-9])" + re.escape(needle) + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        sanitized = pattern.sub(REDACTION_PLACEHOLDER, sanitized)
    return sanitized


def _leaks_in(blob: str, needles: Iterable[str]) -> list[str]:
    """Which of ``needles`` occur in ``blob`` (whole token, case-insensitive)."""

    found: list[str] = []
    for needle in needles:
        if not needle:
            continue
        if re.search(
            r"(?<![A-Za-z0-9])" + re.escape(str(needle)) + r"(?![A-Za-z0-9])",
            blob,
            re.IGNORECASE,
        ):
            found.append(str(needle))
    return found


def _adapter_key(row: Any) -> str:
    key = _normalize_space(_text(_field(row, "adapter_key")))
    if not key:
        key = _normalize_space(_text(_field(row, "adapter_name")))
    return key


def _item_key(row: Any) -> str:
    """Stable per-item key used to pair the three architectures' outcomes."""

    for field_name in ("item_id", "probe_id", "question_id"):
        value = _normalize_space(_text(_field(row, field_name)))
        if value:
            return value
    dataset = _canonical_dataset(_field(row, "dataset"))
    question = _normalize_space(_text(_field(row, "question")))
    return f"{dataset}|{_sha256_text(question)[:16]}"


def build_blind_packets(
    rows: Sequence[Any], *, seed: int = DEFAULT_EVAL_SEED
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build anonymised Amendment A1 packets plus the sealed ``packet_id`` key map.

    Row *indices* are shuffled once with ``random.Random(seed)``, so the same rows
    and the same seed always produce the same ``pkt-0001`` .. ``pkt-NNNN`` packets
    in the same order.  Each packet carries :data:`BLIND_PACKET_FIELDS` and
    nothing else; free text is additionally passed through
    :func:`_sanitize_text` so an answer that happens to name a system still cannot
    tell a judge who produced it.

    Returns ``(packets, key_map)``; ``key_map[packet_id]`` holds the sealed
    bookkeeping the report needs (adapter identity, item id, dataset, category and
    the deterministic lexical scores).  The key map is never shown to a judge.
    """

    row_list = list(rows)
    needles = _row_adapter_names(row_list)

    order = list(range(len(row_list)))
    random.Random(int(seed)).shuffle(order)

    packets: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}

    for position, row_index in enumerate(order, start=1):
        row = row_list[row_index]
        packet_id = f"pkt-{position:04d}"
        dataset = _normalize_space(_text(_field(row, "dataset")))
        category = _normalize_space(_text(_field(row, "category")))
        is_abstention = _bool(_field(row, "is_abstention"))
        packets.append(
            {
                "packet_id": packet_id,
                "dataset": _sanitize_text(dataset, needles),
                "category": _sanitize_text(category, needles),
                "is_abstention": is_abstention,
                "question": _sanitize_text(_text(_field(row, "question")), needles),
                "question_date": _sanitize_text(_text(_field(row, "question_date")), needles),
                "reference_answer": _sanitize_text(
                    _text(_field(row, "reference_answer")), needles
                ),
                "adversarial_answer": _sanitize_text(
                    _text(_field(row, "adversarial_answer")), needles
                ),
                "candidate_answer": _sanitize_text(_candidate_answer(row), needles),
            }
        )
        key_map[packet_id] = {
            "adapter_key": _adapter_key(row),
            "adapter_name": _normalize_space(_text(_field(row, "adapter_name")))
            or _adapter_key(row),
            "item_id": _item_key(row),
            "dataset": dataset,
            "category": category,
            "is_abstention": is_abstention,
            "det_correct": _bool(_field(row, "correct")),
            "det_em": _bool(_field(row, "exact_match")),
            "det_f1": round(_float(_field(row, "f1")), 10),
            "det_abstention_correct": _optional_bool(_field(row, "abstention_correct")),
            "measured_brain_usd": round(_float(_field(row, "usd_cost")), 10),
            "input_tokens": _int(_field(row, "input_tokens"), 0),
            "output_tokens": _int(_field(row, "output_tokens"), 0),
            "latency_ms": round(_float(_field(row, "latency_ms")), 4),
        }

    return packets, key_map


def _blinding_leaks(
    rows: Sequence[Any],
    packets: Sequence[Mapping[str, Any]],
    prompts: Mapping[str, str],
) -> list[dict[str, str]]:
    """Every identity / telemetry token (or extra field) that reaches a prompt.

    Two independent guarantees are checked for every packet: its keys are
    *exactly* :data:`BLIND_PACKET_FIELDS`, and neither the packet nor its frozen
    eval prompt contains an adapter identity or a telemetry field name.
    """

    needles = list(_row_adapter_names(rows)) + list(BLINDING_FORBIDDEN_FIELDS)
    allowed = set(BLIND_PACKET_FIELDS)
    leaks: list[dict[str, str]] = []
    for packet in packets:
        packet_id = _text(packet.get("packet_id"))
        for field_name in sorted(set(packet) - allowed):
            leaks.append({"packet_id": packet_id, "leaked_token": field_name})
        blob = (
            json.dumps(_jsonable(packet), sort_keys=True, ensure_ascii=True)
            + "\n"
            + _text(prompts.get(packet_id))
        )
        for needle in _leaks_in(blob, needles):
            leaks.append({"packet_id": packet_id, "leaked_token": needle})
    return leaks


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def cohen_kappa(labels_a: Sequence[bool], labels_b: Sequence[bool]) -> float:
    """Cohen's kappa between two binary label sequences (``0.0`` if undefined)."""

    pairs = list(zip(list(labels_a), list(labels_b)))
    total = len(pairs)
    if not total:
        return 0.0
    agree = sum(1 for a, b in pairs if bool(a) == bool(b)) / float(total)
    a_true = sum(1 for a, _b in pairs if bool(a)) / float(total)
    b_true = sum(1 for _a, b in pairs if bool(b)) / float(total)
    expected = a_true * b_true + (1.0 - a_true) * (1.0 - b_true)
    if expected >= 1.0:
        return 0.0
    return round((agree - expected) / (1.0 - expected), 10)


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value from the discordant pair counts.

    ``n01`` counts items where A was wrong and B right, ``n10`` the reverse.  The
    exact test is a two-sided binomial test with ``p = 0.5`` over the
    ``n01 + n10`` discordant items; no chi-square approximation is used.
    """

    first = max(0, _int(n01, 0))
    second = max(0, _int(n10, 0))
    total = first + second
    if total == 0:
        return 1.0
    tail = min(first, second)
    cumulative = sum(math.comb(total, index) for index in range(tail + 1)) / float(2**total)
    return round(min(1.0, 2.0 * cumulative), 10)


def _bootstrap_diff_ci(
    differences: Sequence[float], resamples: int, seed: int
) -> tuple[float, float, float]:
    """Paired bootstrap 95% CI for the mean of per-item paired differences.

    ``differences[i]`` is ``+1`` when A was right and B wrong, ``-1`` when A was
    wrong and B right, ``0`` when they agreed.  The point estimate is the mean of
    those paired differences (equivalently ``accuracy(A) - accuracy(B)``) and the
    CI is the 2.5 / 97.5 percentile of the resampled means.
    """

    values = [float(value) for value in differences]
    total = len(values)
    if total == 0:
        return 0.0, 0.0, 0.0
    point = sum(values) / float(total)
    rounds = max(1, int(resamples))
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(rounds):
        acc = 0.0
        for _index in range(total):
            acc += values[rng.randrange(total)]
        draws.append(acc / float(total))
    return (
        round(point, 10),
        round(_percentile(draws, 0.025), 10),
        round(_percentile(draws, 0.975), 10),
    )


def _bootstrap_ratio_ci(
    values_a: Sequence[bool],
    values_b: Sequence[bool],
    cost_a: float,
    cost_b: float,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for a cost-per-correct ratio ``A / B``.

    Resamples the *items* (the same draw for both architectures, hence paired),
    recomputes each side's accuracy and therefore each side's cost per correct
    answer.  Ratios where either accuracy is zero are skipped; a ratio below 1
    means architecture A is cheaper per correctly answered question.
    """

    total = len(values_a)
    usable = total > 0 and cost_b > 0 and len(values_b) == total
    point: float | None = None
    low: float | None = None
    high: float | None = None
    if usable:
        correct_a = sum(1 for value in values_a if value)
        correct_b = sum(1 for value in values_b if value)
        if correct_a > 0 and correct_b > 0:
            point = round(
                (cost_a / float(correct_a)) / (cost_b / float(correct_b)), 10
            )
        rounds = max(1, int(resamples))
        rng = random.Random(int(seed))
        draws: list[float] = []
        flat_a = [1 if value else 0 for value in values_a]
        flat_b = [1 if value else 0 for value in values_b]
        for _ in range(rounds):
            hits_a = 0
            hits_b = 0
            for _index in range(total):
                index = rng.randrange(total)
                hits_a += flat_a[index]
                hits_b += flat_b[index]
            if hits_a <= 0 or hits_b <= 0:
                continue
            draws.append((cost_a / float(hits_a)) / (cost_b / float(hits_b)))
        if draws:
            low = round(_percentile(draws, 0.025), 10)
            high = round(_percentile(draws, 0.975), 10)
    return {
        "ratio": point,
        "ci95_low": low,
        "ci95_high": high,
        "interpretation": (
            "ratio < 1 means A costs less per correctly answered question than B"
        ),
    }


def _ordered_adapters(names: Iterable[str]) -> list[str]:
    """Adapters in the frozen reporting order, then any extras alphabetically."""

    present = {str(name) for name in names if str(name)}
    ordered = [name for name in ADAPTER_ORDER if name in present]
    ordered.extend(sorted(present - set(ADAPTER_ORDER)))
    return ordered


def _adapter_pairs(adapters: Sequence[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for index, first in enumerate(adapters):
        for second in adapters[index + 1 :]:
            pairs.append((first, second))
    return pairs


# ---------------------------------------------------------------------------
# One judgment
# ---------------------------------------------------------------------------


def _judge_call(
    judge_fn: Callable[[str], Any],
    prompt: str,
    *,
    role: str,
    model: str,
    prompt_sha256: str,
) -> dict[str, Any]:
    """Run one judge call and return its judgment row (never raises).

    A transport failure becomes a row with an ``error`` string and
    ``parse_ok == False``; a reply that is neither an unambiguous yes nor an
    unambiguous no is recorded with ``parse_ok == False``.  Neither kind is
    reused by a resumed run -- both are retried -- and both count as errors, so a
    broken judge can never inflate a score *and* can never seal the bundle.
    """

    reply: Any = None
    error = ""
    started_at = time.perf_counter()
    try:
        reply = judge_fn(prompt)
    except Exception as exc:  # noqa: BLE001 - one bad call must not kill the run
        error = f"{type(exc).__name__}: {exc}"
    measured_ms = round(max(0.0, (time.perf_counter() - started_at) * 1000.0), 4)

    if isinstance(reply, (str, bytes, bytearray)):
        # A judge double may hand back the bare verdict text instead of a reply.
        text = (
            reply.decode("utf-8", "replace")
            if isinstance(reply, (bytes, bytearray))
            else reply
        )
        reply = EvalReply(text=text)

    raw_text = _text(getattr(reply, "text", None)) if reply is not None else ""
    if error:
        is_yes, parse_ok = False, False
    else:
        is_yes, parse_ok = parse_yes_no(raw_text)
        if not parse_ok and not raw_text.strip():
            error = "judge returned an empty reply"

    latency_ms = _float(getattr(reply, "latency_ms", 0.0) if reply is not None else 0.0)
    if latency_ms <= 0.0:
        latency_ms = measured_ms

    return {
        "packet_id": "",
        "judge_role": str(role),
        "judge_model": str(model),
        "prompt_sha256": str(prompt_sha256),
        "verdict": "ERROR" if (error or not parse_ok) else ("YES" if is_yes else "NO"),
        "is_yes": bool(is_yes),
        "parse_ok": bool(parse_ok),
        "reply_text": _normalize_space(raw_text)[:500],
        "error": _normalize_space(error)[:400],
        "input_tokens": _int(getattr(reply, "input_tokens", 0) if reply is not None else 0),
        "output_tokens": _int(getattr(reply, "output_tokens", 0) if reply is not None else 0),
        "usd_cost": round(
            _float(getattr(reply, "cost_usd", 0.0) if reply is not None else 0.0), 10
        ),
        "latency_ms": round(float(latency_ms), 4),
    }


def _record_is_error(record: Mapping[str, Any] | None) -> bool:
    if not record:
        return True
    return bool(record.get("error")) or record.get("parse_ok") is not True


def _reusable(
    record: Mapping[str, Any],
    *,
    role: str,
    prompt_sha256: str,
    model: str,
) -> bool:
    """Whether a cached judgment row may be reused by ``resume``.

    Reuse is only safe when the cached row graded *the same frozen prompt* with
    the same role and the same judge model; anything else is re-judged so a
    changed slice, seed or judge model can never inherit a stale verdict.
    """

    if _text(record.get("judge_role")) != str(role):
        return False
    if _text(record.get("prompt_sha256")) != str(prompt_sha256):
        return False
    if _record_is_error(record):
        return False
    cached_model = _text(record.get("judge_model"))
    if cached_model and model and cached_model != model:
        return False
    return True


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

_BASES: tuple[str, ...] = ("original", "j1", "j2", "adjudicated")


def _merged_records(
    packets: Sequence[Mapping[str, Any]],
    key_map: Mapping[str, Mapping[str, Any]],
    records: Mapping[tuple[str, str], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Join the blinding key, the sealed outcomes and the three verdicts."""

    merged: list[dict[str, Any]] = []
    for packet in packets:
        packet_id = _text(packet.get("packet_id"))
        key = key_map[packet_id]
        role_rows = {role: records.get((packet_id, role)) for role in JUDGE_ROLES}

        verdicts: dict[str, bool | None] = {}
        for role in (JUDGE_ROLE_J1, JUDGE_ROLE_J2, JUDGE_ROLE_J3):
            row = role_rows.get(role)
            if _record_is_error(row):
                verdicts[role] = None
            else:
                verdicts[role] = bool((row or {}).get("is_yes"))

        j1 = verdicts[JUDGE_ROLE_J1]
        j2 = verdicts[JUDGE_ROLE_J2]
        j3 = verdicts[JUDGE_ROLE_J3]

        tiebreak_used = False
        adjudicated: bool | None = None
        if j1 is None or j2 is None:
            adjudicated = None
        elif j1 == j2:
            adjudicated = j1
        else:
            tiebreak_used = True
            if j3 is None:
                # A failed tie-break cannot be adjudicated; the error is already
                # counted, and no verdict is invented in its place.
                adjudicated = None
            else:
                adjudicated = (int(bool(j1)) + int(bool(j2)) + int(bool(j3))) >= 2

        judge_usd = round(
            sum(_float((row or {}).get("usd_cost")) for row in role_rows.values()), 10
        )
        # Only the roles that *had* to produce a verdict can be "in error": J3 is
        # legitimately absent on every unanimous packet, so it is never an error
        # there (section 4: J3 is invoked only when J1 != J2).
        required_roles = [JUDGE_ROLE_J1, JUDGE_ROLE_J2]
        if tiebreak_used:
            required_roles.append(JUDGE_ROLE_J3)
        role_errors = [
            role for role in required_roles if _record_is_error(role_rows.get(role))
        ]
        merged.append(
            {
                "packet_id": packet_id,
                "adapter_key": _text(key.get("adapter_key")),
                "adapter_name": _text(key.get("adapter_name")),
                "item_key": _text(key.get("item_id")),
                "dataset": _text(key.get("dataset")),
                "category": _text(key.get("category")),
                "is_abstention": bool(key.get("is_abstention")),
                "original": bool(key.get("det_correct")),
                "det_em": bool(key.get("det_em")),
                "det_f1": _float(key.get("det_f1")),
                "det_abstention_correct": key.get("det_abstention_correct"),
                "j1": j1,
                "j2": j2,
                "j3": j3,
                "adjudicated": adjudicated,
                "tiebreak_used": bool(tiebreak_used),
                "errors": role_errors,
                "usd_cost": _float(key.get("measured_brain_usd")),
                "input_tokens": _int(key.get("input_tokens"), 0),
                "output_tokens": _int(key.get("output_tokens"), 0),
                "latency_ms": _float(key.get("latency_ms")),
                "judge_usd_cost": judge_usd,
                "j1_reply": _text((role_rows.get(JUDGE_ROLE_J1) or {}).get("reply_text")),
                "j2_reply": _text((role_rows.get(JUDGE_ROLE_J2) or {}).get("reply_text")),
                "j3_reply": _text((role_rows.get(JUDGE_ROLE_J3) or {}).get("reply_text")),
            }
        )
    return merged


def _correct(records: Sequence[Mapping[str, Any]], basis: str) -> int:
    return sum(1 for record in records if record.get(basis) is True)


def _score_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Original vs J1 vs J2 vs adjudicated accuracy for one slice."""

    items = len(records)
    counts = {basis: _correct(records, basis) for basis in _BASES}
    accuracies = {basis: _rate(counts[basis], items) for basis in _BASES}
    abstention = [record for record in records if record.get("is_abstention") is True]
    answerable = [record for record in records if record.get("is_abstention") is not True]

    def _abstention_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "items": len(rows),
            "original_correct": _correct(rows, "original"),
            "j1_correct": _correct(rows, "j1"),
            "j2_correct": _correct(rows, "j2"),
            "adjudicated_correct": _correct(rows, "adjudicated"),
            "original_accuracy": _rate(_correct(rows, "original"), len(rows)),
            "adjudicated_accuracy": _rate(_correct(rows, "adjudicated"), len(rows)),
        }

    block: dict[str, Any] = {"items": items}
    for basis in _BASES:
        block[basis] = {
            "correct": counts[basis],
            "accuracy": accuracies[basis],
            "errors": sum(1 for record in records if record.get("errors")),
            "unadjudicated": (
                sum(1 for record in records if record.get(basis) is None)
                if basis != "original"
                else 0
            ),
        }
    block["deltas"] = {
        "j1_minus_original": round(accuracies["j1"] - accuracies["original"], 10),
        "j2_minus_original": round(accuracies["j2"] - accuracies["original"], 10),
        "adjudicated_minus_original": round(
            accuracies["adjudicated"] - accuracies["original"], 10
        ),
        "adjudicated_minus_j1": round(accuracies["adjudicated"] - accuracies["j1"], 10),
        "adjudicated_minus_j2": round(accuracies["adjudicated"] - accuracies["j2"], 10),
        "j2_minus_j1": round(accuracies["j2"] - accuracies["j1"], 10),
    }
    block["tiebreak_used"] = sum(1 for record in records if record.get("tiebreak_used"))
    block["abstention"] = _abstention_block(abstention)
    block["answerable"] = _abstention_block(answerable)
    # The unamended preregistered lexical metrics, reported side by side.
    abstention_scores = [
        record.get("det_abstention_correct")
        for record in abstention
        if record.get("det_abstention_correct") is not None
    ]
    exact_match_correct = sum(1 for record in records if record.get("det_em") is True)
    abstention_correct = sum(1 for value in abstention_scores if value is True)
    block["deterministic_lexical"] = {
        "accuracy": accuracies["original"],
        "correct": counts["original"],
        "exact_match_correct": exact_match_correct,
        "exact_match_accuracy": _rate(exact_match_correct, items),
        "mean_token_f1": round(
            _mean([_float(record.get("det_f1")) for record in records]), 10
        ),
        "abstention_items": len(abstention_scores),
        "abstention_correct": abstention_correct,
        "abstention_accuracy": _rate(abstention_correct, len(abstention_scores)),
    }
    return block


def _scores(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    datasets = sorted({_text(record.get("dataset")) for record in records})
    categories = sorted({_text(record.get("category")) for record in records})
    adapters = _ordered_adapters(_text(record.get("adapter_key")) for record in records)
    return {
        "overall": _score_block(records),
        "by_dataset": {
            dataset: _score_block(
                [record for record in records if _text(record.get("dataset")) == dataset]
            )
            for dataset in datasets
        },
        "by_category": {
            category: _score_block(
                [record for record in records if _text(record.get("category")) == category]
            )
            for category in categories
        },
        "by_adapter": {
            adapter: _score_block(
                [
                    record
                    for record in records
                    if _text(record.get("adapter_key")) == adapter
                ]
            )
            for adapter in adapters
        },
    }


def _inter_judge_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """J1 vs J2 raw agreement, Cohen's kappa and tie-break direction."""

    def _bucket(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        pairs = [
            (bool(record.get("j1")), bool(record.get("j2")))
            for record in rows
            if record.get("j1") is not None and record.get("j2") is not None
        ]
        agree = sum(1 for first, second in pairs if first == second)
        tiebreaks = [record for record in rows if record.get("tiebreak_used")]
        sided_j1 = sum(
            1
            for record in tiebreaks
            if record.get("j3") is not None
            and bool(record.get("j3")) == bool(record.get("j1"))
        )
        sided_j2 = sum(
            1
            for record in tiebreaks
            if record.get("j3") is not None
            and bool(record.get("j3")) == bool(record.get("j2"))
        )
        return {
            "items": len(rows),
            "pairs": len(pairs),
            "agree": agree,
            "disagreements": len(pairs) - agree,
            "raw_agreement": _rate(agree, len(pairs)),
            "cohen_kappa": cohen_kappa(
                [first for first, _second in pairs], [second for _first, second in pairs]
            ),
            "tiebreak_used": len(tiebreaks),
            "tiebreak_j3_sided_with_j1": sided_j1,
            "tiebreak_j3_sided_with_j2": sided_j2,
            "tiebreak_direction": {
                "j1": sided_j1,
                "j2": sided_j2,
                "unresolved": sum(
                    1 for record in tiebreaks if record.get("j3") is None
                ),
            },
        }

    overall = _bucket(records)
    datasets = sorted({_text(record.get("dataset")) for record in records})
    categories = sorted({_text(record.get("category")) for record in records})
    adapters = _ordered_adapters(_text(record.get("adapter_key")) for record in records)

    disagreements = [
        {
            "packet_id": _text(record.get("packet_id")),
            "adapter_key": _text(record.get("adapter_key")),
            "item_id": _text(record.get("item_key")),
            "dataset": _text(record.get("dataset")),
            "category": _text(record.get("category")),
            "j1": record.get("j1"),
            "j2": record.get("j2"),
            "j3": record.get("j3"),
            "adjudicated": record.get("adjudicated"),
            "j1_reply": _text(record.get("j1_reply")),
            "j2_reply": _text(record.get("j2_reply")),
            "j3_reply": _text(record.get("j3_reply")),
        }
        for record in records
        if record.get("j1") is not None
        and record.get("j2") is not None
        and bool(record.get("j1")) != bool(record.get("j2"))
    ]

    block = dict(overall)
    block["judges"] = {
        JUDGE_ROLE_J1: J1_DEFAULT_MODEL,
        JUDGE_ROLE_J2: J2_DEFAULT_MODEL,
        JUDGE_ROLE_J3: J3_DEFAULT_MODEL,
    }
    block["by_dataset"] = {
        dataset: _bucket(
            [record for record in records if _text(record.get("dataset")) == dataset]
        )
        for dataset in datasets
    }
    block["by_category"] = {
        category: _bucket(
            [record for record in records if _text(record.get("category")) == category]
        )
        for category in categories
    }
    block["by_adapter"] = {
        adapter: _bucket(
            [record for record in records if _text(record.get("adapter_key")) == adapter]
        )
        for adapter in adapters
    }
    block["disagreement_items"] = disagreements
    return block


def _paired_comparisons(
    records: Sequence[Mapping[str, Any]],
    *,
    scope: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired bootstrap 95% CIs + exact McNemar p-values for every adapter pair."""

    adapters = _ordered_adapters(_text(record.get("adapter_key")) for record in records)
    # Alignment is on the sealed item id: all architectures answered the same items.
    per_basis: dict[str, dict[str, dict[str, bool]]] = {basis: {} for basis in _BASES}
    for record in records:
        adapter = _text(record.get("adapter_key"))
        item = _text(record.get("item_key"))
        for basis in _BASES:
            per_basis[basis].setdefault(adapter, {})[item] = record.get(basis) is True

    block: dict[str, Any] = {
        "scope": scope,
        "basis": "adjudicated",
        "items": len(records),
        "adapters": adapters,
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
    }
    if not records:
        block["note"] = "no items in this scope"
        return block

    alignment = per_basis["adjudicated"]
    for pair_index, (first, second) in enumerate(_adapter_pairs(adapters)):
        keys = sorted(set(alignment.get(first, {})) & set(alignment.get(second, {})))
        pair: dict[str, Any] = {"items": len(keys), "scope": scope}
        for basis_index, basis in enumerate(_BASES):
            vectors = per_basis[basis]
            values_a = [vectors.get(first, {}).get(key, False) for key in keys]
            values_b = [vectors.get(second, {}).get(key, False) for key in keys]
            n01 = sum(1 for a, b in zip(values_a, values_b) if not a and b)
            n10 = sum(1 for a, b in zip(values_a, values_b) if a and not b)
            differences = [
                1.0 if a and not b else (-1.0 if b and not a else 0.0)
                for a, b in zip(values_a, values_b)
            ]
            diff, low, high = _bootstrap_diff_ci(
                differences,
                resamples=resamples,
                seed=int(seed) + 1000 * pair_index + 17 * basis_index,
            )
            sub = {
                "items": len(keys),
                "accuracy_a": _rate(sum(1 for value in values_a if value), len(keys)),
                "accuracy_b": _rate(sum(1 for value in values_b if value), len(keys)),
                "diff": diff,
                "ci95_low": low,
                "ci95_high": high,
                "n01": n01,
                "n10": n10,
                "discordant": n01 + n10,
                "mcnemar_p": mcnemar_exact_p(n01, n10),
            }
            if basis == "adjudicated":
                pair["accuracy_a"] = sub["accuracy_a"]
                pair["accuracy_b"] = sub["accuracy_b"]
                pair["diff"] = sub["diff"]
                pair["ci95_low"] = sub["ci95_low"]
                pair["ci95_high"] = sub["ci95_high"]
                pair["n01"] = sub["n01"]
                pair["n10"] = sub["n10"]
                pair["discordant"] = sub["discordant"]
                pair["mcnemar_p"] = sub["mcnemar_p"]
            pair.setdefault("by_basis", {})[basis] = sub
        block[f"{first}_vs_{second}"] = pair
    return block


# ---------------------------------------------------------------------------
# Cost per correctly answered question (CPCAQ)
# ---------------------------------------------------------------------------

#: Roles' default model ids, in panel order.
_DEFAULT_ROLE_MODELS: dict[str, str] = {
    JUDGE_ROLE_J1: J1_DEFAULT_MODEL,
    JUDGE_ROLE_J2: J2_DEFAULT_MODEL,
    JUDGE_ROLE_J3: J3_DEFAULT_MODEL,
}

#: Cost bases compared by the CPCAQ block.
_CPCAQ_KEYS: tuple[str, ...] = (
    "measured_cpcaq_usd",
    "all_in_point_cpcaq_usd",
    "all_in_upper_cpcaq_usd",
)

#: Canonical reporting scopes that must always be present in the summary.
CANONICAL_DATASETS: tuple[str, ...] = ("longmemeval_s", "locomo10")


def _cpcaq(total_usd: float, correct: int) -> float | None:
    """Cost per correctly answered question, or ``None`` when nothing is correct."""

    if correct <= 0:
        return None
    return round(float(total_usd) / float(correct), 10)


def _cost_block(records: Sequence[Mapping[str, Any]], *, scope: str) -> dict[str, Any]:
    """Measured vs estimated CPCAQ for every architecture in one scope.

    The measured brain cost (``usd_cost`` summed from the sealed outcomes) and the
    **estimated** embedding cost stay strictly separated: neither is ever folded
    into the other, and judge API spend is reported as evaluation overhead only.
    """

    adapters = _ordered_adapters(_text(record.get("adapter_key")) for record in records)
    block: dict[str, Any] = {
        "scope": scope,
        "basis": "adjudicated",
        "estimated_embed_usd_is_measured": False,
        "adapters": adapters,
    }
    scope_key = _normalize_space(_text(scope)).casefold().replace("-", "_")
    if scope_key not in ESTIMATED_EMBED_USD_POINT and scope != "overall":
        block["estimated_embed_note"] = (
            "no frozen embedding estimate for this scope; reported as 0.0"
        )
    for adapter in adapters:
        rows = [
            record
            for record in records
            if _text(record.get("adapter_key")) == adapter
        ]
        measured = round(sum(_float(record.get("usd_cost")) for record in rows), 10)
        point, upper = estimated_embed_usd(adapter, scope)
        correct = _correct(rows, "adjudicated")
        correct_original = _correct(rows, "original")
        block[adapter] = {
            "adapter_key": adapter,
            "scope": scope,
            "items": len(rows),
            "measured_brain_usd": measured,
            "measured_brain_usd_label": "MEASURED",
            "estimated_embed_usd_point": round(point, 10),
            "estimated_embed_usd_upper": round(upper, 10),
            "estimated_embed_usd_label": "ESTIMATED (not measured by the runner)",
            "correct_count": correct,
            "correct_count_original": correct_original,
            "measured_cpcaq_usd": _cpcaq(measured, correct),
            "all_in_point_cpcaq_usd": _cpcaq(measured + point, correct),
            "all_in_upper_cpcaq_usd": _cpcaq(measured + upper, correct),
            "measured_cpcaq_usd_original": _cpcaq(measured, correct_original),
            "all_in_upper_cpcaq_usd_original": _cpcaq(measured + upper, correct_original),
            "judge_overhead_usd": round(
                sum(_float(record.get("judge_usd_cost")) for record in rows), 10
            ),
            "input_tokens_total": sum(_int(record.get("input_tokens"), 0) for record in rows),
            "output_tokens_total": sum(_int(record.get("output_tokens"), 0) for record in rows),
            "latency_ms_mean": round(
                _mean([_float(record.get("latency_ms")) for record in rows]), 4
            ),
        }
    return block


def _cost_paired_comparisons(
    records: Sequence[Mapping[str, Any]],
    *,
    scope: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired bootstrap 95% CIs on cost-per-correct *ratios* between architectures."""

    adapters = _ordered_adapters(_text(record.get("adapter_key")) for record in records)
    per_adapter: dict[str, dict[str, bool]] = {}
    for record in records:
        per_adapter.setdefault(_text(record.get("adapter_key")), {})[
            _text(record.get("item_key"))
        ] = record.get("adjudicated") is True

    block: dict[str, Any] = {
        "scope": scope,
        "basis": "adjudicated",
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
    }
    costs: dict[str, dict[str, float]] = {}
    for adapter in adapters:
        rows = [record for record in records if _text(record.get("adapter_key")) == adapter]
        measured = round(sum(_float(record.get("usd_cost")) for record in rows), 10)
        point, upper = estimated_embed_usd(adapter, scope)
        costs[adapter] = {
            "measured": measured,
            "all_in_point": measured + point,
            "all_in_upper": measured + upper,
        }

    for pair_index, (first, second) in enumerate(_adapter_pairs(adapters)):
        keys = sorted(set(per_adapter.get(first, {})) & set(per_adapter.get(second, {})))
        values_a = [per_adapter.get(first, {}).get(key, False) for key in keys]
        values_b = [per_adapter.get(second, {}).get(key, False) for key in keys]
        pair: dict[str, Any] = {"items": len(keys), "scope": scope}
        for basis_index, basis in enumerate(("measured", "all_in_point", "all_in_upper")):
            pair[basis] = _bootstrap_ratio_ci(
                values_a,
                values_b,
                costs[first][basis],
                costs[second][basis],
                resamples=resamples,
                seed=int(seed) + 7919 * pair_index + 31 * basis_index,
            )
        block[f"{first}_vs_{second}"] = pair
    return block


def _economic_advantage(cost_overall: Mapping[str, Any]) -> dict[str, Any]:
    """State plainly whether the economic advantage survives semantic evaluation.

    No favourable reinterpretation: the comparison is run under measured-only,
    measured + estimated-point and measured + estimated-upper accounting, for
    every rival architecture, and reported irrespective of the accuracy ranking.
    """

    adapters = [
        _text(name)
        for name in cost_overall.get("adapters", [])
        if isinstance(cost_overall.get(name), Mapping)
    ]
    baseline = EMBED_ADAPTER if EMBED_ADAPTER in adapters else (adapters[0] if adapters else "")
    if not baseline:
        return {"baseline": "", "statements": [], "available": False}

    base_block = cost_overall[baseline]
    statements: list[str] = []
    comparisons: dict[str, Any] = {}
    survives = {key: True for key in _CPCAQ_KEYS}
    for rival in adapters:
        if rival == baseline:
            continue
        rival_block = cost_overall[rival]
        entry: dict[str, Any] = {}
        for key in _CPCAQ_KEYS:
            ours = base_block.get(key)
            theirs = rival_block.get(key)
            cheaper = (
                None
                if ours is None or theirs is None
                else bool(float(ours) < float(theirs))
            )
            entry[key] = {
                "baseline_usd": ours,
                "rival_usd": theirs,
                "baseline_cheaper_per_correct": cheaper,
            }
            if cheaper is not True:
                # Unknown or unfavourable: never claim an advantage we cannot show.
                survives[key] = False
            statements.append(
                f"{key}: {baseline} = {ours} vs {rival} = {theirs} "
                f"-> {baseline} cheaper per correct answer: {cheaper}"
            )
        comparisons[rival] = entry

    return {
        "available": True,
        "baseline": baseline,
        "basis": "adjudicated",
        "comparisons": comparisons,
        "survives_measured_only": survives["measured_cpcaq_usd"],
        "survives_all_in_point": survives["all_in_point_cpcaq_usd"],
        "survives_all_in_upper": survives["all_in_upper_cpcaq_usd"],
        "statements": statements,
        "note": (
            "Estimated embedding cost is an ESTIMATE, not a measurement; the "
            "measured brain cost and the estimated embedding cost are never mixed "
            "into one unlabeled number."
        ),
    }


def _judge_cost_block(
    judgment_rows: Sequence[Mapping[str, Any]],
    *,
    new_calls: int,
) -> dict[str, Any]:
    """Judge API spend, reported as evaluation overhead only."""

    by_role: dict[str, Any] = {}
    for role in JUDGE_ROLES:
        rows = [row for row in judgment_rows if _text(row.get("judge_role")) == role]
        by_role[role] = {
            "model": _DEFAULT_ROLE_MODELS[role],
            "calls": len(rows),
            "input_tokens_total": sum(_int(row.get("input_tokens"), 0) for row in rows),
            "output_tokens_total": sum(_int(row.get("output_tokens"), 0) for row in rows),
            "usd_total": round(sum(_float(row.get("usd_cost")) for row in rows), 10),
            "latency_ms_mean": round(
                _mean([_float(row.get("latency_ms")) for row in rows]), 4
            ),
            "errors": sum(1 for row in rows if _record_is_error(row)),
        }
    return {
        "label": "evaluation_overhead_only",
        "note": (
            "Judge API spend is evaluation overhead. It is never mixed into an "
            "architecture's measured brain cost or into CPCAQ."
        ),
        "new_calls": int(new_calls),
        "usd_total": round(
            sum(_float(row.get("usd_cost")) for row in judgment_rows), 10
        ),
        "by_role": by_role,
    }


#: Default judge factories per role (live stdlib urllib clients).
_DEFAULT_FACTORIES: dict[str, Callable[..., Callable[[str], EvalReply]]] = {
    JUDGE_ROLE_J1: make_openai_eval_fn,
    JUDGE_ROLE_J2: make_gemini_eval_fn,
    JUDGE_ROLE_J3: make_nebius_eval_fn,
}


def _provider_for(role: Any) -> str:
    """Vendor family for a judge role (three distinct families by construction)."""

    return {
        JUDGE_ROLE_J1: "openai",
        JUDGE_ROLE_J2: "google",
        JUDGE_ROLE_J3: "nebius",
    }.get(_text(role), "")


def _role_order(role: Any) -> int:
    """Sort key putting J1 before J2 before J3."""

    key = _text(role)
    return JUDGE_ROLES.index(key) if key in JUDGE_ROLES else len(JUDGE_ROLES)

def run_amendment_a1_eval(
    outcomes_path: Any,
    output_dir: Any,
    *,
    j1_fn: Callable[[str], Any] | None = None,
    j2_fn: Callable[[str], Any] | None = None,
    j3_fn: Callable[[str], Any] | None = None,
    seed: int = DEFAULT_EVAL_SEED,
    max_workers: int = DEFAULT_MAX_WORKERS,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    resume: bool = True,
) -> dict[str, Any]:
    """Run the Amendment A1 dual-judge semantic evaluation end to end.

    ``outcomes_path``
        The sealed Track A ``outcomes.jsonl`` (never modified).
    ``output_dir``
        Receives ``blind_key.json``, ``eval_outcomes.jsonl``,
        ``eval_summary.json`` and -- written last, and only when
        ``total_errors == 0`` -- ``EVAL_A1_OK``.
    ``j1_fn`` / ``j2_fn`` / ``j3_fn``
        ``judge(prompt) -> EvalReply`` callables for OpenAI (J1), Google (J2) and
        the Nebius tie-breaker (J3).  Defaults to the live factories above.
    ``seed`` / ``max_workers`` / ``bootstrap_resamples``
        Frozen shuffle seed, judge-call concurrency and paired-bootstrap resample
        count.
    ``resume``
        Reuse the verdicts already in ``eval_outcomes.jsonl`` for judgments of the
        *same frozen prompt* by the *same judge role and model*; failed or
        unparseable judgments are always retried.

    Blinding is verified programmatically **before** the first judge call: a leak
    of an adapter identity or of a telemetry field aborts the run instead of
    scoring an unblinded prompt.
    """

    if output_dir is None:
        raise ValueError("output_dir is required")
    source = Path(outcomes_path)
    if not source.is_file():
        raise FileNotFoundError(f"outcomes file not found: {source}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = _read_jsonl(source)
    if not rows:
        raise ValueError(f"outcomes file has no usable rows: {source}")
    source_sha256 = _sha256_file(source)

    packets, key_map = build_blind_packets(rows, seed=int(seed))
    packet_ids = [_text(packet.get("packet_id")) for packet in packets]
    prompts = {
        packet_id: build_eval_prompt(packet) for packet_id, packet in zip(packet_ids, packets)
    }
    prompt_sha256 = {packet_id: _sha256_text(prompts[packet_id]) for packet_id in packet_ids}

    # Programmatic blinding check -- runs before the first API call.
    leaks = _blinding_leaks(rows, packets, prompts)
    if leaks:
        sample = ", ".join(
            f"{leak['packet_id']}:{leak['leaked_token']}" for leak in leaks[:5]
        )
        raise RuntimeError(
            f"Amendment A1 blinded prompts are not blind (leaked field/token): {sample}"
        )

    blind_key_path = out / BLIND_KEY_NAME
    records_path = out / EVAL_OUTCOMES_NAME
    summary_path = out / EVAL_SUMMARY_NAME
    ok_path = out / EVAL_A1_OK_NAME

    # A stale sentinel must never outlive the bundle it certified.
    with contextlib.suppress(OSError):
        if ok_path.exists():
            ok_path.unlink()

    judges: dict[str, Callable[[str], Any] | None] = {
        JUDGE_ROLE_J1: j1_fn,
        JUDGE_ROLE_J2: j2_fn,
        JUDGE_ROLE_J3: j3_fn,
    }

    def _role_model(role: str) -> str:
        fn = judges.get(role)
        model = _text(getattr(fn, "model", "")) if fn is not None else ""
        return model or _DEFAULT_ROLE_MODELS[role]

    def _ensure_fn(role: str) -> Callable[[str], Any]:
        fn = judges.get(role)
        if fn is None:
            fn = _DEFAULT_FACTORIES[role]()
            judges[role] = fn
        return fn

    _write_json(
        blind_key_path,
        {
            "suite": "track-a-eval-a1",
            "task": "amendment_a1_blind_key",
            "amendment_id": AMENDMENT_ID,
            "amendment_frozen_date": AMENDMENT_FROZEN_DATE,
            "seed": int(seed),
            "source_outcomes": str(source),
            "source_outcomes_sha256": source_sha256,
            "packet_count": len(packets),
            "judges": {
                role: {"model": _role_model(role), "provider": _provider_for(role)}
                for role in JUDGE_ROLES
            },
            "packets": packet_ids,
            "key_map": key_map,
        },
    )

    records: dict[tuple[str, str], dict[str, Any]] = {}
    reused = 0
    if resume:
        for record in _read_jsonl(records_path):
            packet_id = _text(record.get("packet_id"))
            role = _text(record.get("judge_role"))
            if packet_id not in prompts or role not in JUDGE_ROLES:
                continue
            if not _reusable(
                record,
                role=role,
                prompt_sha256=prompt_sha256[packet_id],
                model=_role_model(role),
            ):
                continue
            records[(packet_id, role)] = record
            reused += 1

    lock = threading.Lock()
    append = bool(resume and records and records_path.is_file())
    _prepare_writable(records_path)
    sink = records_path.open("a" if append else "w", encoding="utf-8")
    if append:
        _ensure_trailing_newline(records_path, sink)

    new_calls = 0
    calls_by_role: dict[str, int] = {role: 0 for role in JUDGE_ROLES}

    def _emit(record: dict[str, Any]) -> None:
        nonlocal new_calls
        with lock:
            records[(_text(record.get("packet_id")), _text(record.get("judge_role")))] = record
            new_calls += 1
            calls_by_role[_text(record.get("judge_role"))] = (
                calls_by_role.get(_text(record.get("judge_role")), 0) + 1
            )
            sink.write(json.dumps(_jsonable(record), sort_keys=True, ensure_ascii=True) + "\n")
            sink.flush()

    def _judge_one(role: str, packet_id: str, judge_fn: Callable[[str], Any]) -> dict[str, Any]:
        record = _judge_call(
            judge_fn,
            prompts[packet_id],
            role=role,
            model=_role_model(role),
            prompt_sha256=prompt_sha256[packet_id],
        )
        record["packet_id"] = packet_id
        return record

    def _run_tasks(tasks: Sequence[tuple[str, str]]) -> None:
        if not tasks:
            return
        available: list[tuple[str, str, Callable[[str], Any]]] = []
        for role in sorted({task[0] for task in tasks}, key=_role_order):
            role_tasks = [packet_id for task_role, packet_id in tasks if task_role == role]
            try:
                judge_fn = _ensure_fn(role)
            except Exception as exc:  # noqa: BLE001 - missing key must not kill the run
                for packet_id in role_tasks:
                    _emit(
                        {
                            "packet_id": packet_id,
                            "judge_role": role,
                            "judge_model": _role_model(role),
                            "prompt_sha256": prompt_sha256[packet_id],
                            "verdict": "ERROR",
                            "is_yes": False,
                            "parse_ok": False,
                            "reply_text": "",
                            "error": _normalize_space(f"{type(exc).__name__}: {exc}")[:400],
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "usd_cost": 0.0,
                            "latency_ms": 0.0,
                        }
                    )
                continue
            available.extend((role, packet_id, judge_fn) for packet_id in role_tasks)

        if not available:
            return
        workers = max(1, int(max_workers))
        if workers == 1 or len(available) == 1:
            for role, packet_id, judge_fn in available:
                _emit(_judge_one(role, packet_id, judge_fn))
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_judge_one, role, packet_id, judge_fn)
                for role, packet_id, judge_fn in available
            ]
            for future in as_completed(futures):
                _emit(future.result())

    try:
        # Phase 1 -- J1 and J2 on every sealed packet.
        primary_tasks = [
            (role, packet_id)
            for role in (JUDGE_ROLE_J1, JUDGE_ROLE_J2)
            for packet_id in packet_ids
            if (packet_id, role) not in records
        ]
        _run_tasks(primary_tasks)

        # Phase 2 -- J3 tie-breaker ONLY where J1 != J2.
        tiebreak_tasks: list[tuple[str, str]] = []
        for packet_id in packet_ids:
            first = records.get((packet_id, JUDGE_ROLE_J1))
            second = records.get((packet_id, JUDGE_ROLE_J2))
            if _record_is_error(first) or _record_is_error(second):
                continue
            if bool(first.get("is_yes")) == bool(second.get("is_yes")):  # type: ignore[union-attr]
                continue
            if (packet_id, JUDGE_ROLE_J3) in records:
                continue
            tiebreak_tasks.append((JUDGE_ROLE_J3, packet_id))
        _run_tasks(tiebreak_tasks)
    finally:
        sink.close()

    judgment_rows = sorted(
        records.values(),
        key=lambda row: (_text(row.get("packet_id")), _role_order(row.get("judge_role"))),
    )
    _write_jsonl(records_path, judgment_rows)

    merged = _merged_records(packets, key_map, records)

    transport_errors = sum(1 for row in judgment_rows if _text(row.get("error")))
    parse_failures = sum(
        1
        for row in judgment_rows
        if not _text(row.get("error")) and row.get("parse_ok") is not True
    )
    total_errors = int(transport_errors + parse_failures)

    datasets = sorted({_text(record.get("dataset")) for record in merged})
    categories = sorted({_text(record.get("category")) for record in merged})
    adapters = _ordered_adapters(_text(record.get("adapter_key")) for record in merged)

    scope_names = ["overall"] + datasets
    for name in CANONICAL_DATASETS:
        if name not in scope_names:
            scope_names.append(name)

    def _scope_rows(scope: str) -> list[dict[str, Any]]:
        if scope == "overall":
            return merged
        return [record for record in merged if _text(record.get("dataset")) == scope]

    paired = {
        scope: _paired_comparisons(
            _scope_rows(scope),
            scope=scope,
            resamples=int(bootstrap_resamples),
            seed=int(seed),
        )
        for scope in scope_names
    }
    cost_per_correct = {
        scope: _cost_block(_scope_rows(scope), scope=scope) for scope in scope_names
    }
    cost_paired = {
        scope: _cost_paired_comparisons(
            _scope_rows(scope),
            scope=scope,
            resamples=int(bootstrap_resamples),
            seed=int(seed),
        )
        for scope in scope_names
    }

    scores = _scores(merged)

    summary: dict[str, Any] = {
        "suite": "track-a-eval-a1",
        "track": "track-a",
        "task": "amendment_a1_dual_judge_semantic_eval",
        "amendment_id": AMENDMENT_ID,
        "amendment_frozen_date": AMENDMENT_FROZEN_DATE,
        "epistemic_status": "supplementary_post_hoc_evaluation_amendment",
        "upstream_longmemeval_commit": UPSTREAM_LONGMEMEVAL_COMMIT,
        "upstream_longmemeval_sha256": UPSTREAM_LONGMEMEVAL_SHA256,
        "seed": int(seed),
        "max_workers": max(1, int(max_workers)),
        "bootstrap_resamples": int(bootstrap_resamples),
        "resume": bool(resume),
        "source_outcomes": str(source),
        "source_outcomes_sha256": source_sha256,
        "blinding_clean": True,
        "blind_key_sha256": _sha256_file(blind_key_path),
        "packet_count": len(packets),
        "total_items": len(rows),
        "total_packets": len(packets),
        "total_judgments": len(judgment_rows),
        "total_errors": total_errors,
        "total_transport_errors": int(transport_errors),
        "total_parse_failures": int(parse_failures),
        "total_reused": int(reused),
        "judge_calls": int(new_calls),
        "judge_calls_by_role": calls_by_role,
        "tiebreak_calls": int(calls_by_role.get(JUDGE_ROLE_J3, 0)),
        "datasets": datasets,
        "categories": categories,
        "adapter_keys": adapters,
        "judges": {
            role: {"model": _role_model(role), "provider": _provider_for(role)}
            for role in JUDGE_ROLES
        },
        # Original lexical vs J1 / J2 / adjudicated, overall and per slice.
        "overall": scores["overall"],
        "by_dataset": scores["by_dataset"],
        "by_category": scores["by_category"],
        "by_adapter": scores["by_adapter"],
        "inter_judge": _inter_judge_block(merged),
        "paired_comparisons": paired,
        "cost_per_correct": cost_per_correct,
        "cost_paired_comparisons": cost_paired,
        "judge_cost": _judge_cost_block(judgment_rows, new_calls=int(new_calls)),
        "cpcaq_accounting_note": (
            "measured_brain_usd is MEASURED (sum of the sealed usd_cost); "
            "estimated_embed_usd_point / estimated_embed_usd_upper are ESTIMATES "
            "(text-embedding-3-small at $0.02/1M tokens, 1.25x chunk-overlap upper "
            "bound) and are never presented as measured."
        ),
        "prompt_fidelity": {
            "longmemeval_templates_source": (
                f"upstream get_anscheck_prompt @ {UPSTREAM_LONGMEMEVAL_COMMIT}"
            ),
            "longmemeval_upstream_sha256": UPSTREAM_LONGMEMEVAL_SHA256,
            "upstream_verification": _upstream_fidelity(),
            "temporal_prompt_note": TEMPORAL_PROMPT_FIDELITY_NOTE,
            "locomo_templates_source": "EVALUATION_AMENDMENT_A1.md section 3 (frozen)",
        },
        "eval_a1_ok_last": True,
    }
    summary["economic_advantage"] = _economic_advantage(cost_per_correct["overall"])
    _write_json(summary_path, summary)

    artifact_sha256 = {
        BLIND_KEY_NAME: _sha256_file(blind_key_path),
        EVAL_OUTCOMES_NAME: _sha256_file(records_path),
        EVAL_SUMMARY_NAME: _sha256_file(summary_path),
    }
    for name, expected in artifact_sha256.items():
        if _sha256_file(out / name) != expected:
            raise RuntimeError(f"Amendment A1 artifact hash verification failed for {name!r}")

    # EVAL_A1_OK is the seal: written last, only after every artifact verified
    # AND zero judge errors and zero unparseable verdicts.
    if total_errors == 0:
        _write_json(
            ok_path,
            {
                "status": "ok",
                "suite": "track-a-eval-a1",
                "amendment_id": AMENDMENT_ID,
                "blinding_clean": True,
                "total_items": len(rows),
                "total_judgments": len(judgment_rows),
                "total_errors": 0,
                "judge_calls": int(new_calls),
                "tiebreak_calls": int(calls_by_role.get(JUDGE_ROLE_J3, 0)),
                "judges": {
                    role: _role_model(role) for role in JUDGE_ROLES
                },
                "source_outcomes_sha256": source_sha256,
                "artifact_sha256": artifact_sha256,
                "artifacts": sorted(artifact_sha256),
            },
        )
    return summary


def _upstream_fidelity() -> dict[str, Any]:
    """Run the verbatim check against the preserved upstream file, if present.

    Returns a small JSON-safe record instead of raising, so a missing or
    byte-identical-check-violating file is *reported* in ``eval_summary.json``
    rather than silently assumed: ``upstream_templates_verbatim`` is ``True`` only
    when the preserved file's SHA-256 matches the frozen constant *and* its
    ``get_anscheck_prompt`` literals equal the templates kept in this module.
    """

    path = Path(UPSTREAM_LONGMEMEVAL_PATH)
    if not path.is_file():
        return {
            "checked": False,
            "upstream_templates_verbatim": None,
            "reason": f"preserved upstream file not found at {path}",
        }
    try:
        verify_upstream_templates(path)
    except (RuntimeError, OSError, SyntaxError, ValueError) as exc:
        return {
            "checked": True,
            "upstream_templates_verbatim": False,
            "error": _normalize_space(str(exc))[:300],
        }
    return {
        "checked": True,
        "upstream_templates_verbatim": True,
        "upstream_sha256": _sha256_file(path),
        "upstream_commit": UPSTREAM_LONGMEMEVAL_COMMIT,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The ``python -m tracks.track_a.semantic_eval`` argument parser."""

    parser = argparse.ArgumentParser(
        prog="python -m tracks.track_a.semantic_eval",
        description=(
            "Run the Track A Evaluation Amendment A1 dual-judge semantic "
            "evaluation: blind the sealed outcomes, grade every packet with J1 "
            "and J2, tie-break with J3 only on disagreement, and seal "
            "blind_key.json / eval_outcomes.jsonl / eval_summary.json / EVAL_A1_OK."
        ),
    )
    parser.add_argument(
        "--outcomes",
        default=None,
        help="sealed Track A outcomes.jsonl (never modified)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory that receives the Amendment A1 artifact bundle",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument(
        "--bootstrap-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="re-judge every packet from scratch"
    )
    parser.add_argument(
        "--verify-upstream",
        nargs="?",
        const=UPSTREAM_LONGMEMEVAL_PATH,
        default=None,
        help=(
            "verify that the upstream get_anscheck_prompt templates are reproduced "
            "verbatim (optionally from an explicit path)"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit status."""

    args = build_parser().parse_args(list(argv) if argv is not None else None)

    verified: bool | None = None
    if args.verify_upstream:
        verified = verify_upstream_templates(args.verify_upstream)
        print(
            json.dumps(
                {
                    "upstream_templates_verbatim": bool(verified),
                    "upstream_file": str(args.verify_upstream),
                    "upstream_commit": UPSTREAM_LONGMEMEVAL_COMMIT,
                    "upstream_sha256": UPSTREAM_LONGMEMEVAL_SHA256,
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )

    if not args.outcomes or not args.output_dir:
        if verified is None:
            raise SystemExit("--outcomes and --output-dir are required")
        return 0

    summary = run_amendment_a1_eval(
        args.outcomes,
        args.output_dir,
        seed=int(args.seed),
        max_workers=int(args.max_workers),
        bootstrap_resamples=int(args.bootstrap_resamples),
        resume=not bool(args.no_resume),
    )
    print(
        json.dumps(
            {
                "blinding_clean": summary.get("blinding_clean"),
                "total_items": summary.get("total_items"),
                "total_errors": summary.get("total_errors"),
                "tiebreak_calls": summary.get("tiebreak_calls"),
                "inter_judge": {
                    "raw_agreement": summary.get("inter_judge", {}).get("raw_agreement"),
                    "cohen_kappa": summary.get("inter_judge", {}).get("cohen_kappa"),
                    "disagreements": summary.get("inter_judge", {}).get("disagreements"),
                },
                "eval_a1_ok": (Path(args.output_dir) / EVAL_A1_OK_NAME).exists(),
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    # Non-zero exit when the bundle could not be sealed (never hide judge errors).
    return 0 if int(summary.get("total_errors", 1)) == 0 else 1


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())


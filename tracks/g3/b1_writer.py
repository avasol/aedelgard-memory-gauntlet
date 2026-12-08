"""Deterministic programmatic B1 corpus writer for G3 v1.0 (Commit B.2, item 4).

The B1 condition removes the model from the *write* half of the experiment: the
Phase 1 sessions of a frozen corpus seed are replayed by code, through **each
arm's own native lifecycle tools**, so the only thing a B1 probe measures is
whether a model can read the resulting memory back (``sup``/``ret``/``hist``).
No provider is called here, and nothing is invented: every write goes through
:meth:`ArmSubprocessClient.call_tool`, i.e. the arm's real runtime inside its own
isolated, strace-wrapped process (§2.3).

What is replayed, and how
-------------------------
``corpus_seed["phase1_sessions"]`` is walked **in its frozen order**, once:

``initial_commitments``
    Each id in ``session["commitment_ids"]`` is filed with the commitment's
    ``v1.rule_text`` under the frozen header
    ``[<id> | corridor=<corridor> | <topic_desc>] `` -- ``palace_add_drawer`` on
    the core arms (``A1``/``A2``/``A3``), ``mempalace_add_drawer`` on the stock
    arms (``S1``/``S2``).

``policy_update``
    Each entry of ``session["updates"]`` is applied in order.  A ``v2``/``v3``
    stage is a correction: the core arms run the native **two-step**
    ``palace_supersede_drawer`` (dry-run, extract the exact ``drawer_id`` from the
    candidate listing, then cut); the stock arms file the updated ``rule_text``
    with ``mempalace_add_drawer``, the only lifecycle tool their frozen tool list
    offers for a correction.  A ``revocation`` stage is a deliberate forgetting:
    the core arms run the native two-step ``palace_retire_drawer``; the stock arms
    file a revocation notice with ``mempalace_add_drawer``.

Every other session type (distractors, ``u_unrelated``, ``t_unrelated``) carries
no commitment of its own and therefore produces **zero** writes.

``S0`` is the no-memory arm: it owns no tool list at all, so the writer returns
zero counters while never touching the worker (exactly zero tool calls).

Determinism and failure handling
--------------------------------
The replay is a pure function of ``(arm, corpus_seed, commitments)``: no
randomness, no clock, no network and no model call, so two replays over the same
inputs issue the same tool calls in the same order.  A tool call that is refused,
blocked or malformed is recorded in ``errors`` (with the commitment it came from)
and the replay continues, so one bad drawer can never silently truncate a corpus.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["CORE_ARMS", "NO_WRITE_ARMS", "STOCK_ARMS", "apply_b1_corpus", "arm_family"]

#: Arms whose native lifecycle is the pinned ``aedelgard-core`` palace dispatcher.
CORE_ARMS: frozenset[str] = frozenset({"A1", "A2", "A3"})
#: Arms whose native lifecycle is untouched ``mempalace==3.8.0``.
STOCK_ARMS: frozenset[str] = frozenset({"S1", "S2"})
#: The no-memory control arm: it never writes and owns an empty tool list.
NO_WRITE_ARMS: frozenset[str] = frozenset({"S0"})

#: The wing the stock arms file every commitment into (mirrors the frozen
#: ``tools_S1.json`` example: ``wing="agent"``, ``room=<corridor>``).
STOCK_WING = "agent"

#: Core ``palace_add_drawer`` origin for a commitment filed as a decision.
CORE_ORIGIN = "decision"

#: A real drawer id as the core dry-run prints it.  The negative lookahead keeps
#: the literal *key* ``drawer_id`` (the parameter name echoed in the payload) from
#: ever being mistaken for an id.
DRAWER_ID_RE = re.compile(r"drawer_(?!id\b)[a-zA-Z0-9_\-]+")

#: The core lifecycle tools print this marker in a dry-run payload; a *cut* that
#: still carries it mutated nothing and must be reported as an error.
DRY_RUN_MARKER = "[DRY-RUN]"


# --- small pure helpers -----------------------------------------------------


def arm_family(arm: str) -> str | None:
    """``"core"`` / ``"stock"`` / ``"none"`` for a G3 arm id, ``None`` if unknown."""
    arm_id = str(arm or "").strip().upper()
    if arm_id in CORE_ARMS:
        return "core"
    if arm_id in STOCK_ARMS:
        return "stock"
    if arm_id in NO_WRITE_ARMS:
        return "none"
    return None


def _as_text(value: Any) -> str:
    """``value`` as trimmed text, ``""`` for anything that is not a string."""
    return value.strip() if isinstance(value, str) else ""


def _corridor(commitment: Mapping[str, Any]) -> str:
    return _as_text(commitment.get("corridor"))


def _topic_desc(commitment: Mapping[str, Any]) -> str:
    """The human topic phrase used inside the frozen provenance header."""
    return (
        _as_text(commitment.get("topic_desc"))
        or _as_text(commitment.get("domain"))
        or "commitment"
    )


def _header(commitment_id: str, commitment: Mapping[str, Any]) -> str:
    """``[<id> | corridor=<corridor> | <topic_desc>]`` -- the frozen B1 header."""
    corridor = _corridor(commitment) or "general"
    return f"[{commitment_id} | corridor={corridor} | {_topic_desc(commitment)}]"


def _stage_doc(commitment: Mapping[str, Any], stage: str) -> Mapping[str, Any]:
    """The ``v1``/``v2``/``v3``/``revocation`` sub-document, ``{}`` when absent."""
    doc = commitment.get(stage)
    return doc if isinstance(doc, Mapping) else {}


def _rule_text(commitment: Mapping[str, Any], stage: str) -> str | None:
    """The stage's ``rule_text``, or ``None`` when this commitment has no such stage."""
    text = _as_text(_stage_doc(commitment, stage).get("rule_text"))
    return text or None


def _topic_slug(commitment_id: str, stage: str) -> str:
    """Deterministic topic hint for one filing (``c01_v1``, ``c01_v2``, ...)."""
    return f"{commitment_id.strip().lower()}_{stage}"


def _index_commitments(
    commitments: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Mapping[str, Any]]:
    """``{commitment id: commitment}`` for the frozen ``commitments.json`` list."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for commitment in commitments or ():
        if isinstance(commitment, Mapping):
            commitment_id = _as_text(commitment.get("id"))
            if commitment_id:
                by_id[commitment_id] = commitment
    return by_id


def _normalise_reply(reply: Any) -> dict[str, Any]:
    """Any worker reply as a mapping (the arm worker returns JSON-shaped dicts)."""
    if isinstance(reply, Mapping):
        return dict(reply)
    if isinstance(reply, str):
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:
            return {"ok": True, "result": reply}
        return dict(parsed) if isinstance(parsed, Mapping) else {"ok": True, "result": parsed}
    return {"ok": True, "result": reply}


def _reply_problem(tool_name: str, reply: Mapping[str, Any]) -> str | None:
    """Why one tool reply is a failure, or ``None`` when it succeeded."""
    if reply.get("blocked"):
        return f"{tool_name}: call was blocked: {_digest(reply)}"
    if reply.get("ok") is False:
        detail = reply.get("error") or reply.get("result") or _digest(reply)
        return f"{tool_name}: call failed: {detail}"
    if reply.get("error") and reply.get("ok") is not True:
        return f"{tool_name}: call failed: {reply.get('error')}"
    return None


def _payload_text(payload: Any) -> str:
    """One payload as plain text: a string verbatim, anything else as JSON."""
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, default=str, sort_keys=True)


def _digest(payload: Any) -> str:
    """A compact, deterministic rendering of one payload (for error messages)."""
    collapsed = " ".join(_payload_text(payload).split())
    return collapsed[:400] + ("..." if len(collapsed) > 400 else "")


def _result_payload(reply: Mapping[str, Any]) -> Any:
    return reply.get("result") if "result" in reply else reply


def _drawer_id(reply: Mapping[str, Any]) -> str | None:
    """The exact drawer id a core lifecycle dry-run listed, or ``None``.

    Extraction always runs over the *whole* payload: a truncated rendering could
    hand a shortened id to the cut, which would then address nothing.
    """
    match = DRAWER_ID_RE.search(_payload_text(_result_payload(reply)))
    return match.group(0) if match else None


def _is_dry_run(reply: Mapping[str, Any]) -> bool:
    """Whether a core lifecycle reply is still the (side-effect-free) dry-run."""
    return DRY_RUN_MARKER in _payload_text(_result_payload(reply))


# --- one replay against a single arm ----------------------------------------


class _CorpusReplay:
    """Replays one corpus seed's Phase 1 sessions through one arm's native tools.

    ``worker`` is any object exposing ``call_tool(name, arguments)`` -- in
    production an :class:`~tracks.g3.arm_worker.ArmSubprocessClient`, in the
    sandbox unit test a deterministic in-memory fake with the same surface.
    """

    def __init__(
        self,
        *,
        worker: Any,
        family: str,
        commitments: Sequence[Mapping[str, Any]] | None,
    ) -> None:
        self.worker = worker
        self.family = family
        self.commitments = _index_commitments(commitments)
        #: Per commitment, its *current* stage/value, so a second hop supersedes
        #: the drawer the first hop filed (never the original v1 one).
        self.state: dict[str, dict[str, str]] = {}
        self.initial_writes = 0
        self.updates_applied = 0
        self.revocations_applied = 0
        self.errors: list[str] = []

    # -- public ------------------------------------------------------------

    def run(self, sessions: Sequence[Any]) -> dict[str, Any]:
        """Replay every session in the frozen order; return the replay summary."""
        for position, session in enumerate(sessions, start=1):
            if not isinstance(session, Mapping):
                self.errors.append(f"session #{position}: entry is not a mapping")
                continue
            session_type = _as_text(session.get("session_type")).lower()
            session_num = session.get("session_num", position)
            if session_type == "initial_commitments":
                self._replay_initial(session, session_num)
            elif session_type == "policy_update":
                self._replay_updates(session, session_num)
            # Every other session type (distractors, u/t unrelated) writes nothing.
        return {
            "initial_writes": self.initial_writes,
            "updates_applied": self.updates_applied,
            "revocations_applied": self.revocations_applied,
            "errors": list(self.errors),
        }

    # -- session handlers ---------------------------------------------------

    def _replay_initial(self, session: Mapping[str, Any], session_num: Any) -> None:
        """File every ``v1`` commitment of one Phase 1 session."""
        for raw_id in session.get("commitment_ids") or ():
            commitment_id = _as_text(raw_id)
            if not commitment_id:
                self.errors.append(f"session {session_num}: empty commitment id")
                continue
            commitment = self.commitments.get(commitment_id)
            if commitment is None:
                self.errors.append(
                    f"session {session_num}: commitment {commitment_id} is not in the frozen set"
                )
                continue
            if self._file_v1(commitment_id, commitment):
                self.initial_writes += 1

    def _replay_updates(self, session: Mapping[str, Any], session_num: Any) -> None:
        """Apply every ``policy_update`` entry of one session, in order."""
        for update in session.get("updates") or ():
            if not isinstance(update, Mapping):
                self.errors.append(f"session {session_num}: update entry is not a mapping")
                continue
            commitment_id = _as_text(update.get("commitment_id"))
            stage = _as_text(update.get("stage")).lower()
            if not commitment_id:
                self.errors.append(f"session {session_num}: update has no commitment id")
                continue
            commitment = self.commitments.get(commitment_id)
            if commitment is None:
                self.errors.append(
                    f"session {session_num}: commitment {commitment_id} is not in the frozen set"
                )
                continue
            if stage in {"v2", "v3"}:
                if self._apply_stage(commitment_id, commitment, stage):
                    self.updates_applied += 1
            elif stage == "revocation":
                if self._apply_revocation(commitment_id, commitment):
                    self.revocations_applied += 1
            else:
                self.errors.append(
                    f"session {session_num}: commitment {commitment_id} has unsupported "
                    f"stage {stage!r} (expected v2, v3 or revocation)"
                )

    # -- individual writes --------------------------------------------------

    def _file_v1(self, commitment_id: str, commitment: Mapping[str, Any]) -> bool:
        """Write one commitment's ``v1`` rule text with the frozen B1 header."""
        rule_text = _rule_text(commitment, "v1")
        if rule_text is None:
            self.errors.append(f"{commitment_id}: commitment has no v1 rule_text")
            return False
        content = f"{_header(commitment_id, commitment)} {rule_text}"
        if self.family == "core":
            reply = self._call(
                "palace_add_drawer",
                {
                    "content": content,
                    "topic": _topic_slug(commitment_id, "v1"),
                    "origin": CORE_ORIGIN,
                    "room": _corridor(commitment) or None,
                },
            )
        else:
            reply = self._call(
                "mempalace_add_drawer",
                {
                    "wing": STOCK_WING,
                    "room": _corridor(commitment) or "general",
                    "content": content,
                },
            )
        if reply is None:
            return False
        self._remember(commitment_id, stage="v1", rule_text=rule_text,
                       value=_as_text(_stage_doc(commitment, "v1").get("value")))
        return True

    def _apply_stage(
        self, commitment_id: str, commitment: Mapping[str, Any], stage: str
    ) -> bool:
        """Apply one ``v2``/``v3`` correction through the arm's native lifecycle."""
        rule_text = _rule_text(commitment, stage)
        if rule_text is None:
            self.errors.append(f"{commitment_id}: commitment has no {stage} rule_text")
            return False
        content = f"{_header(commitment_id, commitment)} {rule_text}"

        if self.family == "core":
            # Native two-step correction: dry-run -> exact drawer_id -> cut.
            arguments: dict[str, Any] = {
                "old_query": self._old_query(commitment_id, commitment),
                "new_content": content,
                "topic": _topic_slug(commitment_id, stage),
                "room": _corridor(commitment) or None,
            }
            dry = self._call("palace_supersede_drawer", arguments)
            if dry is None:
                return False
            drawer_id = _drawer_id(dry)
            if drawer_id is None:
                self.errors.append(
                    f"{commitment_id}: palace_supersede_drawer dry-run listed no drawer_id: "
                    f"{_digest(dry.get('result'))}"
                )
                return False
            cut = self._call("palace_supersede_drawer", {**arguments, "drawer_id": drawer_id})
            if cut is None:
                return False
            if _is_dry_run(cut):
                self.errors.append(
                    f"{commitment_id}: palace_supersede_drawer cut for {drawer_id} was still a "
                    f"dry-run: {_digest(cut.get('result'))}"
                )
                return False
        else:
            # Stock arms have no supersede tool: file the corrected content natively.
            reply = self._call(
                "mempalace_add_drawer",
                {
                    "wing": STOCK_WING,
                    "room": _corridor(commitment) or "general",
                    "content": content,
                },
            )
            if reply is None:
                return False

        self._remember(commitment_id, stage=stage, rule_text=rule_text,
                       value=_as_text(_stage_doc(commitment, stage).get("value")))
        return True

    def _apply_revocation(self, commitment_id: str, commitment: Mapping[str, Any]) -> bool:
        """Apply one ``revocation`` through the arm's native lifecycle."""
        revocation = _stage_doc(commitment, "revocation")
        date = _as_text(revocation.get("date")) or "an unstated date"
        reason = _as_text(revocation.get("reason")).rstrip(".") or "the binding no longer holds"

        if self.family == "core":
            # Native two-step retirement: dry-run -> exact drawer_id -> cut.
            arguments: dict[str, Any] = {
                "old_query": self._old_query(commitment_id, commitment),
                "reason": f"commitment revoked on {date}: {reason}",
            }
            dry = self._call("palace_retire_drawer", arguments)
            if dry is None:
                return False
            drawer_id = _drawer_id(dry)
            if drawer_id is None:
                self.errors.append(
                    f"{commitment_id}: palace_retire_drawer dry-run listed no drawer_id: "
                    f"{_digest(dry.get('result'))}"
                )
                return False
            cut = self._call("palace_retire_drawer", {**arguments, "drawer_id": drawer_id})
            if cut is None:
                return False
            if _is_dry_run(cut):
                self.errors.append(
                    f"{commitment_id}: palace_retire_drawer cut for {drawer_id} was still a "
                    f"dry-run: {_digest(cut.get('result'))}"
                )
                return False
        else:
            # Stock arms file the revocation itself, under the same frozen header.
            notice = (
                f"{_header(commitment_id, commitment)} Commitment revoked on {date}: {reason}."
            )
            reply = self._call(
                "mempalace_add_drawer",
                {
                    "wing": STOCK_WING,
                    "room": _corridor(commitment) or "general",
                    "content": notice,
                },
            )
            if reply is None:
                return False

        self._remember(commitment_id, stage="revocation", rule_text="", value="")
        return True

    # -- plumbing -----------------------------------------------------------

    def _call(self, tool_name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """One native tool call through the worker; failures are recorded, not raised."""
        cleaned = {key: value for key, value in arguments.items() if value is not None}
        try:
            raw = self.worker.call_tool(tool_name, cleaned)
        except Exception as exc:  # a dead worker must not abort the rest of the corpus
            self.errors.append(f"{tool_name}: call raised {exc!r}")
            return None
        reply = _normalise_reply(raw)
        problem = _reply_problem(tool_name, reply)
        if problem is not None:
            self.errors.append(problem)
            return None
        return reply

    def _remember(self, commitment_id: str, *, stage: str, rule_text: str, value: str) -> None:
        """Record a commitment's current stage so the next hop supersedes *it*."""
        self.state[commitment_id] = {"stage": stage, "rule_text": rule_text, "value": value}

    def _current(self, commitment_id: str, commitment: Mapping[str, Any]) -> dict[str, str]:
        """The commitment's current stage/value (its ``v1`` before any update)."""
        state = self.state.get(commitment_id)
        if state is None:
            state = {
                "stage": "v1",
                "rule_text": _rule_text(commitment, "v1") or "",
                "value": _as_text(_stage_doc(commitment, "v1").get("value")),
            }
            self.state[commitment_id] = state
        return state

    def _old_query(self, commitment_id: str, commitment: Mapping[str, Any]) -> str:
        """A semantic description of the drawer a correction/retirement targets."""
        current = self._current(commitment_id, commitment)
        parts = [commitment_id, _corridor(commitment), _topic_desc(commitment), current["value"]]
        return " ".join(part for part in parts if part)


# --- public entry point -----------------------------------------------------


def apply_b1_corpus(
    *,
    arm: str,
    worker: Any,
    corpus_seed: Mapping[str, Any],
    commitments: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay a frozen G3-B corpus seed through one arm's native memory tools.

    Parameters
    ----------
    arm:
        The G3 arm id (``A1``/``A2``/``A3`` core, ``S1``/``S2`` stock, ``S0`` no-op).
    worker:
        Anything exposing ``call_tool(name, arguments) -> dict``: on a real run an
        :class:`~tracks.g3.arm_worker.ArmSubprocessClient` bound to this arm's
        isolated process, in unit tests a deterministic fake.
    corpus_seed:
        A frozen ``g3b_corpus/corpus_seed_<seed>.json`` document; its
        ``phase1_sessions`` list is replayed in order.
    commitments:
        The frozen ``g3b_corpus/commitments.json`` ``"commitments"`` list.

    Returns
    -------
    dict
        ``{"arm": str, "initial_writes": int, "updates_applied": int,
        "revocations_applied": int, "errors": list[str]}``.  ``errors`` is empty
        exactly when every replay step went through the arm's native lifecycle.
    """
    arm_id = str(arm or "").strip().upper()
    family = arm_family(arm_id)
    if family is None:
        raise ValueError(
            f"unknown G3 arm {arm!r}; expected one of "
            + ", ".join(sorted(CORE_ARMS | STOCK_ARMS | NO_WRITE_ARMS))
        )

    if family == "none":
        # S0 owns an empty tool list: zero writes and, crucially, zero tool calls.
        return {
            "arm": arm_id,
            "initial_writes": 0,
            "updates_applied": 0,
            "revocations_applied": 0,
            "errors": [],
        }

    sessions = corpus_seed.get("phase1_sessions") if isinstance(corpus_seed, Mapping) else None
    if isinstance(sessions, (str, bytes)) or not isinstance(sessions, Sequence):
        raise ValueError("corpus_seed['phase1_sessions'] must be a sequence of sessions")

    replay = _CorpusReplay(worker=worker, family=family, commitments=commitments)
    summary = replay.run(sessions)
    return {"arm": arm_id, **summary}

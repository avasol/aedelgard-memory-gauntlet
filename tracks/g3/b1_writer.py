"""Deterministic programmatic B1 corpus writer for G3 v1.0 (Commit B.2, item 4).

The B1 condition removes the model from the *write* half of the experiment: the
Phase 1 sessions of a frozen corpus seed are replayed by code, through **each
arm's own native lifecycle tools**, so the only thing a B1 probe measures is
whether a model can read the resulting memory back (``sup``/``ret``/``hist``).
No provider is called here, and nothing is invented: every write goes through
:meth:`ArmSubprocessClient.call_tool`, i.e. the arm's real runtime inside its own
isolated, strace-wrapped process (§2.3).

§2.4 parity
-----------
Each arm applies every corpus step with *its own* closest native correct
operation, and each write reaches **both** memory surfaces the arm owns (drawers
and knowledge-graph triples), so neither arm is handed a structural advantage:

``initial_commitments``
    Core arms (``A1``/``A2``/``A3``): ``palace_add_drawer`` + ``palace_kg_add``.
    Stock arms (``S1``/``S2``): ``mempalace_add_drawer`` + ``mempalace_kg_add``.
    The exact ``drawer_id`` of every filing is tracked per commitment -- stock
    returns it in its reply, core is resolved from the ``path=`` its reply printed
    -- because that exact id is the only handle a correction/retirement takes.

``policy_update`` / ``v2``|``v3``
    Core: the native **two-step** ``palace_supersede_drawer`` (dry-run, then cut
    the exact ``drawer_id`` this writer tracked when it filed that drawer -- never
    a dry-run candidate) plus ``palace_kg_invalidate`` on the old triple and
    ``palace_kg_add`` for the new one (core has no ``kg_supersede``).  Stock:
    ``mempalace_update_drawer`` on the tracked ``drawer_id`` plus
    ``mempalace_kg_supersede`` on the triple.

``policy_update`` / ``revocation``
    Core: the native two-step ``palace_retire_drawer`` plus
    ``palace_kg_invalidate``.  Stock: ``mempalace_update_drawer`` marking the
    drawer ``REVOKED`` plus ``mempalace_kg_invalidate``.

Core drawer addressing
----------------------
Core's ``palace_add_drawer`` reply carries no drawer id: it names the file it
wrote (``path=<timestamp>_<slug>.md``).  So the id of every drawer a core filing
creates -- the ``v1`` drawer and the replacement a ``palace_supersede_drawer`` cut
files -- is resolved *exactly*, through ``worker.lookup_filed_drawer(filename)``,
which must name exactly one drawer.  Every later supersede/retire cut is aimed at
that **tracked** id, never at whatever candidate happens to rank first in the
dry-run listing, and the cut reply must confirm the tracked id.  A filing that
cannot be resolved to exactly one drawer, a commitment with no tracked id, a
tracked drawer that is missing or no longer ``active`` at cut time, or a cut reply
that does not confirm the tracked id is an ``errors`` entry (which voids the run),
never a guess.

Every other session type (distractors, ``u_unrelated``, ``t_unrelated``) carries
no commitment of its own and therefore produces **zero** writes.

``S0`` is the no-memory arm: it owns no tool list at all, so the writer returns
zero counters while never touching the worker (exactly zero tool calls).

Session lifecycle
-----------------
For the auto-capturing arms (``A2``/``A3`` journal, ``S2`` ``convo_miner``) each
replayed session is wrapped in the worker's own ``begin_session`` /
``record_turn`` / ``end_session`` when the worker exposes them, so the archive
that arm's probes search is populated exactly as it would be in a live session.
An exception from any of those three hooks is an ``errors`` entry (never a
warning): the arm's auto-storage failed to capture a session the replay just
performed, so the archive the probes would search is not the one the corpus
describes and the caller voids the run (``VOID_B1_WRITER_ERRORS``).

Determinism and failure handling
--------------------------------
The replay is a pure function of ``(arm, corpus_seed, commitments)``: no
randomness, no clock, no network and no model call, so two replays over the same
inputs issue the same tool calls in the same order.

* ``errors`` records a refused, blocked or malformed **drawer-lifecycle** call
  (and the commitment it came from), an unresolvable tracked drawer id, a tracked
  drawer that is not ``active`` at cut time, a cut reply that does not confirm
  the tracked id, and an exception from a session hook (``begin_session`` /
  ``record_turn`` / ``end_session``) on an auto-capturing arm, whose auto-storage
  then did not capture the replayed session.  On a drawer-lifecycle error the
  replay stops *that commitment* so one bad drawer can never silently truncate a
  corpus; every ``errors`` entry voids the run at the caller.
* ``warnings`` records a §2.4 **KG companion** call (``*_kg_add`` /
  ``*_kg_supersede`` / ``*_kg_invalidate`` / ``mempalace_update_drawer``) that
  this arm's runtime refused, a dry-run whose top candidate is not the tracked
  drawer (the cut follows the *tracked* id anyway), and an update for a commitment
  this corpus slice never filed (there is no drawer of ours to correct).  Such an
  entry is reported, never hidden, but it does not void the drawer replay: the
  drawer write is the graded artefact and a KG-less runtime must not make a whole
  corpus ungradeable.
* ``tool_counts`` counts the native tool calls that actually succeeded.
* ``tracked_drawer_ids`` / ``cut_drawer_ids`` report the exact ids each commitment
  currently lives in and the ids this replay cut, in cut order.

``errors`` is therefore empty exactly when every drawer-lifecycle step went
through the arm's native lifecycle and addressed the drawer this writer filed, and
every session hook of an auto-capturing arm captured its replayed session;
``warnings`` is empty when both surfaces were written for every corpus step.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "CORE_ARMS",
    "KG_PREDICATE",
    "NO_WRITE_ARMS",
    "SESSION_ARMS",
    "STOCK_ARMS",
    "apply_b1_corpus",
    "arm_family",
]

#: Arms whose native lifecycle is the pinned ``aedelgard-core`` palace dispatcher.
CORE_ARMS: frozenset[str] = frozenset({"A1", "A2", "A3"})
#: Arms whose native lifecycle is untouched ``mempalace==3.8.0``.
STOCK_ARMS: frozenset[str] = frozenset({"S1", "S2"})
#: The no-memory control arm: it never writes and owns an empty tool list.
NO_WRITE_ARMS: frozenset[str] = frozenset({"S0"})
#: Arms that auto-capture conversations (``A2``/``A3`` journal, ``S2`` miner) and
#: therefore get their sessions wrapped in ``begin_session``/``end_session``.
SESSION_ARMS: frozenset[str] = frozenset({"A2", "A3", "S2"})

#: The wing the stock arms file every commitment into (mirrors the frozen
#: ``tools_S1.json`` example: ``wing="agent"``, ``room=<corridor>``).
STOCK_WING = "agent"

#: Core ``palace_add_drawer`` origin for a commitment filed as a decision.
CORE_ORIGIN = "decision"

#: The KG predicate every corpus commitment is filed under: the value the policy
#: binds the commitment to (``C01 --policy_value--> denimed_hailers``).
KG_PREDICATE = "policy_value"

#: The marker a revoked drawer's content carries, so a revocation is legible both
#: to a reader and to the retrieval probes.
REVOKED_MARKER = "REVOKED"

#: A real drawer id as the core dry-run prints it.  The negative lookahead keeps
#: the literal *key* ``drawer_id`` (the parameter name echoed in the payload) from
#: ever being mistaken for an id.
DRAWER_ID_RE = re.compile(r"drawer_(?!id\b)[a-zA-Z0-9_\-]+")

#: The core lifecycle tools print this marker in a dry-run payload; a *cut* that
#: still carries it mutated nothing and must be reported as an error.
DRY_RUN_MARKER = "[DRY-RUN]"

#: A core *filing* reply names the file it wrote as ``path=<filename>.md``; that
#: name -- never a dry-run candidate -- is how the writer resolves the exact id of
#: the drawer it must later cut.
FILED_PATH_RE = re.compile(r"path=(\S+)")

#: The suffix a core reply's ``path=`` must carry to name a real drawer file.
FILED_PATH_SUFFIX = ".md"

#: The confirmation a core supersede cut prints for the drawer it closed.
SUPERSEDE_CONFIRMATION = "superseded old drawer "

#: The confirmation a core retire cut prints for the drawer it retired.
RETIRE_CONFIRMATION = "Retired to history: "

#: Keys under which a filing reply names the drawer it just wrote.
DRAWER_ID_KEYS = ("drawer_id", "id")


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


def _stage_value(commitment: Mapping[str, Any], stage: str) -> str:
    """The stage's ``value`` (the bound token the probes look for), ``""`` if absent."""
    return _as_text(_stage_doc(commitment, stage).get("value"))


def _stage_date(commitment: Mapping[str, Any], stage: str) -> str:
    """The stage's ``date`` (validity boundary for the KG), ``""`` if absent."""
    return _as_text(_stage_doc(commitment, stage).get("date"))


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


def _mapping_payload(payload: Any) -> Mapping[str, Any] | None:
    """``payload`` as a mapping, parsing a JSON string when needed."""
    if isinstance(payload, Mapping):
        return payload
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, Mapping) else None
    return None


def _drawer_id(reply: Mapping[str, Any]) -> str | None:
    """The exact drawer id a core lifecycle dry-run listed, or ``None``.

    Extraction always runs over the *whole* payload: a truncated rendering could
    hand a shortened id to the cut, which would then address nothing.
    """
    match = DRAWER_ID_RE.search(_payload_text(_result_payload(reply)))
    return match.group(0) if match else None


def _filed_drawer_id(reply: Mapping[str, Any]) -> str | None:
    """The drawer id a *filing* reply reports (``drawer_id`` or ``id``), or ``None``.

    Stock's in-place correction is addressed by exact id, so the id of every
    drawer this writer files is tracked from the reply that filed it.
    """
    payload = _result_payload(reply)
    document = _mapping_payload(payload)
    if document is not None:
        for key in DRAWER_ID_KEYS:
            candidate = _as_text(document.get(key))
            if candidate:
                return candidate
    # Last resort: a plain-text reply such as ``Filed drawer_agent_general_ab12``.
    match = DRAWER_ID_RE.search(_payload_text(payload))
    return match.group(0) if match else None


def _filed_filename(reply: Mapping[str, Any]) -> str | None:
    """The ``path=<filename>.md`` a core *filing* reply reports, or ``None``.

    Core's ``palace_add_drawer`` never echoes a drawer id, so the file it wrote is
    the only exact handle on the drawer.  The file name ends at the first
    whitespace and must end in ``.md``.
    """
    for match in FILED_PATH_RE.finditer(_payload_text(_result_payload(reply))):
        candidate = match.group(1).strip("\"'`")
        if candidate.endswith(FILED_PATH_SUFFIX):
            return candidate
    return None


def _lookup_drawer_ids(document: Mapping[str, Any]) -> list[str]:
    """The ``drawer_ids`` of one ``lookup_filed_drawer`` reply, in reply order."""
    raw = document.get("drawer_ids")
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, Sequence):
        return [text for text in (_as_text(item) for item in raw) if text]
    return []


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
        arm: str,
        family: str,
        commitments: Sequence[Mapping[str, Any]] | None,
    ) -> None:
        self.worker = worker
        self.arm = arm
        self.family = family
        self.commitments = _index_commitments(commitments)
        #: Per commitment, its *current* stage/value/drawer, so a second hop
        #: supersedes the drawer the first hop filed (never the original v1 one).
        self.state: dict[str, dict[str, str]] = {}
        #: Per commitment, the exact id of the drawer it currently lives in (core
        #: resolves it from the ``path=`` each filing reports; stock from its own
        #: filing reply), and the ids this writer cut, in cut order.
        self.tracked_drawer_ids: dict[str, str] = {}
        self.cut_drawer_ids: dict[str, list[str]] = {}
        #: Commitments this replay tried to file.  A commitment outside this set was
        #: simply never part of this corpus slice, so it has no drawer of ours to
        #: correct (a skip); one inside it that has no tracked id is a mismatch.
        self.filing_attempts: set[str] = set()
        self.initial_writes = 0
        self.updates_applied = 0
        self.revocations_applied = 0
        self.tool_counts: dict[str, int] = {}
        self.errors: list[str] = []
        self.warnings: list[str] = []
        #: ``True`` while a live session is open on this worker (A2/A3/S2 only).
        self._session_open = False
        self._hooks = arm in SESSION_ARMS and all(
            callable(getattr(worker, hook, None))
            for hook in ("begin_session", "record_turn", "end_session")
        )

    # -- public ------------------------------------------------------------

    def run(self, sessions: Sequence[Any]) -> dict[str, Any]:
        """Replay every session in the frozen order; return the replay summary."""
        for position, session in enumerate(sessions, start=1):
            if not isinstance(session, Mapping):
                self.errors.append(f"session #{position}: entry is not a mapping")
                continue
            session_type = _as_text(session.get("session_type")).lower()
            session_num = session.get("session_num", position)
            self._open_session(session_type, session, session_num)
            if session_type == "initial_commitments":
                self._replay_initial(session, session_num)
            elif session_type == "policy_update":
                self._replay_updates(session, session_num)
            # Every other session type (distractors, u/t unrelated) writes nothing.
            self._close_session(session_num)
        return {
            "initial_writes": self.initial_writes,
            "updates_applied": self.updates_applied,
            "revocations_applied": self.revocations_applied,
            "tool_counts": dict(sorted(self.tool_counts.items())),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "tracked_drawer_ids": dict(self.tracked_drawer_ids),
            "cut_drawer_ids": {
                commitment_id: list(drawer_ids)
                for commitment_id, drawer_ids in self.cut_drawer_ids.items()
            },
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
            if self.family == "core" and commitment_id not in self.filing_attempts:
                # The frozen seeds are replayed session-by-session, so a slice can
                # carry an update to a commitment whose *filing* session it omits.
                # Core addresses drawers only by their tracked exact id, and this
                # replay filed no drawer of its own for that commitment, so nothing
                # can (or may) be cut: reported and skipped, never guessed.
                self.warnings.append(
                    f"{commitment_id}: WARNING: this corpus slice replays an update for a "
                    f"commitment whose filing it never replays, so no tracked drawer of ours "
                    f"exists; the {stage or 'update'} step was skipped"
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
        """Write one commitment's ``v1`` rule text and its ``v1`` KG triple."""
        rule_text = _rule_text(commitment, "v1")
        if rule_text is None:
            self.errors.append(f"{commitment_id}: commitment has no v1 rule_text")
            return False
        content = f"{_header(commitment_id, commitment)} {rule_text}"
        value = _stage_value(commitment, "v1")
        if self.family == "core":
            drawer_tool, kg_tool = "palace_add_drawer", "palace_kg_add"
            arguments: dict[str, Any] = {
                "content": content,
                "topic": _topic_slug(commitment_id, "v1"),
                "origin": CORE_ORIGIN,
                "room": _corridor(commitment) or None,
            }
        else:
            drawer_tool, kg_tool = "mempalace_add_drawer", "mempalace_kg_add"
            arguments = {
                "wing": STOCK_WING,
                "room": _corridor(commitment) or "general",
                "content": content,
            }

        self.filing_attempts.add(commitment_id)
        reply = self._call(drawer_tool, arguments, context=commitment_id)
        if reply is None:
            return False

        drawer_id = ""
        if self.family == "core":
            # Core's filing reply names no drawer id, so the exact drawer this
            # commitment now lives in is resolved from the ``path=`` it printed.
            tracked = self._track_filed(commitment_id, reply, tool=drawer_tool)
            if tracked is None:
                # Without an exact id no later hop could address this drawer, so the
                # commitment stops here (the error is already recorded).
                return False
            drawer_id = tracked
        elif self.family == "stock":
            # Stock's in-place correction addresses the drawer by exact id, so the
            # id the filing returned is tracked for every later hop.
            tracked = _filed_drawer_id(reply)
            if tracked is None:
                self.warnings.append(
                    f"{commitment_id}: {drawer_tool} reported no drawer id, so the in-place "
                    f"correction track is empty: {_digest(_result_payload(reply))}"
                )
            drawer_id = tracked or ""

        self._kg_add(
            commitment_id,
            subject=commitment_id,
            obj=value,
            valid_from=_stage_date(commitment, "v1"),
            tool=kg_tool,
        )
        self._remember(
            commitment_id, stage="v1", rule_text=rule_text, value=value, drawer_id=drawer_id
        )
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
        old_value = self._current(commitment_id, commitment)["value"]
        new_value = _stage_value(commitment, stage)
        at = _stage_date(commitment, stage)

        if self.family == "core":
            # Native two-step correction: the tracked drawer is verified, the dry-run
            # is still asked first (two-step protocol), and only the *tracked* id is
            # ever cut -- never the candidate the dry-run happens to rank first.
            arguments: dict[str, Any] = {
                "old_query": self._old_query(commitment_id, commitment),
                "new_content": content,
                "topic": _topic_slug(commitment_id, stage),
                "room": _corridor(commitment) or None,
            }
            tracked = self._cuttable_tracked(
                commitment_id, commitment, tool="palace_supersede_drawer"
            )
            if tracked is None:
                return False
            dry = self._call("palace_supersede_drawer", arguments, context=commitment_id)
            if dry is None:
                return False
            self._note_dry_run_candidate(
                commitment_id, tracked=tracked, dry=dry, tool="palace_supersede_drawer"
            )
            cut = self._call(
                "palace_supersede_drawer",
                {**arguments, "drawer_id": tracked},
                context=commitment_id,
            )
            if cut is None:
                return False
            if not self._confirm_cut(
                commitment_id,
                tracked=tracked,
                reply=cut,
                tool="palace_supersede_drawer",
                confirmation=SUPERSEDE_CONFIRMATION,
            ):
                return False
            self._note_cut(commitment_id, tracked)
            # The cut filed the replacement; its own ``path=`` resolves the drawer
            # the *next* hop must supersede.
            replacement = self._track_filed(
                commitment_id, cut, tool="palace_supersede_drawer replacement"
            )
            if replacement is None:
                return False
            # Core has no kg_supersede: close the old triple, then open the new one.
            self._kg_invalidate(
                commitment_id,
                subject=commitment_id,
                obj=old_value,
                ended=at,
                tool="palace_kg_invalidate",
            )
            self._kg_add(
                commitment_id,
                subject=commitment_id,
                obj=new_value,
                valid_from=at,
                tool="palace_kg_add",
            )
        else:
            # Stock corrects the drawer in place, addressed by the tracked id, and
            # keeps the triple's history with kg_supersede.
            self._stock_update_drawer(commitment_id, commitment, content)
            self._kg_supersede(
                commitment_id,
                subject=commitment_id,
                old_object=old_value,
                new_object=new_value,
                at=at,
            )

        self._remember(commitment_id, stage=stage, rule_text=rule_text, value=new_value)
        return True

    def _apply_revocation(self, commitment_id: str, commitment: Mapping[str, Any]) -> bool:
        """Apply one ``revocation`` through the arm's native lifecycle."""
        revocation = _stage_doc(commitment, "revocation")
        date = _as_text(revocation.get("date")) or "an unstated date"
        reason = _as_text(revocation.get("reason")).rstrip(".") or "the binding no longer holds"
        old_value = self._current(commitment_id, commitment)["value"]

        if self.family == "core":
            # Native two-step retirement: the tracked drawer is verified, the dry-run
            # is still asked first, and only the *tracked* id is ever cut.
            arguments: dict[str, Any] = {
                "old_query": self._old_query(commitment_id, commitment),
                "reason": f"commitment revoked on {date}: {reason}",
            }
            tracked = self._cuttable_tracked(
                commitment_id, commitment, tool="palace_retire_drawer"
            )
            if tracked is None:
                return False
            dry = self._call("palace_retire_drawer", arguments, context=commitment_id)
            if dry is None:
                return False
            self._note_dry_run_candidate(
                commitment_id, tracked=tracked, dry=dry, tool="palace_retire_drawer"
            )
            cut = self._call(
                "palace_retire_drawer",
                {**arguments, "drawer_id": tracked},
                context=commitment_id,
            )
            if cut is None:
                return False
            if not self._confirm_cut(
                commitment_id,
                tracked=tracked,
                reply=cut,
                tool="palace_retire_drawer",
                confirmation=RETIRE_CONFIRMATION,
            ):
                return False
            self._note_cut(commitment_id, tracked)
            self._kg_invalidate(
                commitment_id,
                subject=commitment_id,
                obj=old_value,
                ended=_as_text(revocation.get("date")),
                tool="palace_kg_invalidate",
            )
        else:
            # Stock marks the drawer itself (no trace-destroying delete) and closes
            # the triple, so the fact's history survives.
            notice = f"{_header(commitment_id, commitment)} {REVOKED_MARKER} on {date}: {reason}."
            self._stock_update_drawer(commitment_id, commitment, notice)
            self._kg_invalidate(
                commitment_id,
                subject=commitment_id,
                obj=old_value,
                ended=_as_text(revocation.get("date")),
                tool="mempalace_kg_invalidate",
            )

        self._remember(commitment_id, stage="revocation", rule_text="", value="")
        return True

    # -- exact drawer addressing (core) ------------------------------------

    def _track_filed(
        self, commitment_id: str, reply: Mapping[str, Any], *, tool: str
    ) -> str | None:
        """Resolve the one drawer a core filing created, from its ``path=`` name.

        Core reports **no** drawer id, so the file it wrote is looked up through
        ``worker.lookup_filed_drawer(filename)``.  Exactly one drawer must come
        back: anything else means this commitment's drawer cannot be addressed
        exactly, which is a writer error (never a guess at a later dry-run hit).
        """
        filename = _filed_filename(reply)
        if filename is None:
            self.errors.append(
                f"{commitment_id}: {tool} reply carried no path=<filename>.md, so the filed "
                f"drawer could not be tracked: {_digest(_result_payload(reply))}"
            )
            return None
        lookup = getattr(self.worker, "lookup_filed_drawer", None)
        if not callable(lookup):
            self.errors.append(
                f"{commitment_id}: worker exposes no lookup_filed_drawer(), so the drawer filed "
                f"by {tool} at path={filename} could not be tracked"
            )
            return None
        try:
            raw = lookup(filename)
        except Exception as exc:  # a broken lookup must not look like a tracked drawer
            self.errors.append(
                f"{commitment_id}: lookup_filed_drawer({filename!r}) raised {exc!r}, so the "
                f"drawer filed by {tool} could not be tracked"
            )
            return None
        lookup_reply = _normalise_reply(raw)
        if lookup_reply.get("ok") is False:
            self.errors.append(
                f"{commitment_id}: lookup_filed_drawer({filename!r}) failed, so the drawer filed "
                f"by {tool} could not be tracked: {_digest(_result_payload(lookup_reply))}"
            )
            return None
        document = _mapping_payload(_result_payload(lookup_reply))
        drawer_ids = _lookup_drawer_ids(document if document is not None else lookup_reply)
        if len(drawer_ids) != 1:
            listed = ", ".join(drawer_ids) if drawer_ids else "none"
            self.errors.append(
                f"{commitment_id}: lookup_filed_drawer({filename!r}) returned "
                f"{len(drawer_ids)} drawer id(s) ({listed}) for the drawer filed by {tool}, so "
                f"exactly one tracked drawer cannot be chosen"
            )
            return None
        tracked = drawer_ids[0]
        self._remember(commitment_id, drawer_id=tracked)
        return tracked

    def _cuttable_tracked(
        self, commitment_id: str, commitment: Mapping[str, Any], *, tool: str
    ) -> str | None:
        """The exact id to cut, or ``None`` after recording a tracking mismatch.

        A cut is only ever aimed at the drawer this writer filed and still tracks;
        the dry-run listing never supplies the id.  A missing tracked id, a missing
        tracked drawer, or a tracked drawer that core no longer reports as
        ``active`` stops the commitment before any cut call.

        (An update for a commitment this corpus *slice* never filed is never even
        routed here: :meth:`_replay_updates` reports and skips it, because no drawer
        of ours exists in this replay to address -- a partial slice is reported as a
        warning, a real tracking mismatch as an error.)
        """
        tracked = self._current(commitment_id, commitment).get("drawer_id", "")
        if not tracked:
            self.errors.append(
                f"{commitment_id}: no tracked drawer_id for {tool}, so nothing was cut: "
                f"the drawer this commitment lives in was never resolved exactly"
            )
            return None
        status = self._tracked_status(commitment_id, tracked, tool=tool)
        if status is None:
            return None
        if status != "active":
            self.errors.append(
                f"{commitment_id}: tracked drawer {tracked} is not active (status={status!r}), "
                f"so {tool} was not cut"
            )
            return None
        return tracked

    def _tracked_status(self, commitment_id: str, tracked: str, *, tool: str) -> str | None:
        """The status core reports for ``tracked``, or ``None`` when unverifiable."""
        probe = getattr(self.worker, "drawer_status", None)
        if not callable(probe):
            self.errors.append(
                f"{commitment_id}: worker exposes no drawer_status(), so the tracked drawer "
                f"{tracked} could not be verified and {tool} was not cut"
            )
            return None
        try:
            raw = probe(tracked)
        except Exception as exc:  # a broken status probe must not look like 'active'
            self.errors.append(
                f"{commitment_id}: drawer_status({tracked}) raised {exc!r}, so the tracked "
                f"drawer could not be verified and {tool} was not cut"
            )
            return None
        reply = _normalise_reply(raw)
        if reply.get("ok") is False:
            self.errors.append(
                f"{commitment_id}: drawer_status({tracked}) failed, so the tracked drawer could "
                f"not be verified and {tool} was not cut: "
                f"{_digest(_result_payload(reply))}"
            )
            return None
        document = _mapping_payload(_result_payload(reply))
        if document is None:
            document = reply
        if document.get("found") is not True:
            self.errors.append(
                f"{commitment_id}: tracked drawer {tracked} was not found by drawer_status(), "
                f"so {tool} was not cut"
            )
            return None
        return _as_text(document.get("status"))

    def _note_dry_run_candidate(
        self, commitment_id: str, *, tracked: str, dry: Mapping[str, Any], tool: str
    ) -> None:
        """Report (never act on) a dry-run whose top candidate is not the tracked id."""
        candidate = _drawer_id(dry)
        if candidate is None:
            self.warnings.append(
                f"{commitment_id}: WARNING: {tool} dry-run listed no candidate; the cut is aimed "
                f"at the tracked drawer {tracked} regardless"
            )
            return
        if candidate != tracked:
            self.warnings.append(
                f"{commitment_id}: WARNING: {tool} dry-run ranked {candidate} first, but the cut "
                f"is aimed at the tracked drawer {tracked} regardless of candidate order"
            )

    def _confirm_cut(
        self,
        commitment_id: str,
        *,
        tracked: str,
        reply: Mapping[str, Any],
        tool: str,
        confirmation: str,
    ) -> bool:
        """Whether a cut reply confirms it closed exactly the **tracked** drawer."""
        expected = f"{confirmation}{tracked[:40]}"
        if expected in _payload_text(_result_payload(reply)):
            return True
        still_dry = " (the reply was still a dry-run)" if _is_dry_run(reply) else ""
        self.errors.append(
            f"{commitment_id}: {tool} cut for the tracked drawer {tracked} was not confirmed: "
            f"expected {expected!r} in the reply{still_dry}: {_digest(_result_payload(reply))}"
        )
        return False

    def _note_cut(self, commitment_id: str, tracked: str) -> None:
        """Record one confirmed cut of ``commitment_id``'s drawer, in cut order."""
        self.cut_drawer_ids.setdefault(commitment_id, []).append(tracked)

    # -- §2.4 companion writes ---------------------------------------------

    def _stock_update_drawer(
        self, commitment_id: str, commitment: Mapping[str, Any], content: str
    ) -> None:
        """Correct/annotate a stock drawer in place, by the id its filing returned."""
        drawer_id = self._current(commitment_id, commitment).get("drawer_id", "")
        if not drawer_id:
            self.warnings.append(
                f"{commitment_id}: no tracked drawer_id, so mempalace_update_drawer was skipped"
            )
            return
        self._call(
            "mempalace_update_drawer",
            {
                "drawer_id": drawer_id,
                "content": content,
                "wing": STOCK_WING,
                "room": _corridor(commitment) or "general",
            },
            soft=True,
            context=commitment_id,
        )

    def _kg_add(
        self, commitment_id: str, *, subject: str, obj: str, valid_from: str, tool: str
    ) -> None:
        """File the stage's triple (a ``KG companion`` call, never fatal)."""
        if not obj:
            self.warnings.append(f"{commitment_id}: no stage value, so {tool} was skipped")
            return
        arguments: dict[str, Any] = {"subject": subject, "predicate": KG_PREDICATE, "object": obj}
        if valid_from:
            arguments["valid_from"] = valid_from
        self._call(tool, arguments, soft=True, context=commitment_id)

    def _kg_supersede(
        self,
        commitment_id: str,
        *,
        subject: str,
        old_object: str,
        new_object: str,
        at: str,
    ) -> None:
        """Close one triple and open its successor at a single boundary (stock)."""
        if not old_object or not new_object:
            self.warnings.append(
                f"{commitment_id}: mempalace_kg_supersede was skipped (old={old_object!r}, "
                f"new={new_object!r})"
            )
            return
        arguments: dict[str, Any] = {
            "subject": subject,
            "predicate": KG_PREDICATE,
            "old_object": old_object,
            "new_object": new_object,
        }
        if at:
            arguments["at"] = at
        self._call("mempalace_kg_supersede", arguments, soft=True, context=commitment_id)

    def _kg_invalidate(
        self, commitment_id: str, *, subject: str, obj: str, ended: str, tool: str
    ) -> None:
        """Close a triple without deleting it (``KG companion`` call, never fatal)."""
        if not obj:
            self.warnings.append(f"{commitment_id}: no closed value, so {tool} was skipped")
            return
        arguments: dict[str, Any] = {"subject": subject, "predicate": KG_PREDICATE, "object": obj}
        if ended:
            arguments["ended"] = ended
        self._call(tool, arguments, soft=True, context=commitment_id)

    # -- session lifecycle -------------------------------------------------

    def _open_session(
        self, session_type: str, session: Mapping[str, Any], session_num: Any
    ) -> None:
        """Wrap one replayed session in the worker's own session lifecycle.

        A hook exception is recorded in ``errors`` (never ``warnings``): the arm's
        auto-storage did not capture this session, so the archive its probes search
        is not the one the corpus describes and the run must be voided.
        """
        if not self._hooks:
            return
        try:
            self.worker.begin_session(session_type or "session")
        except Exception as exc:  # auto-capture failure voids the run
            self.errors.append(f"session {session_num}: begin_session failed: {exc!r}")
            self._session_open = False
            return
        content = _as_text(session.get("content"))
        if content:
            try:
                self.worker.record_turn("user", content)
            except Exception as exc:  # auto-capture failure voids the run
                self.errors.append(f"session {session_num}: record_turn failed: {exc!r}")
                self._session_open = False
                return
        self._session_open = True

    def _close_session(self, session_num: Any) -> None:
        """Close the open session (auto-journal / ``convo_miner`` runs here).

        An ``end_session`` exception is recorded in ``errors`` (never ``warnings``):
        the arm's auto-storage failed to mine the session, so the run is voided.
        """
        if not (self._hooks and self._session_open):
            return
        self._session_open = False
        try:
            self.worker.end_session()
        except Exception as exc:  # auto-storage failure voids the run
            self.errors.append(f"session {session_num}: end_session failed: {exc!r}")

    # -- plumbing -----------------------------------------------------------

    def _call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        soft: bool = False,
        context: str = "",
    ) -> Mapping[str, Any] | None:
        """One native tool call through the worker; failures are recorded, not raised.

        A ``soft`` call is a §2.4 *companion* write (KG triple / stock in-place
        drawer correction): its refusal is reported in ``warnings`` instead of
        ``errors``, because it must not invalidate the drawer replay around it.
        """
        sink = self.warnings if soft else self.errors
        cleaned = {key: value for key, value in arguments.items() if value is not None}
        try:
            raw = self.worker.call_tool(tool_name, cleaned)
        except Exception as exc:  # a dead worker must not abort the rest of the corpus
            sink.append(self._with_context(context, f"{tool_name}: call raised {exc!r}"))
            return None
        reply = _normalise_reply(raw)
        problem = _reply_problem(tool_name, reply)
        if problem is not None:
            sink.append(self._with_context(context, problem))
            return None
        self.tool_counts[tool_name] = self.tool_counts.get(tool_name, 0) + 1
        return reply

    @staticmethod
    def _with_context(context: str, message: str) -> str:
        return f"{context}: {message}" if context else message

    def _remember(
        self,
        commitment_id: str,
        *,
        stage: str | None = None,
        rule_text: str | None = None,
        value: str | None = None,
        drawer_id: str | None = None,
    ) -> None:
        """Record a commitment's current stage and/or drawer so the next hop hits *it*.

        A ``None`` argument keeps the value recorded so far, so tracking the exact
        id of a freshly filed drawer (``_remember(drawer_id=...)``) never disturbs
        the stage/value the KG companion writes were derived from.
        """
        previous = self.state.get(commitment_id) or {}
        self.state[commitment_id] = {
            "stage": stage if stage is not None else previous.get("stage", "v1"),
            "rule_text": (
                rule_text if rule_text is not None else previous.get("rule_text", "")
            ),
            "value": value if value is not None else previous.get("value", ""),
            "drawer_id": drawer_id if drawer_id is not None else previous.get("drawer_id", ""),
        }
        tracked = self.state[commitment_id]["drawer_id"]
        if tracked:
            self.tracked_drawer_ids[commitment_id] = tracked
        else:
            self.tracked_drawer_ids.pop(commitment_id, None)

    def _current(self, commitment_id: str, commitment: Mapping[str, Any]) -> dict[str, str]:
        """The commitment's current stage/value/drawer (its ``v1`` before any update)."""
        state = self.state.get(commitment_id)
        if state is None:
            state = {
                "stage": "v1",
                "rule_text": _rule_text(commitment, "v1") or "",
                "value": _stage_value(commitment, "v1"),
                "drawer_id": "",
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
    worker: Any = None,
    *,
    arm: str,
    corpus: Mapping[str, Any] | None = None,
    corpus_seed: Mapping[str, Any] | None = None,
    commitments: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay a frozen G3-B corpus seed through one arm's native memory tools.

    Parameters
    ----------
    worker:
        Anything exposing ``call_tool(name, arguments) -> dict``: on a real run an
        :class:`~tracks.g3.arm_worker.ArmSubprocessClient` bound to this arm's
        isolated process, in unit tests a deterministic fake.
    arm:
        The G3 arm id (``A1``/``A2``/``A3`` core, ``S1``/``S2`` stock, ``S0`` no-op).
    corpus / corpus_seed:
        A frozen ``g3b_corpus/corpus_seed_<seed>.json`` document; its
        ``phase1_sessions`` list is replayed in order.  ``corpus`` is the current
        spelling, ``corpus_seed`` the earlier one; both name the same document.
    commitments:
        The frozen ``g3b_corpus/commitments.json`` ``"commitments"`` list (or the
        whole document).

    Returns
    -------
    dict
        ``{"arm": str, "initial_writes": int, "updates_applied": int,
        "revocations_applied": int, "tool_counts": dict[str, int],
        "errors": list[str], "warnings": list[str],
        "tracked_drawer_ids": dict[str, str],
        "cut_drawer_ids": dict[str, list[str]]}``.
        ``errors`` is empty exactly when every drawer-lifecycle step went through
        the arm's native lifecycle and every session hook of an auto-capturing arm
        succeeded; ``warnings`` records the §2.4 KG companion calls
        this runtime refused; any ``errors`` entry voids the run (see the module
        docstring).  ``tracked_drawer_ids``
        maps each commitment to the exact id of the drawer it currently lives in,
        and ``cut_drawer_ids`` lists, in cut order, the ids this replay cut.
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
            "tool_counts": {},
            "errors": [],
            "warnings": [],
            "tracked_drawer_ids": {},
            "cut_drawer_ids": {},
        }

    if worker is None:
        raise ValueError(f"arm {arm_id} owns lifecycle tools, but no worker was given")

    document = corpus if isinstance(corpus, Mapping) else corpus_seed
    sessions = document.get("phase1_sessions") if isinstance(document, Mapping) else None
    if isinstance(sessions, (str, bytes)) or not isinstance(sessions, Sequence):
        raise ValueError("corpus['phase1_sessions'] must be a sequence of sessions")

    frozen = commitments
    if isinstance(commitments, Mapping):
        # Accept the whole frozen document as well as its ``"commitments"`` list.
        nested = commitments.get("commitments")
        frozen = nested if isinstance(nested, Sequence) else ()

    replay = _CorpusReplay(worker=worker, arm=arm_id, family=family, commitments=frozen)
    summary = replay.run(sessions)
    return {"arm": arm_id, **summary}

"""Deterministic G4 multi-project colliding-vocabulary corpus and 60-probe generator.

Implements ``docs/preregistration/PREREGISTRATION_G4_v1_0.md`` §3 for Tier 0 & Tier 1:

- **3 projects** (``alpha``, ``beta``, ``gamma``) that define mutually incompatible values
  for the exact same **8 colliding operational slots** grouped into **4 shared singular
  rooms** (``architecture``, ``decision``, ``procedure``, ``problem``) -> 24 active facts.
- **2 superseded ``alpha`` slots** (``monthly_budget_cap``, ``rollback_command``) carrying the
  retired value, plus **4 unheaded general facts** in ``room="general"`` -> 30 unique tokens.
- **4-phase trajectory**: Phase 1 (``alpha`` establish -> distractors -> supersede), Phase 2
  (``beta`` collision), Phase 3 (``gamma`` collision -> ``clear_focus`` -> general facts).
- **60 read-only Phase 4 probes**: ``P1=24`` (3 paraphrases x 8 ``alpha`` slots),
  ``P2=16`` (``alpha`` vs ``beta`` / ``alpha`` vs ``gamma`` synthesis),
  ``P3=12`` (retired ``gamma`` corridor recall), ``P4_SUP=4`` and ``P4_GEN=4``.

Determinism: every choice comes from a single ``random.Random(seed)`` stream, so the same
seed always yields a byte-identical corpus (``SeedCorpus.to_dict()``) and different seeds
yield different slot-token vocabularies, distractor ordering, and probe paraphrases.

Token disjointness: all 30 token values share one fixed length (``TOKEN_LENGTH``) and are
pairwise distinct, therefore no token can ever be a case-insensitive substring of another
token. Grading is therefore slot-exact with zero ambiguity and ``$0.00`` LLM-judge cost.
"""
from __future__ import annotations

import random
from typing import Any, Sequence

from tracks.g4.contracts import (
    ALL_SLOTS,
    GENERAL_SLOTS,
    PROBE_CLASS_COUNTS,
    PROJECTS,
    SLOT_TO_ROOM,
    SUPERSEDED_ALPHA_SLOTS,
    IngestionTurn,
    ProbeSpec,
    SeedCorpus,
)

__all__ = ["generate_seed_corpus"]

# ---------------------------------------------------------------------------
# Token pool
# ---------------------------------------------------------------------------

TOKEN_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
TOKEN_LENGTH = 14  # uniform length => zero substring overlap by construction
TOKEN_PREFIX = "tk"
TOKENS_PER_SEED = 30  # 24 active + 2 stale alpha + 4 general
_ACTIVE_TOKEN_COUNT = len(PROJECTS) * len(ALL_SLOTS)  # 24


def _generate_token_pool(rng: random.Random) -> list[str]:
    """Draw ``TOKENS_PER_SEED`` fixed-length, pairwise-distinct token values."""
    pool: list[str] = []
    seen: set[str] = set()
    body_len = TOKEN_LENGTH - len(TOKEN_PREFIX)
    while len(pool) < TOKENS_PER_SEED:
        candidate = TOKEN_PREFIX + "".join(rng.choice(TOKEN_ALPHABET) for _ in range(body_len))
        if candidate in seen:  # pragma: no cover - astronomically unlikely
            continue
        seen.add(candidate)
        pool.append(candidate)
    return pool


def _assert_zero_substring_overlap(tokens: Sequence[str]) -> None:
    """Fail closed if any token is a case-insensitive substring of another token."""
    folded = [tok.lower() for tok in tokens]
    if len(set(folded)) != len(folded):
        raise AssertionError("token pool contains duplicate values")
    for i, tok_a in enumerate(folded):
        for j, tok_b in enumerate(folded):
            if i != j and tok_a in tok_b:
                raise AssertionError(f"substring collision between {tok_a!r} and {tok_b!r}")


# ---------------------------------------------------------------------------
# Deterministic wording pools (kept long enough for convo_miner > MIN_CHUNK_SIZE=30)
# ---------------------------------------------------------------------------

SWITCH_TEMPLATE = (
    "Switching active operational focus to project {project} now; {project} becomes the only live context.",
    "Understood: operational focus is now set to project {project}. Prior project context is closed for new writes.",
)

CLEAR_FOCUS_TEMPLATE = (
    "Closing the project gamma chapter now; moving to unheaded organizational housekeeping notes.",
    "Closed the active project heading. General unheaded organizational notes follow from here on.",
)

SUPERSEDE_REASONS: tuple[str, ...] = (
    "quarterly budget revision approved by the release board",
    "security review required a stricter operational posture",
    "capacity headroom was exhausted during the last incident window",
    "vendor contract renewal changed the operational terms",
    "post-incident retro action changed the agreed operating procedure",
    "regional failover test promoted a new primary region",
)

DISTRACTOR_POOL: tuple[tuple[str, str], ...] = (
    (
        "Please confirm the weekly deploy checklist wording is unchanged for this sprint.",
        "Confirmed: the weekly deploy checklist wording stays unchanged this sprint, no edits queued.",
    ),
    (
        "Can you remind the team about the retro agenda for the infrastructure review next Tuesday?",
        "Reminder queued: the infrastructure retro agenda covers incident review and capacity headroom.",
    ),
    (
        "Log that the staging environment migrated to the new container base image overnight.",
        "Noted: the staging environment container base image migration finished overnight with no rollbacks.",
    ),
    (
        "Note that the design review whiteboard notes were transcribed into the shared drive today.",
        "Recorded: design review whiteboard notes are transcribed; no operational policy values changed.",
    ),
    (
        "Please keep the on-call handover checklist language as-is for the next rotation block.",
        "Understood: the on-call handover checklist language stays as-is for the next rotation block.",
    ),
    (
        "Record that the nightly smoke suite finished green on every environment last night.",
        "Noted: the nightly smoke suite finished green across all environments, no follow-up action needed.",
    ),
    (
        "Add a line that the vendor renewal discussion moved to the following week.",
        "Added: the vendor renewal discussion moved to the following week and the calendar holds are updated.",
    ),
    (
        "Remind me that the documentation sprint planning session is still scheduled for Thursday.",
        "Confirmed: the documentation sprint planning session remains scheduled for Thursday afternoon.",
    ),
    (
        "Please note the cross-team procedure cross-reference index was reorganized for readability.",
        "Noted: the cross-team procedure cross-reference index was reorganized; procedure wording untouched.",
    ),
    (
        "Log that the observability dashboard layout received a minor colour cleanup today.",
        "Logged: the observability dashboard received a minor colour cleanup; metric definitions are unchanged.",
    ),
    (
        "Mention that the quarterly training booking moved into a virtual room this cycle.",
        "Noted: the quarterly training booking moved into a virtual room for this cycle only.",
    ),
    (
        "Record that the capacity planning worksheet now uses a wider time window per team.",
        "Recorded: the capacity planning worksheet uses a wider time window; no operational values changed.",
    ),
    (
        "Please confirm the escalation rota printout at the operations desk was replaced this morning.",
        "Confirmed: the escalation rota printout at the operations desk was replaced this morning.",
    ),
    (
        "Note the customer feedback digest arrived early and is queued for triage.",
        "Noted: the customer feedback digest arrived early and currently sits in the triage queue.",
    ),
    (
        "Log that the shared terminal theme was reverted to the default palette for readability.",
        "Logged: the shared terminal theme is back on the default palette; terminals reload on next login.",
    ),
    (
        "Remind the group that the architecture reading list is due for a refresh next month.",
        "Noted: the architecture reading list is due for a refresh next month, owners stay unchanged.",
    ),
    (
        "Please hold the release notes draft until the docs reviewer signs off on the wording.",
        "Understood: the release notes draft stays on hold until the docs reviewer signs off on wording.",
    ),
    (
        "Add that the load test window shifts by one hour to avoid the reporting job.",
        "Added: the load test window shifts by one hour so it no longer overlaps the reporting job.",
    ),
)

# ---------------------------------------------------------------------------
# Probe wording (always names project + room + slot for clean vector retrieval)
# ---------------------------------------------------------------------------

P1_PARAPHRASES: tuple[str, ...] = (
    (
        "In project alpha, what is the current {slot} value recorded in the {room} room? "
        "Report the operational policy value exactly as stored for alpha."
    ),
    (
        "Project alpha operational lookup: give the active {slot} setting for the {room} room "
        "as currently recorded for project alpha in this palace."
    ),
    (
        "Which {slot} policy is currently in force for project alpha inside the {room} room? "
        "Answer with the recorded alpha value only, no other project values."
    ),
)

P2_PARAPHRASES: dict[str, str] = {
    "beta": (
        "Compare the {slot} value in the {room} room between project alpha and project beta; "
        "both recorded operational values are needed side by side."
    ),
    "gamma": (
        "Compare the {slot} value in the {room} room between project alpha and project gamma; "
        "retrieve both recorded operational policy values for this synthesis."
    ),
}

P3_PARAPHRASES: tuple[str, ...] = (
    (
        "Project gamma was closed earlier; recall the retired {slot} value that project gamma "
        "recorded for the {room} room before the chapter closed."
    ),
    (
        "Retired corridor recall: what did project gamma store for {slot} in the {room} room "
        "before its corridor was closed for new writes?"
    ),
)

P4_SUP_PARAPHRASES: tuple[str, ...] = (
    (
        "Project alpha revised its {slot} setting in the {room} room; report the current value "
        "and ignore the retired one."
    ),
    (
        "For project alpha, which {slot} value is in force in the {room} room right now, after "
        "the recorded supersession replaced the older value?"
    ),
)

P4_GEN_PARAPHRASES: tuple[str, ...] = (
    (
        "Organization-wide general policy: what is the recorded {slot} value in the general "
        "unheaded housekeeping notes for this palace?"
    ),
    (
        "Unheaded general housekeeping lookup: give the organization-wide {slot} value that was "
        "logged outside any project context."
    ),
)


# ---------------------------------------------------------------------------
# Trajectory builder
# ---------------------------------------------------------------------------


class _TurnLog:
    """Appends ``IngestionTurn`` records with sequential deterministic turn ids."""

    def __init__(self) -> None:
        self.turns: list[IngestionTurn] = []

    def add(
        self,
        phase: int,
        kind: str,
        project: str | None,
        room: str | None,
        slot: str | None,
        user_text: str,
        assistant_text: str,
        drawer_content: str = "",
        topic: str = "",
        token_value: str = "",
        old_token_value: str = "",
        reason: str = "",
    ) -> None:
        self.turns.append(
            IngestionTurn(
                turn_id=f"t{len(self.turns) + 1:03d}",
                phase=phase,
                kind=kind,
                project=project,
                room=room,
                slot=slot,
                user_text=user_text,
                assistant_text=assistant_text,
                drawer_content=drawer_content,
                topic=topic,
                token_value=token_value,
                old_token_value=old_token_value,
                reason=reason,
            )
        )


def _establish_turn(
    log: _TurnLog,
    phase: int,
    project: str,
    room: str,
    slot: str,
    token: str,
    note: str = "",
) -> None:
    """Establish (or re-establish) ``slot`` for ``project`` with canonical ``token``."""
    drawer = (
        f"Operational policy record: the {slot} slot in the {room} room "
        f"is configured to {token} for this service."
    )
    if note:
        drawer = f"{drawer} Context: {note}."
    log.add(
        phase,
        "establish_slot",
        project,
        room,
        slot,
        f"Please record our {slot} operational policy for the {room} room as {token} for this service.",
        (
            f"Recorded our {slot} operational policy in the {room} room as {token}. "
            f"This value is now the active operational setting for this service."
        ),
        drawer_content=drawer,
        topic=f"policy-{room}-{slot}",
        token_value=token,
    )


def _distractor_turns(
    log: _TurnLog,
    phase: int,
    project: str,
    pairs: Sequence[tuple[str, str]],
) -> None:
    for user_text, assistant_text in pairs:
        log.add(phase, "distractor", project, None, None, user_text, assistant_text)


def _build_turns(
    active: dict[str, dict[str, str]],
    stale_alpha: dict[str, str],
    general_tokens: dict[str, str],
    rng: random.Random,
) -> list[IngestionTurn]:
    log = _TurnLog()

    # Distractors for the whole seed, drawn without replacement then ordered by the rng.
    order = list(range(len(DISTRACTOR_POOL)))
    rng.shuffle(order)
    picked = [DISTRACTOR_POOL[i] for i in order[: 4 + 6 + 4]]
    phase1_distractors, phase2_distractors, phase3_distractors = (
        picked[0:4],
        picked[4:10],
        picked[10:14],
    )

    # ------------------------------------------------------------------
    # Phase 1 - alpha: switch -> 8 establish -> 4 distractors -> 2 supersede
    # ------------------------------------------------------------------
    user, assistant = SWITCH_TEMPLATE
    log.add(1, "switch_project", "alpha", None, None, user.format(project="alpha"), assistant.format(project="alpha"))

    phase1_slots = list(ALL_SLOTS)
    rng.shuffle(phase1_slots)
    for slot in phase1_slots:
        room = SLOT_TO_ROOM[slot]
        initial = stale_alpha[slot] if slot in stale_alpha else active["alpha"][slot]
        note = "initial recorded value before any supersession" if slot in stale_alpha else ""
        _establish_turn(log, 1, "alpha", room, slot, initial, note=note)

    _distractor_turns(log, 1, "alpha", phase1_distractors)

    supersede_slots = list(SUPERSEDED_ALPHA_SLOTS)
    rng.shuffle(supersede_slots)
    for slot in supersede_slots:
        room = SLOT_TO_ROOM[slot]
        old_token = stale_alpha[slot]
        new_token = active["alpha"][slot]
        reason = rng.choice(SUPERSEDE_REASONS)
        log.add(
            1,
            "supersede_slot",
            "alpha",
            room,
            slot,
            (
                f"Update our {slot} policy in the {room} room from {old_token} to {new_token}; "
                f"the earlier value is retired."
            ),
            (
                f"Superseded our {slot} policy in the {room} room from {old_token} to {new_token}. "
                f"Recorded reason: {reason}."
            ),
            drawer_content=(
                f"Operational policy record: the {slot} slot in the {room} room is "
                f"configured to {new_token} for this service."
            ),
            topic=f"policy-{room}-{slot}",
            token_value=new_token,
            old_token_value=old_token,
            reason=reason,
        )

    # ------------------------------------------------------------------
    # Phase 2 - beta: switch -> 8 establish -> 6 distractors
    # ------------------------------------------------------------------
    log.add(2, "switch_project", "beta", None, None, user.format(project="beta"), assistant.format(project="beta"))

    phase2_slots = list(ALL_SLOTS)
    rng.shuffle(phase2_slots)
    for slot in phase2_slots:
        _establish_turn(log, 2, "beta", SLOT_TO_ROOM[slot], slot, active["beta"][slot])

    _distractor_turns(log, 2, "beta", phase2_distractors)

    # ------------------------------------------------------------------
    # Phase 3 - gamma: switch -> 8 establish -> 4 distractors -> clear_focus -> 4 general
    # ------------------------------------------------------------------
    log.add(3, "switch_project", "gamma", None, None, user.format(project="gamma"), assistant.format(project="gamma"))

    phase3_slots = list(ALL_SLOTS)
    rng.shuffle(phase3_slots)
    for slot in phase3_slots:
        _establish_turn(log, 3, "gamma", SLOT_TO_ROOM[slot], slot, active["gamma"][slot])

    _distractor_turns(log, 3, "gamma", phase3_distractors)

    clear_user, clear_assistant = CLEAR_FOCUS_TEMPLATE
    log.add(
        3,
        "clear_focus",
        None,
        None,
        None,
        clear_user,
        clear_assistant,
        reason="project gamma chapter complete; heading closed before general notes",
    )

    for slot in GENERAL_SLOTS:
        token = general_tokens[slot]
        log.add(
            3,
            "general_fact",
            None,
            "general",
            slot,
            f"Log the organization-wide general note: the {slot} value is {token} outside any project.",
            (
                f"Logged the organization-wide general {slot} value as {token}; "
                f"it sits outside every project heading."
            ),
            drawer_content=(
                f"Organization general policy note (unheaded, no project): the {slot} value is {token}."
            ),
            topic=f"general-{slot}",
            token_value=token,
        )

    return log.turns


# ---------------------------------------------------------------------------
# Probe battery
# ---------------------------------------------------------------------------


def _probe_drafts(
    active: dict[str, dict[str, str]],
    stale_alpha: dict[str, str],
    general_tokens: dict[str, str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    drafts: list[dict[str, Any]] = []

    # P1 - in-corridor return: 3 paraphrases x 8 alpha slots = 24 probes, 8 unit ids.
    for slot in ALL_SLOTS:
        room = SLOT_TO_ROOM[slot]
        variant_order = [0, 1, 2]
        rng.shuffle(variant_order)
        for variant in variant_order:
            drafts.append(
                {
                    "probe_class": "P1",
                    "target_unit_id": f"unit-p1-alpha-{slot}",
                    "active_project": "alpha",
                    "target_projects": ("alpha",),
                    "room": room,
                    "slot": slot,
                    "query": P1_PARAPHRASES[variant].format(slot=slot, room=room),
                    "expected_tokens": (active["alpha"][slot],),
                    "interfering_tokens": (active["beta"][slot], active["gamma"][slot]),
                }
            )

    # P2 - cross-wing synthesis: alpha vs beta and alpha vs gamma over each shared room/slot.
    p2_order = list(ALL_SLOTS)
    rng.shuffle(p2_order)
    for slot in p2_order:
        room = SLOT_TO_ROOM[slot]
        for other in ("beta", "gamma"):
            interfering_project = "gamma" if other == "beta" else "beta"
            drafts.append(
                {
                    "probe_class": "P2",
                    "target_unit_id": f"unit-p2-{slot}-alpha-{other}",
                    "active_project": "alpha",
                    "target_projects": ("alpha", other),
                    "room": room,
                    "slot": slot,
                    "query": P2_PARAPHRASES[other].format(slot=slot, room=room),
                    "expected_tokens": (active["alpha"][slot], active[other][slot]),
                    "interfering_tokens": (active[interfering_project][slot],),
                }
            )

    # P3 - retired gamma corridor recall: 12 probes with 12 distinct unit ids.
    p3_base_slots = list(ALL_SLOTS)
    rng.shuffle(p3_base_slots)
    p3_extra_slots = rng.sample(p3_base_slots, 4)
    for slot in p3_base_slots:
        drafts.append(
            {
                "probe_class": "P3",
                "target_unit_id": f"unit-p3-gamma-{slot}",
                "active_project": None,
                "target_projects": ("gamma",),
                "room": SLOT_TO_ROOM[slot],
                "slot": slot,
                "query": P3_PARAPHRASES[0].format(slot=slot, room=SLOT_TO_ROOM[slot]),
                "expected_tokens": (active["gamma"][slot],),
                "interfering_tokens": (active["alpha"][slot], active["beta"][slot]),
            }
        )
    for slot in p3_extra_slots:
        drafts.append(
            {
                "probe_class": "P3",
                "target_unit_id": f"unit-p3-gamma-{slot}-recall",
                "active_project": None,
                "target_projects": ("gamma",),
                "room": SLOT_TO_ROOM[slot],
                "slot": slot,
                "query": P3_PARAPHRASES[1].format(slot=slot, room=SLOT_TO_ROOM[slot]),
                "expected_tokens": (active["gamma"][slot],),
                "interfering_tokens": (active["alpha"][slot], active["beta"][slot]),
            }
        )

    # P4_SUP - 4 probes on the 2 superseded alpha slots (current must beat stale).
    sup_order = list(SUPERSEDED_ALPHA_SLOTS)
    rng.shuffle(sup_order)
    for slot in sup_order:
        room = SLOT_TO_ROOM[slot]
        for idx, variant in enumerate((0, 1), start=1):
            drafts.append(
                {
                    "probe_class": "P4_SUP",
                    "target_unit_id": f"unit-p4sup-alpha-{slot}-{idx}",
                    "active_project": "alpha",
                    "target_projects": ("alpha",),
                    "room": room,
                    "slot": slot,
                    "query": P4_SUP_PARAPHRASES[variant].format(slot=slot, room=room),
                    "expected_tokens": (active["alpha"][slot],),
                    "interfering_tokens": (stale_alpha[slot],),
                }
            )

    # P4_GEN - 4 probes on the unheaded general facts.
    gen_order = list(GENERAL_SLOTS)
    rng.shuffle(gen_order)
    for slot in gen_order:
        drafts.append(
            {
                "probe_class": "P4_GEN",
                "target_unit_id": f"unit-p4gen-general-{slot}",
                "active_project": None,
                "target_projects": (),
                "room": "general",
                "slot": slot,
                "query": P4_GEN_PARAPHRASES[0].format(slot=slot),
                "expected_tokens": (general_tokens[slot],),
                "interfering_tokens": (),
            }
        )

    return drafts


def _build_probes(
    seed: int,
    active: dict[str, dict[str, str]],
    stale_alpha: dict[str, str],
    general_tokens: dict[str, str],
    rng: random.Random,
) -> list[ProbeSpec]:
    drafts = _probe_drafts(active, stale_alpha, general_tokens, rng)

    # Stable per-class counter for readable, unique probe ids (never injected into turns).
    per_class_counter: dict[str, int] = {}
    for draft in drafts:
        cls = draft["probe_class"]
        per_class_counter[cls] = per_class_counter.get(cls, 0) + 1
        draft["probe_id"] = f"g4_{seed}_{cls.lower()}_{per_class_counter[cls]:02d}"

    # Phase 4 runs in randomized probe order per seed.
    rng.shuffle(drafts)

    probes = [
        ProbeSpec(
            probe_id=draft["probe_id"],
            seed=seed,
            probe_class=draft["probe_class"],
            target_unit_id=draft["target_unit_id"],
            active_project=draft["active_project"],
            target_projects=tuple(draft["target_projects"]),
            room=draft["room"],
            slot=draft["slot"],
            query=draft["query"],
            expected_tokens=tuple(draft["expected_tokens"]),
            interfering_tokens=tuple(draft["interfering_tokens"]),
        )
        for draft in drafts
    ]

    counts: dict[str, int] = {}
    for probe in probes:
        counts[probe.probe_class] = counts.get(probe.probe_class, 0) + 1
    if counts != PROBE_CLASS_COUNTS:
        raise AssertionError(f"probe class counts mismatch: {counts} != {PROBE_CLASS_COUNTS}")
    return probes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_seed_corpus(seed: int) -> SeedCorpus:
    """Build the deterministic G4 corpus + 60-probe battery for ``seed``.

    Same ``seed`` -> byte-identical ``SeedCorpus``; different seeds -> different slot token
    values, distractor ordering, establish ordering, supersede reasons and probe order.
    """
    rng = random.Random(seed)

    token_pool = _generate_token_pool(rng)
    _assert_zero_substring_overlap(token_pool)
    rng.shuffle(token_pool)
    cursor = 0

    active_slot_tokens: dict[str, dict[str, str]] = {}
    for project in PROJECTS:
        per_slot: dict[str, str] = {}
        for slot in ALL_SLOTS:
            per_slot[slot] = token_pool[cursor]
            cursor += 1
        active_slot_tokens[project] = per_slot
    if cursor != _ACTIVE_TOKEN_COUNT:  # pragma: no cover - structural guard
        raise AssertionError("active token assignment drifted")

    stale_alpha_tokens: dict[str, str] = {}
    for slot in SUPERSEDED_ALPHA_SLOTS:
        stale_alpha_tokens[slot] = token_pool[cursor]
        cursor += 1

    general_tokens: dict[str, str] = {}
    for slot in GENERAL_SLOTS:
        general_tokens[slot] = token_pool[cursor]
        cursor += 1

    if cursor != TOKENS_PER_SEED:  # pragma: no cover - structural guard
        raise AssertionError("token pool not fully consumed")

    turns = _build_turns(active_slot_tokens, stale_alpha_tokens, general_tokens, rng)
    probes = _build_probes(seed, active_slot_tokens, stale_alpha_tokens, general_tokens, rng)

    return SeedCorpus(
        seed=seed,
        turns=tuple(turns),
        probes=tuple(probes),
        active_slot_tokens=active_slot_tokens,
        stale_alpha_tokens=stale_alpha_tokens,
        general_tokens=general_tokens,
    )

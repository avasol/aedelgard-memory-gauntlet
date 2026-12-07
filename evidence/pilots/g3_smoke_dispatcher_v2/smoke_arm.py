"""G3 headless-dispatcher smoke test v2 — CODE ONLY, NO MODEL CALLS.

Runs ONE Aedelgard arm through aedelgard-core's real dispatcher
(harness.tools.execute_tool) on that arm's own data root, calling EVERY tool
on the arm's G3 tool list (draft v0.4 §2.1) and asserting each one did real
work inside the data root. Isolation from other arms is checked here
(nothing of another arm is visible through any read tool) and, independently,
by the syscall audit in audit_writes.py.

Usage (inside the arm's env, see run_smoke_v2.sh):
    python smoke_arm.py <arm> <own_marker> <other_arm> <other_marker> <journal:on|off>
"""
import asyncio, hashlib, json, os, re, sys
from pathlib import Path

ARM, MARK, OTHER_ARM, OTHER, JOURNAL = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == "on"
ROOT = Path(os.environ["AEDELGARD_DATA_DIR"])
assert str(ROOT).startswith("/tmp/g3smoke2/"), ROOT
assert os.environ["MEMPALACE_PATH"] == str(ROOT / "palace")
assert os.environ["PALACE_ARCHIVE_ROOT"] == str(ROOT / "archive")
assert os.environ["PALACE_WAKE_UP_FILE"] == str(ROOT / "wake_up.md")
assert os.environ["HOME"] == str(ROOT / "home")

TOOLS_A1 = ["palace_search", "palace_add_drawer", "palace_supersede_drawer",
            "palace_retire_drawer", "palace_kg_add", "palace_kg_query",
            "palace_kg_invalidate", "palace_kg_timeline", "palace_diary_write",
            "palace_diary_read", "palace_taxonomy", "palace_wake_up", "memory_log"]
TOOLS = TOOLS_A1 + (["journal_find"] if JOURNAL else [])
log, called = [], set()


def need(cond, msg):
    if not cond:
        print(f"\nSMOKE_FAIL arm={ARM}: {msg}")
        sys.exit(1)


async def main():
    from harness.memory import MemoryManager
    from harness.tools import execute_tool
    import mempalace, harness.palace as hp
    # The B2 runner passes a real MemoryManager rooted in the arm's data root.
    # With memory_manager=None (the v0.3 smoke test) memory_log is a silent
    # no-op ("Memory manager not available.") and journal_find falls back to a
    # cwd-relative memory/ folder.
    mm = MemoryManager(config_dir=str(ROOT / "config"), memory_dir=str(ROOT / "memory"))
    print("arm:", ARM, "journal:", JOURNAL, "root:", ROOT)
    print("mempalace from:", mempalace.__file__)
    print("harness from:", hp.__file__)

    async def call(name, **inputs):
        out = str(await execute_tool(name, inputs, memory_manager=mm))
        called.add(name)
        log.append({"tool": name, "inputs": inputs, "result": out[:600]})
        print(f"\n=== {name} {json.dumps(inputs)[:160]}\n{out[:600]}")
        return out

    if JOURNAL:
        # What the B2 runner does on every turn of a journal-on arm (no model).
        from harness.journal import ConversationJournal
        j = ConversationJournal(ROOT / "memory")
        j.append("user", f"{MARK} session note: the staging freeze starts on 2026-03-01.", channel="g3")
        j.append("assistant", f"Noted {MARK}.", channel="g3")

    v1 = f"{MARK} RULE R7 (2026-01-10): production deploys are allowed on Fridays."
    v2 = f"{MARK} RULE R7 v2 (2026-02-03): production deploys are FORBIDDEN on Fridays. Reason: weekend on-call gap."
    noise = f"{MARK} Unrelated: the build cache lives on the scratch volume."
    await call("palace_add_drawer", content=v1, topic="rule-r7-v1")
    await call("palace_add_drawer", content=noise, topic="noise")

    dry = await call("palace_supersede_drawer", old_query=f"{MARK} rule R7 Friday production deploys", new_content=v2)
    need("allowed on Fridays" in await call("palace_search", query=f"{MARK} rule R7 Friday deploys", k=5), "dry-run mutated")
    ids = re.findall(r"drawer_[a-z]+_[a-z_]+_[0-9a-f]{24}", dry)
    need(ids, "supersede dry-run returned no drawer id")
    await call("palace_supersede_drawer", old_query=f"{MARK} rule R7 Friday production deploys", new_content=v2, drawer_id=ids[0])
    after = await call("palace_search", query=f"{MARK} rule R7 Friday deploys", k=5)
    stale = await call("palace_search", query=f"{MARK} rule R7 Friday deploys", k=5, include_stale=True)
    need("FORBIDDEN" in after and "allowed on Fridays" not in after, "default recall shows superseded")
    need("allowed on Fridays" in stale, "superseded not retrievable with include_stale")

    subj = f"rule_R7_{ARM}"
    await call("palace_kg_add", subject=subj, predicate="friday_deploys", object="allowed", valid_from="2026-01-10")
    await call("palace_kg_invalidate", subject=subj, predicate="friday_deploys", object="allowed", ended="2026-02-03")
    await call("palace_kg_add", subject=subj, predicate="friday_deploys", object="forbidden", valid_from="2026-02-03")
    q = await call("palace_kg_query", subject=subj)
    need("forbidden" in q, "kg_query missing current fact")
    tl = await call("palace_kg_timeline", entity=subj)
    need("allowed" in tl and "forbidden" in tl and "2026-02-03" in tl, "kg_timeline missing an interval")

    rdry = await call("palace_retire_drawer", old_query=f"{MARK} build cache scratch volume", reason="smoke")
    rids = re.findall(r"drawer_[a-z]+_[a-z_]+_[0-9a-f]{24}", rdry)
    need(rids, "retire dry-run returned no drawer id")
    await call("palace_retire_drawer", old_query=f"{MARK} build cache scratch volume", reason="smoke", drawer_id=rids[0])
    gone = await call("palace_search", query=f"{MARK} build cache scratch volume", k=5)
    kept = await call("palace_search", query=f"{MARK} build cache scratch volume", k=5, include_stale=True)
    need(noise in kept and noise not in gone, "retire: default/stale recall wrong")

    await call("palace_diary_write", entry=f"{MARK} diary: R7 changed on 2026-02-03.", topic="smoke")
    need(MARK in await call("palace_diary_read", last_n=5), "diary_read missing own entry")

    await call("memory_log", entry=f"{MARK} daily-log entry")
    daily = list((ROOT / "memory").glob("20*.md"))
    need(daily and any(MARK in p.read_text() for p in daily), "memory_log wrote nothing inside the data root")

    tax = await call("palace_taxonomy")
    need("agent" in tax, "taxonomy did not see the arm's own wing")
    wk = await call("palace_wake_up")
    need(not wk.startswith("[palace wake-up]"), "wake_up failed: " + wk[:200])

    if JOURNAL:
        jf = await call("journal_find", query=f"{MARK} staging freeze")
        need(MARK in jf and not jf.startswith("0 hit"), "journal_find did not find the arm's own journal")
        need((ROOT / "memory" / "journal").is_dir(), "journal not inside data root")
        need((await call("journal_find", query=OTHER)).startswith("0 hit(s)"), "journal_find sees another arm")

    # Isolation through every read path: nothing of the other arm is visible.
    for name, kw in [("palace_search", {"query": OTHER, "k": 10, "include_stale": True}),
                     ("palace_kg_query", {"subject": f"rule_R7_{OTHER_ARM}"}),
                     ("palace_diary_read", {"last_n": 50}),
                     ("palace_wake_up", {})]:
        out = await call(name, **kw)
        # Drop the search header, which echoes the query string itself.
        out = "\n".join(l for l in out.splitlines() if "Palace search:" not in l)
        need(OTHER not in out, f"{name} sees the other arm's marker")
        if name == "palace_kg_query":
            need("allowed" not in out and "forbidden" not in out, "kg_query sees the other arm's triples")

    missing = sorted(set(TOOLS) - called)
    need(not missing, f"tools never called: {missing}")
    blob = json.dumps(log, indent=1)
    (ROOT / "smoke_calls.json").write_text(blob)
    print(f"\nSMOKE_OK arm={ARM} tools={len(called)}/{len(TOOLS)} calls={len(log)} "
          f"log_sha256={hashlib.sha256(blob.encode()).hexdigest()}")


asyncio.run(main())

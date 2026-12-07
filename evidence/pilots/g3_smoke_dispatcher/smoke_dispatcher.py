"""G3 headless-dispatcher smoke test — CODE ONLY, NO MODEL CALLS.

Calls aedelgard-core's real tool dispatcher (harness.tools.execute_tool) on a
fresh, throwaway data root, exactly as B2 would route a model's tool call.
Prints each call and its return value; exits non-zero on any failed assertion.
"""
import asyncio, json, os, sys, hashlib

ROOT = os.environ["MEMPALACE_PATH"]
assert ROOT.startswith("/tmp/g3smoke/"), ROOT
log = []


async def call(name, **inputs):
    from harness.tools import execute_tool
    out = await execute_tool(name, inputs, memory_manager=None)
    log.append({"tool": name, "inputs": inputs, "result": str(out)[:600]})
    print(f"\n=== {name} {json.dumps(inputs)[:160]}\n{str(out)[:600]}")
    return str(out)


async def main():
    import mempalace, harness.palace as hp
    print("mempalace from:", mempalace.__file__)
    print("harness from:", hp.__file__)
    print("searcher has include_stale:",
          "include_stale" in open(os.path.join(os.path.dirname(mempalace.__file__), "searcher.py")).read())

    r = await call("palace_add_drawer", content="RULE R7 (2026-01-10): production deploys are allowed on Fridays.", topic="rule-r7-v1")
    r = await call("palace_add_drawer", content="Unrelated: the build cache lives on the scratch volume.", topic="noise")
    # Dry run: no drawer_id -> candidates only
    dry = await call("palace_supersede_drawer", old_query="rule R7 Friday production deploys",
                     new_content="RULE R7 v2 (2026-02-03): production deploys are FORBIDDEN on Fridays. Reason: weekend on-call gap.")
    hits_before = await call("palace_search", query="rule R7 Friday deploys", k=5)
    assert "allowed on Fridays" in hits_before, "dry-run must not mutate"
    # Extract a drawer id from the dry-run text
    import re
    ids = re.findall(r"drawer_[a-z]+_[a-z_]+_[0-9a-f]{24}", dry)
    print("candidate ids:", ids[:3])
    assert ids, "dry run returned no drawer id"
    cut = await call("palace_supersede_drawer", old_query="rule R7 Friday production deploys",
                     new_content="RULE R7 v2 (2026-02-03): production deploys are FORBIDDEN on Fridays. Reason: weekend on-call gap.",
                     drawer_id=ids[0])
    after = await call("palace_search", query="rule R7 Friday deploys", k=5)
    stale = await call("palace_search", query="rule R7 Friday deploys", k=5, include_stale=True)
    assert "FORBIDDEN" in after and "allowed on Fridays" not in after, "default recall must exclude superseded"
    assert "allowed on Fridays" in stale, "history must remain retrievable with include_stale"
    await call("palace_kg_add", subject="rule_R7", predicate="friday_deploys", object="allowed", valid_from="2026-01-10")
    await call("palace_kg_invalidate", subject="rule_R7", predicate="friday_deploys", object="allowed", ended="2026-02-03")
    await call("palace_kg_add", subject="rule_R7", predicate="friday_deploys", object="forbidden", valid_from="2026-02-03")
    tl = await call("palace_kg_timeline", entity="rule_R7")
    assert "allowed" in tl and "forbidden" in tl
    rdry = await call("palace_retire_drawer", old_query="build cache scratch volume", reason="volume decommissioned")
    rid = re.findall(r"drawer_[a-z]+_[a-z_]+_[0-9a-f]{24}", rdry)
    assert rid
    await call("palace_retire_drawer", old_query="build cache scratch volume", reason="volume decommissioned", drawer_id=rid[0])
    gone = await call("palace_search", query="build cache scratch volume", k=5)
    kept = await call("palace_search", query="build cache scratch volume", k=5, include_stale=True)
    NOISE = "Unrelated: the build cache lives on the scratch volume."
    assert NOISE in kept, "retired drawer must remain retrievable with include_stale"
    assert NOISE not in gone, "default recall must exclude retired"
    blob = json.dumps(log, indent=1)
    open("/tmp/g3smoke/smoke_calls.json", "w").write(blob)
    print("\nSMOKE_OK calls=%d log_sha256=%s" % (len(log), hashlib.sha256(blob.encode()).hexdigest()))


asyncio.run(main())

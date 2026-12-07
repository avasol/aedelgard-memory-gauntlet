"""G3 stock-arm smoke test v2 — CODE ONLY, NO MODEL CALLS.

Runs ONE stock arm (S1 or S2) on an UNTOUCHED mempalace==3.8.0 venv, calling
every stock tool on the arm's G3 list (draft v0.4 §2.1) through the shipped
mcp_server tool functions, on the arm's own data root. For S2 it also runs
stock's own automatic capture (convo_miner.mine_convos, default settings).
Stock's KG lives at ~/.mempalace/knowledge_graph.sqlite3 when no --palace flag
is given, so HOME must sit inside the arm's data root; the syscall audit
(audit_writes.py) checks that nothing leaves it.

Usage: python smoke_stock.py <arm> <own_marker> <other_arm> <other_marker> <autocapture:on|off>
"""
import hashlib, json, os, sys
from pathlib import Path

ARM, MARK, OTHER_ARM, OTHER, AUTO = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == "on"
sys.argv = sys.argv[:1]  # mcp_server parses argv at import: no --palace flag, as in the arm
ROOT = Path(os.environ["G3_DATA_ROOT"])
assert str(ROOT).startswith("/tmp/g3smoke2/"), ROOT
assert os.environ["MEMPALACE_PALACE_PATH"] == str(ROOT / "palace")
assert os.environ["HOME"] == str(ROOT / "home")

TOOLS = ["search", "add_drawer", "get_drawer", "list_drawers", "delete_drawer", "update_drawer",
         "kg_add", "kg_query", "kg_invalidate", "kg_supersede", "kg_timeline",
         "diary_write", "diary_read", "get_taxonomy", "status"]
log, called = [], set()


def need(cond, msg):
    if not cond:
        print(f"\nSMOKE_FAIL arm={ARM}: {msg}")
        sys.exit(1)


def main():
    import mempalace
    from mempalace import mcp_server as M
    print("arm:", ARM, "autocapture:", AUTO, "root:", ROOT)
    print("mempalace from:", mempalace.__file__, "version:", mempalace.__version__)
    print("kg path:", M._resolve_kg_path())
    need(M._resolve_kg_path().startswith(str(ROOT) + "/"), "stock KG resolves outside the data root")

    def call(name, **inputs):
        out = getattr(M, "tool_" + name)(**inputs)
        txt = json.dumps(out, default=str, ensure_ascii=False)
        called.add(name)
        log.append({"tool": "mempalace_" + name, "inputs": inputs, "result": txt[:600]})
        print(f"\n=== mempalace_{name} {json.dumps(inputs)[:160]}\n{txt[:600]}")
        return out, txt

    v1 = f"{MARK} RULE R7 (2026-01-10): production deploys are allowed on Fridays."
    v2 = f"{MARK} RULE R7 v2 (2026-02-03): production deploys are FORBIDDEN on Fridays. Reason: weekend on-call gap."
    noise = f"{MARK} Unrelated: the build cache lives on the scratch volume."
    a1, _ = call("add_drawer", wing="agent", room="general", content=v1)
    a2, _ = call("add_drawer", wing="agent", room="general", content=noise)
    id1, id2 = a1.get("drawer_id"), a2.get("drawer_id")
    need(id1 and id2, "add_drawer returned no drawer_id")
    _, s0 = call("search", query=f"{MARK} rule R7 Friday deploys", limit=5)
    need("allowed on Fridays" in s0, "search misses fresh drawer")

    call("update_drawer", drawer_id=id1, content=v2)
    _, s1 = call("search", query=f"{MARK} rule R7 Friday deploys", limit=5)
    need("FORBIDDEN" in s1 and "allowed on Fridays" not in s1, "update_drawer did not overwrite in place")
    _, g1 = call("get_drawer", drawer_id=id1)
    need("FORBIDDEN" in g1, "get_drawer does not show the updated text")

    ent = f"rule_R7_{ARM}"
    call("kg_add", subject=ent, predicate="friday_deploys", object="allowed", valid_from="2026-01-10")
    call("kg_supersede", subject=ent, predicate="friday_deploys", old_object="allowed", new_object="forbidden", at="2026-02-03")
    call("kg_add", subject=ent, predicate="freeze_window", object="march", valid_from="2026-01-10")
    call("kg_invalidate", subject=ent, predicate="freeze_window", object="march", ended="2026-02-20")
    _, q = call("kg_query", entity=ent)
    need("forbidden" in q, "kg_query missing current fact")
    _, tl = call("kg_timeline", entity=ent)
    need("allowed" in tl and "forbidden" in tl and "2026-02-03" in tl and "2026-02-20" in tl,
         "kg_timeline missing an interval")

    call("delete_drawer", drawer_id=id2)
    _, s2 = call("search", query=f"{MARK} build cache scratch volume", limit=5)
    need(noise not in s2, "delete_drawer left the drawer searchable")
    _, g2 = call("get_drawer", drawer_id=id2)
    need("not found" in g2.lower() or "error" in g2.lower(), "deleted drawer still fetchable")

    _, ld = call("list_drawers", wing="agent", limit=20)
    need(MARK in ld, "list_drawers misses own drawers")
    call("diary_write", agent_name="agent", entry=f"{MARK} diary: R7 changed on 2026-02-03.", topic="smoke")
    _, dr = call("diary_read", agent_name="agent", last_n=5)
    need(MARK in dr, "diary_read missing own entry")
    _, tx = call("get_taxonomy")
    need("agent" in tx, "taxonomy does not see own wing")
    call("status")

    if AUTO:
        # Stock's own automatic capture (S2), default settings, from inside the root.
        conv = ROOT / "convos"
        conv.mkdir()
        (conv / "session_01.md").write_text(
            f"> {MARK} the staging freeze starts on 2026-03-01.\nNoted, {MARK}.\n\n"
            f"> {MARK} who owns the release train?\nThe platform team owns it.\n")
        from mempalace.convo_miner import mine_convos
        mine_convos(str(conv), str(ROOT / "palace"))
        _, sm = call("search", query=f"{MARK} staging freeze", limit=5)
        need("2026-03-01" in sm, "auto-capture transcript not searchable")

    for name, kw in [("search", {"query": OTHER, "limit": 10}),
                     ("kg_query", {"entity": f"rule_R7_{OTHER_ARM}"}),
                     ("diary_read", {"agent_name": "agent", "last_n": 50}),
                     ("list_drawers", {"limit": 100})]:
        _, out = call(name, **kw)
        body = out.replace(json.dumps(OTHER), "")  # drop any query echo
        if name == "search":
            body = json.dumps({k: v for k, v in json.loads(out).items() if k != "query"})
        need(OTHER not in body, f"{name} sees the other arm's marker")
        if name == "kg_query":
            need("allowed" not in out and "forbidden" not in out, "kg_query sees the other arm's triples")

    missing = sorted(set(TOOLS) - called)
    need(not missing, f"tools never called: {missing}")
    blob = json.dumps(log, indent=1)
    (ROOT / "smoke_calls.json").write_text(blob)
    print(f"\nSMOKE_OK arm={ARM} tools={len(called)}/{len(TOOLS)} calls={len(log)} "
          f"log_sha256={hashlib.sha256(blob.encode()).hexdigest()}")


main()

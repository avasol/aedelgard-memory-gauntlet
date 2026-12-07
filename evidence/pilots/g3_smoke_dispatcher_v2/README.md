# G3 pilot — smoke test v2: per-arm data roots, every tool, syscall audit (code only, zero model calls)

**Purpose:** answer review item M1 on G3 draft v0.3. The v0.3 smoke test (`../g3_smoke_dispatcher/`, kept unchanged as the record) never set `AEDELGARD_DATA_DIR` and passed `memory_manager=None`. At the pinned core SHA that makes `memory_log` a silent no-op (`Memory manager not available.`) and makes `journal_find` resolve to a folder called `memory` relative to the working directory, which every arm and seed would have shared. v2 proves, for all four memory-bearing arm types, that every tool on the arm's list works and that nothing leaves the arm's own data root.

**No model was called.** The scripts play the part of the model by issuing fixed tool calls. Environment: `env -i`, no API key.

## Setup

- Core arms (`A1` journal off, `A2` journal on): `aedelgard-core` @ `51033683bd71a6e2ec313ede67ad325ca0ade552`, through the real dispatcher `harness.tools.execute_tool(name, inputs, memory_manager=MemoryManager(<root>/config, <root>/memory))`. Python 3.13.16 venv with `mempalace==3.8.0` and core's three overlay files physically copied in (SHA-256 printed at the top of `smoke_out.txt`; equal to core's `vendor/` copies).
- Stock arms (`S1`, `S2`): a **fresh, untouched** Python 3.13.16 venv built from the gauntlet's `requirements.lock` (`pip install --no-deps -r requirements.lock`), calling the shipped `mempalace.mcp_server` `tool_*` functions. `S2` also runs stock's own automatic capture, `mempalace.convo_miner.mine_convos(convo_dir, palace_path)` on default settings. Stock file hashes are printed at the top of `smoke_out.txt`.
- Each arm gets its own root `/tmp/g3smoke2/arm_<arm>/`. Core arms: `AEDELGARD_DATA_DIR`, `MEMPALACE_PATH`, `PALACE_ARCHIVE_ROOT`, `PALACE_WAKE_UP_FILE` all inside it. Stock arms: `MEMPALACE_PALACE_PATH` inside it. All arms: `HOME` and `TMPDIR` inside it. This matters for stock: with no `--palace` flag, stock's knowledge graph lives at `~/.mempalace/knowledge_graph.sqlite3`, so a shared `HOME` would share one KG across every stock arm and seed (the script prints the resolved KG path and asserts it is inside the root).
- The working directory is an empty **read-only** folder, so any relative-path write fails loudly.
- Embedding model: `all-MiniLM-L6-v2` (ChromaDB `ONNXMiniLM_L6_V2`, `MEMPALACE_EMBEDDING_MODEL=minilm`, `MEMPALACE_EMBEDDING_DEVICE=cpu`), one **read-only** copy shared by all arms, linked into each arm's `HOME/.cache/chroma`. File hashes are printed at the top of `smoke_out.txt` (archive `onnx.tar.gz` = ChromaDB 1.5.8's own `_MODEL_SHA256`).

## What each arm calls (every tool on its G3 list)

- `A1` (13): `palace_search`, `palace_add_drawer`, `palace_supersede_drawer` (dry-run, then cut), `palace_retire_drawer` (dry-run, then cut), `palace_kg_add`, `palace_kg_query`, `palace_kg_invalidate`, `palace_kg_timeline`, `palace_diary_write`, `palace_diary_read`, `palace_taxonomy`, `palace_wake_up`, `memory_log`.
- `A2` (14): as `A1` plus `journal_find`, after two turns are appended to the arm's journal by core's `ConversationJournal`, as the runner does.
- `S1` (15): `mempalace_search`, `add_drawer`, `get_drawer`, `list_drawers`, `delete_drawer`, `update_drawer`, `kg_add`, `kg_query`, `kg_invalidate`, `kg_supersede`, `kg_timeline`, `diary_write`, `diary_read`, `get_taxonomy`, `status`.
- `S2` (15): as `S1`, plus stock auto-capture, then search finds the captured transcript.

Each script asserts the tool did real work (supersede/retire excluded by default and kept under `include_stale`; update overwrites; delete removes; KG timelines carry both intervals; the daily log written by `memory_log` exists inside the root; `journal_find` finds the arm's own journal), and that the other arm's marker is invisible through every read tool. It fails if any listed tool was never called.

## Syscall audit (`audit_writes.py`)

Each arm runs under `strace -f -y`. The audit fails if the process tree (a) successfully created, wrote, truncated, renamed, linked or removed any path outside its own root (pseudo-files under `/dev`, `/proc`, `/sys` excepted), (b) touched any path, read or write, under another arm's root, or (c) wrote to any path relative to the working directory. Directory-fd-relative calls are resolved through `-y`.

**Negative control (instrument check):** `negative_control_out.txt` runs the audit over a deliberately leaking process: one absolute write outside the root, one write through a directory fd outside the root, one read of another arm's file, and a relative `memory/journal/x.jsonl` write. All four are flagged, `AUDIT_FAIL`.

## Result

```
SMOKE_OK arm=A1 tools=13/13 calls=25
SMOKE_OK arm=A2 tools=14/14 calls=27
SMOKE_OK arm=S1 tools=15/15 calls=24
SMOKE_OK arm=S2 tools=15/15 calls=25
audit A1: mutating syscalls=246 outside_root=0 cross_arm=0 relative_path_writes=0  AUDIT_OK
audit A2: mutating syscalls=258 outside_root=0 cross_arm=0 relative_path_writes=0  AUDIT_OK
audit S1: mutating syscalls=218 outside_root=0 cross_arm=0 relative_path_writes=0  AUDIT_OK
audit S2: mutating syscalls=243 outside_root=0 cross_arm=0 relative_path_writes=0  AUDIT_OK
SMOKE_V2_ALL_OK
```

Files: `smoke_out.txt` (full stdout), `smoke_calls_<arm>.json` (structured call logs), `strace_<arm>.redacted.log.gz` (full syscall logs; host paths are replaced by `<HOST_HOME>`, `<HOST_EBS>` and `<GAUNTLET_REPO>`; they appear only in reads (the Python base interpreter and the scripts themselves), and the audit still passes on the redacted copies).

## Earlier attempts (disclosed)

Before the published run, the driver failed or was rejected five times; none was a dispatcher or stock failure:

1. The isolation check matched the other arm's marker in the query echo of the search header (the same script bug class as v0.3 attempt 3).
2. The driver could not delete its own read-only model copy on rerun.
3. The same query-echo bug in the `journal_find` header.
4. The next run passed both audits, but the negative control then showed that the audit's first version missed cwd-relative writes entirely. That run was rejected and the audit fixed.
5. With dir-fd-relative paths unresolved, the fixed audit flagged onnxruntime's `deviceid` file. With `strace -y` it resolves to `<root>/home/.cache/...`, inside the root.

The stock arms were then added and passed on their first run. Every rerun started from empty data roots. Only the final run is published.

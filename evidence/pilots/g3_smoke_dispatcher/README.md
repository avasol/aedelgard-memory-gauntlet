# G3 pilot — headless real-dispatcher smoke test (code only, zero model calls)

**Purpose:** prove, before the G3 protocol is frozen, that aedelgard-core's real tool dispatcher (`harness.tools.execute_tool`) runs headless on a separate, throwaway data root without any adapter seam (G3 draft v0.3 §2.3, red-team item V4).

**No model was called.** The script plays the part of the model by issuing fixed tool calls. No API key was present in the environment (`env -i`).

## Setup

- Core: `aedelgard-core` @ `51033683bd71a6e2ec313ede67ad325ca0ade552` (git worktree).
- Python 3.13.16 venv copied from the G2 v1.2 run venv (`mempalace==3.8.0` from `requirements.lock`). Core's `vendor/mempalace_patches/{miner,searcher,knowledge_graph}.py` were **physically copied** over the installed package. Core was added via a `.pth` file.
- Overlay SHA-256 (installed copy = core `vendor/` copy):
  - `miner.py` `34e66b913e5017b9e7f6d10740b0a87806f4b56ebb5f74c3975485700125f589`
  - `searcher.py` `109837ffd07e5b0f5fb9fcc50f1a3ec40d505e549abe507625b69cf4bf995c93`
  - `knowledge_graph.py` `e3298529a3a51ab7cb035a246ce2cf93f97913512f1419d2ecf884a94cd01332`
- Environment: `env -i` with only `PATH`, an isolated `HOME`, `MEMPALACE_PATH`, `PALACE_ARCHIVE_ROOT`, `PALACE_WAKE_UP_FILE`, all under a throwaway temp directory. The embedding model was read from a local cache.

## Result

`SMOKE_OK calls=15`. See `smoke_out.txt` for every call and return value, and `smoke_calls.json` for the structured log (SHA-256 `744f311b6e7e4ed8088c225251506877e2e3bbf9418d13478931304c09166332`). Assertions that held:

1. A supersede dry-run mutates nothing, and the old text is still in default recall.
2. A supersede with the exact `drawer_id` makes default recall return only the new text.
3. `include_stale=true` still returns the superseded text (history kept).
4. The KG timeline shows both intervals after invalidate + add.
5. Retire: excluded from default recall, retrievable with `include_stale=true`.

## Finding (binding for Commit B)

A first attempt supplied the overlay and core via `PYTHONPATH`. Stock `mempalace/__init__.py` (`_strip_leaked_pythonpath_from_sys_path`) removes every `PYTHONPATH` entry from `sys.path` on import, so `harness` became unimportable. Worse, any subprocess fallback would have run **unpatched stock**. Hence the physical-overlay + `.pth` installation rule in draft §2.3.

## Earlier attempts (disclosed)

Before the published run, the script failed three times. All three times the dispatcher was fine:

1. The `PYTHONPATH` import failure above.
2. A regex in the script picked up the literal word `drawer_id` as an ID, so the cut was refused ("drawer_id not found — nothing filed, nothing marked"), which is the correct safe behaviour.
3. A retire check matched the query echo in the search header instead of the drawer text.

The script was fixed each time and rerun from an empty data root. Only the final run's output is published, because the earlier runs exercised script bugs, not the subject.

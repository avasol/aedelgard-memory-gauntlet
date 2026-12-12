# G3 v1.0 Stage 3 (G3-B) — Pass 2 (Mistral-13) Protocol Deviation Log

- **Deviation ID:** `G3-S3-DEV-001`
- **Recorded:** `2026-12-11T19:20:00+01:00` (CET)
- **Applied:** `2026-12-11T19:15:05+01:00` (CET), immediately before Pass 2 clean launch at `2026-12-11T19:15:11+01:00` (`PID 180857`)
- **Orchestrator script:** `<redacted-home>/g3_final_runs/rerun_stage3_mistral13.py` (`sha256: 17e5b9dec6ac6cd19232ad916c307851d26f1fa51b90a4461bfc376605d8433d`)
- **Gauntlet repo commit:** `954854653925d10139f56467cb9a3650288f60c7` (unchanged, clean working tree)
- **Pinned subject:** `aedelgard-core` `v1.28.173-mind` (`6c3033d`, unchanged)

---

## 1. What Changed

In the external Pass 2 orchestrator script (`rerun_stage3_mistral13.py`, outside the frozen gauntlet repository):

1. **Worker concurrency (`MAX_WORKERS`):** increased from `6` to `9`.
2. **Task submission ordering (`TAINTED_TASKS`):** reordered the exact same 13 `(seed, chain)` tasks from interleaved `(CH2, CH4, CH1)` to Longest-Processing-Time-First (LPT) with an explicit cap of **at most 2 concurrent Ollama (`CH4`) tasks**:
   - **Wave 1 (9 workers, launched `19:15:11 CET`):**
     - `4 × CH2` (`20261211`, `20261212`, `20261213`, `20261214`) — cloud APIs only
     - `2 × CH4` (`20261211`, `20261212`) — uses temporary private Ollama host (`llama3.2:3b`)
     - `3 × CH1` (`20261211`, `20261212`, `20261213`) — cloud APIs only
   - **Wave 2 (4 remaining tasks, queued to start as Wave 1 `CH4`/`CH1` slots free):**
     - `2 × CH4` (`20261213`, `20261214`) — uses temporary private Ollama host (`llama3.2:3b`)
     - `2 × CH1` (`20261214`, `20261215`) — cloud APIs only

*(Operational note: an initial launch of the 6-worker script at `19:14:29 CET` was stopped cleanly ~5 seconds later before any model call completed; its empty output directory and logs were removed before launching the 9-worker run from scratch at `19:15:11 CET`.)*

---

## 2. Why

- Pass 1 (`stage3_g3b`, all 25 tasks) exited cleanly at `19:09:16 CET` (`STAGE3_G3B_RC=0`).
- Discrete-event scheduling against clean (`seed_20261215`, zero Mistral 402s) Pass 1 wall times for the three chains present in Mistral-13 (`CH2 = 131.1m`, `CH1 = 93.5m`, `CH4 = 92.0m`) showed that running 13 tasks at `MAX_WORKERS = 6` forced an orphan 3rd wave (`13 = 2 × 6 + 1`), pushing the 13th task to `~23:52 CET`.
- That would have overrun both the `22:40 CET` systemd auto-teardown failsafe on the temporary Ollama host (`i-0a99f9f9b39e23b51`, `g3-ollama-stage3-failsafe.timer`) and the `23:00 CET` scheduled EC2 host shutdown.
- Raising `MAX_WORKERS` to `9` with LPT + max-2-Ollama ordering collapses the run from 3 waves to 2 waves, bringing predicted `CH4` completion to `~22:19 CET` and full Pass 2 completion to `~22:23 CET`.

---

## 3. Can This Affect Benchmark Results?

- **No — concurrency and submission ordering only.**
- **Unchanged:** gauntlet codebase (`9548546`), pinned `aedelgard-core` (`v1.28.173-mind`), models, prompts, seeds, corpus generation, probes, arms (`A1`, `A2`, `A3`, `S1`, `S2`), `strace` syscall auditing, and scoring.
- **Process isolation:** each `(seed, chain)` task runs in its own isolated worker process with its own temporary directory, ChromaDB palace, and deterministic seed.
- **Contention auditability:** local Ollama concurrency is held at `<= 2` concurrent `CH4` workers (no higher than Pass 1's `2–3` concurrent Ollama workers). Higher cloud-API concurrency (`7` concurrent cloud-only workers in Wave 1 vs. `4–5` in Pass 1) could only affect wall-clock latency or HTTP 429 retries; both are logged verbatim in each task's `raw_calls.jsonl` and audited during Stage 3 sealing.

---

## 4. Bundling & Provenance

This file is staged inside `<redacted-home>/g3_final_runs/stage3_g3b_mistral13_clean/` so that `<redacted-repo>/aedelgard-memory-gauntlet` remains completely untouched while Pass 2 executes. When Stage 3 Pass 1 and Pass 2 are sealed after `STAGE3_MISTRAL13_DONE`, this file will be committed verbatim into the Stage 3 evidence bundle in `avasol/aedelgard-memory-gauntlet/evidence/` and referenced in the Stage 3 report / errata.

---

## 5. Operational Addendum (Post-Launch Guard Adjustment)

- **Applied:** `2026-12-11T21:02:00+01:00` (CET)
- **Change:** Slid the transient systemd teardown timer (`g3-ollama-stage3-failsafe.timer`) for the temporary private Ollama host from `22:40 CET` to `22:55 CET` after Wave 1 `CH1` wall times under `MAX_WORKERS = 9` ran `~103–105m` (vs. `93.5m` under `6` workers) and Wave 2 `seed_20261214/CH4` started at `20:59:58 CET`.
- **Outcome:** Pass 2 exited cleanly at `22:38:07 CET` (`STAGE3_MISTRAL13_RC=0`, `13/13` `RUN_OK`, `0` HTTP `402`s) — before even the original `22:40 CET` timer — and the temporary Ollama host and its Security Group were torn down immediately afterward.
- **Effect on results:** None (host lifetime guard only; no change to models, prompts, probes, or scoring).

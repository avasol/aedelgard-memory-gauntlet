# G2 Pre-Registration Protocol — v1.2 Amendment (Pre-Test-2 & Pre-Test-3 Code Freeze)

- **Protocol Version:** `G2-v1.2` (amends `PREREGISTRATION_G2_v1_1.md` prior to executing Test 2 or Test 3)
- **Status:** Frozen on branch `g2-v1-2-code-freeze`; **zero** Test 2 or Test 3 live runs have executed.
- **Test 1 Disposition:** **Completed and sealed under untouched `G2-v1.1` Commit B (`5119bd9`)** after pre-run disclosure (`162ffa9`, `docs/preregistration/DISCLOSURE_G2_TEST1.md`). Published verbatim in `evidence/g2_test1_v1_1_20261206/` (`71b5752`). `tracks/track_b/g2_test1_runner.py` is unchanged in `v1.2`.
- **Probe Manifests & Lockfile:** All three frozen probe manifests (`g2_probes/test{1,2,3}_*.json`) and `requirements.lock` (Python `3.13.16`, 101 packages) remain **byte-for-byte identical** to `G2-v1.1` Commit A (`e7b730c`).

---

## Summary of Pre-Execution `v1.2` Amendments (Why `v1.2` Exists)

An independent cold-read audit of `G2-v1.1` Commit B (`5119bd9`) identified four methodological and provenance defects that would bias or weaken Test 2 and Test 3 if left unfixed before running live models. All four are closed in `v1.2` prior to any Test 2 or Test 3 execution:

### 1. Behavioral Rule 4 — Pure Searcher Boundary & Zero Adapter Redaction (`adapters/aedelgard_live.py`)
- **Removed `_redact_superseded` completely:** Active recall never blanks, masks, or rewrites superseded value substrings inside active drawer text. Active text is returned verbatim.
- **Zero adapter-side journal merging or re-ranking:** Non-literal `recall()` delegates to `_palace_recall()` and preserves the executed vendor searcher's exact rank order.
  - `stock-mempalace-bare-pip` (`overlaid=False`) returns **only** its own stock `mempalace.searcher` hits in exact searcher rank order.
  - `aedelgard-core-overlaid` / `aedelgard-core-memory-only` (`overlaid=True`) preserves `vendor/mempalace_patches/searcher.py` rank order and may append core Knowledge Graph fact rows after searcher hits, with zero adapter-owned journal drawers merged and zero adapter-side re-ranking.
- **Native session-drawer lifecycle supersession:** When all facts carried by an earlier session drawer in the overlaid arm are superseded during `ingest_session()`, the adapter re-files that session drawer through `miner.add_drawer(..., room="sessions", source_file=<original>, chunk_index=0, lifecycle_status="superseded", superseded_by=<successor>)`. The patched core searcher (`vendor/mempalace_patches/searcher.py`) then excludes superseded session drawers natively on `include_stale=False` and returns them on `include_stale=True`, without adapter-side filtering or text redaction.

### 2. Strict 2-of-3 Repeats Majority Rule in Test 3 (`tracks/track_b/g2_scorers.py`, `tracks/track_b/g2_test3_runner.py`)
- `summarize_test3_arm()` emits a sorted `per_repeat` list (one block per independent repeat) with `overall_adherence`, `memory_only_adherence`, `superseded_and_revoked_adherence`, `constraint_gate_adherence`, `meets_target` (`>= 0.85`), and `meets_floor` (`>= 0.70`), plus `repeats_meeting_target`, `repeats_meeting_floor`, `two_of_three_target`, and `two_of_three_floor`.
- `_headline()` enforces the **strict 2-of-3 majority rule** whenever `per_repeat` is present:
  - A run with 2 of 3 repeats `>= 0.85` clears the target even if one outlier repeat pulls the pooled micro-average below `0.85`.
  - Conversely, a run with only 1 of 3 repeats `>= 0.85` (e.g. `100% / 77.8% / 83.3%`, pooled `87.0%`) **cannot** pass via its pooled average.
  - Pooled rates are used only as a fallback for legacy/synthetic summaries that carry no `per_repeat` blocks.

### 3. Non-Ambiguous Memory-Delta Failure Verdict (`tracks/track_b/g2_test3_runner.py`)
- Removed `PASS_COMBINED_MEMORY_DELTA_SHORTFALL`.
- When the overlaid arm meets the combined adherence floor and target (`2-of-3`) but `aedelgard-core-memory-only` fails to beat `stock-mempalace-bare-pip` by `>= +15.0 pp` on `superseded_workflow + revoked_constraint` probes, the headline verdict is **`FAIL_MEMORY_DELTA_SHORTFALL`** — never a `PASS*` prefix.

### 4. Hardened, Host-Path-Free Environment Provenance (`tracks/track_b/g2_gates.py`, `g2_test2_runner.py`, `g2_test3_runner.py`)
- `python_executable` is omitted and all host path prefixes (`/home/`, `/Users/`, `/root/`) are rendered repo-relative or `~/`-relative (and recursively scrubbed) so raw host usernames/paths never enter published provenance artifacts.
- Every Test 1/2/3 `environment_provenance.json` now records:
  - `gauntlet_commit_sha` (40-char git `HEAD` SHA, or deterministic 40-hex content fingerprint if `.git` is absent)
  - `gauntlet_tree_clean` (`bool` from `git status --porcelain`, fail-closed if git is unavailable)
  - `core_commit_sha` (40-char git `HEAD` SHA of the pinned `aedelgard-core` checkout, or `null` if unavailable)
  - `lockfile_diff` (`matches_lockfile`, `missing`, `extra`, `version_mismatches` diffed against committed `requirements.lock`).

---

## Frozen Artifacts & Verification

Whole-file SHA-256 digests of this amendment and all seven `G2-v1.2` frozen code files are recorded in `docs/preregistration/README.md`. All 136 unit/integration tests pass (`0` skipped) in the isolated Python `3.13.16` venv against the pinned `aedelgard-core@v1.28.165-mind` (`51033683`) checkout, and zero-spend end-to-end smoke checks confirm `RUN_OK`, zero host paths, and `lockfile_diff.matches_lockfile == true` across Test 2 and Test 3 prior to any live model execution.

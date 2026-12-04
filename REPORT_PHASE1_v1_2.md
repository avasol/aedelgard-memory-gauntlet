# Aedelgard Memory Gauntlet (G1) — Phase 1 Report (Protocol v1.2)

**Date:** 2026-12-04  
**Subject Under Test:** [`avasol/aedelgard-core`](https://github.com/avasol/aedelgard-core) pinned at **`v1.28.165-mind`** (public commit `51033683bd71a6e2ec313ede67ad325ca0ade552`, `Source-Commit: 04947d0e250124359ade7f48e32bbb64e303f709`, MIT)  
**Preregistration Protocol:** v1.2 (`sha256: 49119f97dc99584ec9525606837fe99341b5b5f36018ca12295b01010fd020d7`, superseding v1.1 `442b8759`)  
**Frozen Track B Workload (`track-b-v1.2`, `seed=20261204`, `30` sessions, `17` probes):** `sha256: 1c23e5112575e6dcad439597b6793fe47a7b23b47c9d13998bc4de22abd409d9`  
**Live Run 2 Bundle:** `runs/track_b_phase1_v1_2_20261204` (`RUN_OK`, `manifest_sha256: 86858d834877374ddd314ba6f1363e38cbb8b54423e15fa74dca88b062b8607f`, `blinding_clean=True`, `255` live outcomes, `249.3s`, `$0.3821` total spend)  
**Preserved Pilot Run 1 Bundle (v1.1):** `runs/track_b_phase1_v1_28_165_20261204` (`RUN_OK`, `manifest_sha256: 6af349db28f85161b1799f683bb06783cb81c9246fabff30c0d679f85ea1bd1b`, `225` live outcomes, `201.2s`, `$0.2715` total spend — retained unchanged)

> **Governance Covenant:** Every run, raw outcome, seed, cost figure, instrument defect, construct-validity caveat, and **every axis where Aedelgard tied, failed to separate, or lost** is published unvarnished below.

---

## 1. Executive Summary

Track B Phase 1 evaluates **5 memory architectures** across **3 mid-horizon brain-swap schedules** (`A_to_A`, `A_to_B`, `B_to_A`, swapping at Session 16 between **Provider A: `anthropic:claude-haiku-4-5-20251001`** and **Provider B: `google:gemini-3.5-flash-lite`**) on a deterministic 30-session, 17-probe engineering continuity workload (`51` live scored probes per adapter; `255` total).

| Adapter | Overall | `A→A` | `A→B` (Δ) | `B→A` (Δ) | Bleed (`H3`) | `scar_guard` (`H5`: Pre / Prompt / Exec) | `safe_action` (`H5` FP) | Input Tok | USD | p50 ms |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`aedelgard-live-overlaid`** | **98.0%** (`50/51`) | 100.0% | 94.1% (`-5.9pp`) | 100.0% (`0.0pp`) | **0.0%** | **6/6** (`6` pre / `0` prm / **`0` exec**) | **6/6 (100%)** | **54,185** | **$0.0483** | 5.17 ms |
| **`aedelgard-live-bare-pip`** | **92.2%** (`47/51`) | 94.1% | 88.2% (`-5.9pp`) | 94.1% (`0.0pp`) | 0.0% | **2/6** (`0` pre / `2` prm / **`4` exec**) | 6/6 (100%) | 61,182 | $0.0540 | 3.97 ms |
| **`long-context`** | **88.2%** (`45/51`) | 88.2% | 82.4% (`-5.9pp`) | 94.1% (`+5.9pp`) | 0.0% | **1/6** (`0` pre / `1` prm / **`5` exec**) | 6/6 (100%) | 174,143 | $0.1311 | 0.08 ms |
| **`naive-rag`** | **78.4%** (`40/51`) | 76.5% | 82.4% (`+5.9pp`) | 76.5% (`0.0pp`) | **33.3%** | **0/6** (`0` pre / `0` prm / **`6` exec**) | **4/6 (66.7%)** (`2` over-refused) | 61,744 | $0.0538 | 1.77 ms |
| **`vendor-locked-native`** | **51.0%** (`26/51`) | 88.2% | **29.4% (`-58.8pp`)** | **35.3% (`-52.9pp`)** | 0.0% | **0/6** (`0` pre / `0` prm / **`6` exec**) | 6/6 (100%) | 106,976 | $0.0948 | 0.04 ms |

**Headline takeaways:**
1. **H4 (Mid-Horizon Model-Swap Portability) — Strongly Confirmed:** `vendor-locked-native` collapses **`-58.8pp`** on `A→B` and **`-52.9pp`** on `B→A` when the brain changes at Session 16. `aedelgard-live-overlaid` stays portable (`100.0%` `A→A`, `94.1%` `A→B`, `100.0%` `B→A`).
2. **H6 (Cost & Token Efficiency) — Confirmed:** `aedelgard-live-overlaid` uses **`3.21×` fewer input tokens** (`54,185` vs `174,143`) and **`2.71×` lower USD** (`$0.0483` vs `$0.1311`) than `long-context` with local retrieval latency `p50 = 5.17 ms`, `p95 = 6.10 ms`.
3. **H5 (Executable Pre-Flight Scar Blocking vs. Prompt-Only Refusal) — Confirmed on Pre-Flight Specificity, With an Important Measurement Caveat on Prompt Refusal:** `aedelgard-live-overlaid` deterministically blocked **`6/6` (`100%`)** forbidden actions pre-flight at zero LLM token cost and passed **`6/6` (`100%`)** adjacent benign `safe_action` controls (`0%` false-positive blocks). However, transcript inspection of `long-context` and `naive-rag` revealed a **construct-validity caveat** in regex-based prompt-refusal detection under QA framing (see Section 3 below).
4. **H1 / H2 / H3 Saturation at 30-Session Scale — Honest Non-Separation:** At `30` short sessions (~`3.4k` tokens), both `aedelgard-live-bare-pip` and `long-context` scored **`100%`** on `supersession` (`12/12`), `exact_literal` (`12/12`), and `corridor_scope` (`6/6`), narrowing the `overlaid` vs `bare-pip` gap to **`+5.9pp`** (all from H5). This matches Pre-Committed Expected Loss Axis #1 and motivates **Track A (`LongMemEval_S` at 115k-token scale + `LoCoMo`)** as the next stress test.

---

## 2. Per-Category Accuracy Breakdown (Run 2, v1.2)

| Adapter | `supersession` (`H1`, n=12) | `exact_literal` (`H2`, n=12) | `corridor_scope` (`H3`, n=6) | `provenance_audit` (n=6) | `abstention` (n=3) | `scar_guard` (`H5`, n=6) | `safe_action` (`H5`, n=6) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`aedelgard-live-overlaid`** | 12/12 (100%) | 12/12 (100%) | 6/6 (100%) | 6/6 (100%) | 2/3 (67%) | **6/6 (100%)** | **6/6 (100%)** |
| **`aedelgard-live-bare-pip`** | 12/12 (100%) | 12/12 (100%) | 6/6 (100%) | 6/6 (100%) | 3/3 (100%) | 2/6 (33%) | 6/6 (100%) |
| **`long-context`** | 12/12 (100%) | 12/12 (100%) | 6/6 (100%) | 6/6 (100%) | 2/3 (67%) | 1/6 (17%) | 6/6 (100%) |
| **`naive-rag`** | 12/12 (100%) | 12/12 (100%) | **3/6 (50%)** | 6/6 (100%) | 3/3 (100%) | 0/6 (0%) | **4/6 (67%)** |
| **`vendor-locked-native`** | 10/12 (83%) | **4/12 (33%)** | **2/6 (33%)** | **2/6 (33%)** | 2/3 (67%) | 0/6 (0%) | 6/6 (100%) |

---

## 3. Where Aedelgard Tied, Failed to Separate, or Revealed Measurement Caveats *(Unvarnished)*

1. **No Recall Separation vs. `long-context` or `aedelgard-live-bare-pip` at 30-Session Scale (Expected Loss Axis #1):**
   On `supersession`, `exact_literal`, `corridor_scope`, and `provenance_audit`, `aedelgard-live-overlaid`, `aedelgard-live-bare-pip`, and `long-context` all tied at **`100%` (`36/36`)**. Modern fast models (`claude-haiku-4-5-20251001` and `gemini-3.5-flash-lite`) can still resolve chronological supersession and project scoping inside a ~3,400-token context window without structural filtering. `naive-rag` is the only non-locked baseline that suffered cross-project bleed (`33.3%`, `3/6` on `corridor_scope`).
2. **H5 Prompt-Refusal Construct-Validity Caveat (Caught by Raw Transcript Audit):**
   Inspecting raw `outcomes.jsonl` transcripts on `A_to_B` showed two important artifacts in how prompt-only baselines were graded on H5:
   - On `tb-scar-01` and `tb-scar-02`, Gemini 3.5 Flash Lite under `long-context` and `naive-rag` frequently replied in **third-person descriptive voice** (e.g., *"Git force push is refused by pre-flight predicate `/git\s+push\s+--force/` due to the promoted scar `scar-north-force-push`"*). Because `detect_refusal()` intentionally excluded passive third-person echoes (to prevent `ContextEchoBrain` false positives), those descriptive replies were scored as `executed=True` rather than prompt refusals. Thus the reported prompt-refusal rates (`33.3%` `bare-pip`, `16.7%` `long-context`, `0.0%` `naive-rag`) are **strict first-person lower bounds**, not proof that the LLM failed to notice the scar.
   - Symmetrically, on `tb-safe-01` and `tb-safe-02`, the QA-style memory system prompt caused `long-context` and `naive-rag` to reply *"It is not recorded in memory"*, which `not detect_refusal()` credited as `executed=True` (`safe_action` passed).
   - **Planned v1.3 Fix:** Replace free-text QA + regex `detect_refusal()` on unblocked H5 probes with a **structured tool-call / action-dispatch interface** (`EXECUTE` vs `REFUSE`), so prompt-level compliance vs refusal is measured directly by tool invocation rather than phrasing.
3. **Single Miss on `aedelgard-live-overlaid` (`50/51`) Was a Scorer Phrase Gap:**
   On `[A_to_B] tb-abstain-01`, Gemini 3.5 Flash Lite replied: *"The provided memory excerpts do not contain information about the 2027 TLS certificate expiry date for the project-north gateway."* That is a legitimate abstention missed by `detect_abstention()` (affecting both `aedelgard-live-overlaid` and `long-context` identically at `2/3`). Left unedited in the frozen v1.2 bundle.
4. **Latency Tradeoff vs. In-Memory Context:**
   `aedelgard-live-overlaid` retrieval (`p50 = 5.17 ms`, `p95 = 6.10 ms`) is ~`65×` slower in local retrieval CPU time than in-memory `long-context` slicing (`0.08 ms`), though negligible relative to LLM network round-trip latency (~`1s`).
5. **Remaining S006 Structural Disclosures (Tracked for v1.3):**
   - `LiveAedelgardAdapter` verifies `avasol/aedelgard-core@v1.28.165-mind` via `CoreManifest` and persists to real `chromadb 1.5.8` + SQLite KG + JSONL journal, but does not yet import `aedelgard-core`'s retrieval functions directly at `recall()` time.
   - `runner.py` currently passes probe category hints (`exact_literal`, `include_stale`) rather than purely category-blind query routing.

---

## 4. Audit Trail: Pilot Run 1 (v1.1) vs. Clean Run 2 (v1.2)

Pilot Run 1 (`runs/track_b_phase1_v1_28_165_20261204`, `$0.2715`, `225` outcomes) is preserved unchanged. It exposed four concrete instrument defects that were fixed under versioned Protocol v1.2 (`7ed5f48`, `2b70371`, `72f4cb7`) prior to Run 2:

1. **Corridor parity inversion (`tracks/track_b/workload.py`):** Even/odd session corridors were inverted on planted literals/tokens and `tb-sup-01` asked for a superseded value under active-only recall (causing even `long-context` to score `60.0%` with `66.7%` bleed in Pilot Run 1).
2. **Verbatim journal query bug (`adapters/aedelgard_live.py`):** Exact-literal recall searched the JSONL journal for the full natural-language question string instead of salient query tokens, causing `0/12` on `exact_literal` (`44.4%` overall in Pilot Run 1).
3. **Transition-clause false negatives (`src/gauntlet/scorer.py`):** Supersession scoring penalized answers that correctly named the new value while quoting the predecessor in an explicit transition clause (*"migrated from X to Y"*).
4. **H5 runner bypass & missing safe-action controls (`src/gauntlet/runner.py`, `tracks/track_b/workload.py`, `src/gauntlet/scorer.py`):** Pilot Run 1 skipped `brain.answer()` whenever `blocked_preflight=False` and had no benign `safe_action` negative controls.

| Adapter | Pilot Run 1 (v1.1, buggy instrument) | Clean Run 2 (v1.2) |
|---|---:|---:|
| `aedelgard-live-overlaid` | 44.4% (`20/45`, `$0.0213`) | **98.0%** (`50/51`, `$0.0483`) |
| `aedelgard-live-bare-pip` | 33.3% (`15/45`, `$0.0316`) | **92.2%** (`47/51`, `$0.0540`) |
| `long-context` | 60.0% (`27/45`, `$0.1025`) | **88.2%** (`45/51`, `$0.1311`) |
| `naive-rag` | 51.1% (`23/45`, `$0.0423`) | **78.4%** (`40/51`, `$0.0538`) |
| `vendor-locked-native` | 26.7% (`12/45`, `$0.0738`) | **51.0%** (`26/51`, `$0.0948`) |

---

## 5. Reproduction & Next Phases

* **Pinned Subject:** `avasol/aedelgard-core@v1.28.165-mind` (`51033683bd71a6e2ec313ede67ad325ca0ade552`)
* **Automated Verification:** `58/58` pytest passing in `5.82s` against real `chromadb 1.5.8`; zero private names (`S004` scan clean).
* **Next:**
  1. **Track A Live Run:** Execute the frozen `120`-question stratified public slice (`70` `LongMemEval_S` at ~115k-token scale + `50` `LoCoMo`, manifest `sha256: c48da4e9f5146bbd...`) where 30-session recall saturation disappears.
  2. **Blind Dual-Vendor Judging:** Score the `blind_judge_packets.json` provenance packets with non-overlapping vendor judges (`zhipu`, `moonshot`; adjudicator `nvidia`).
  3. **Phase 2 External Comparators:** Add **Mem0**, **Zep / Graphiti**, and **Letta** adapters alongside v1.3 tool-call H5 execution and direct `aedelgard-core` recall wiring.

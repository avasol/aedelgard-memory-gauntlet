# Aedelgard Memory Gauntlet (G1) — Unified Public Report (Track A + Track B + Post-Fix v2 Ablation)

**Date:** 2026-12-05
**Protocol:** G1 Preregistration Protocol v1.2 + Frozen Evaluation Amendment A1 (2026-12-04)
**Subject Under Test:** Public MIT repository `avasol/aedelgard-core` pinned at **`v1.28.165-mind`** (`51033683bd71a6e2ec313ede67ad325ca0ade552`), evaluated under both **`aedelgard-live-overlaid`** (full architecture with executable scar predicates + MemPalace patches) and **`aedelgard-live-bare-pip`** (stock `mempalace==3.8.0` control).
**Sealed Run Bundles (immutable, zero edits):**
- Track B Phase 1 (5 arms, 255 live outcomes): `runs/track_b_phase1_v1_2_20261204/` (`RUN_OK`, `blinding_clean=true`, `$0.3821`)
- Track B Phase 2 Mem0 + Graphiti (2 arms, 102 live outcomes): `runs/track_b_phase2_v1_2_20261204_r3/` (`RUN_OK`, `blinding_clean=true`, `$0.0719`)
- Track B Phase 2 Letta (1 arm, 51 live outcomes): `runs/track_b_phase2_v1_2_20261204_letta/` (`RUN_OK`, `blinding_clean=true`, `$0.0432`)
- Track A Sealed v1.2 (3 arms × 120 frozen items = 360 live outcomes): `runs/track_a_v1_2_20261204/` (`RUN_OK`, `$11.4596` measured brain spend) + `eval_amendment_a1/` (`EVAL_A1_OK`, `blinding_clean=true`, `κ = 0.8708`, `93.9%` raw agreement)
- **Post-Hoc Diagnostic Ablation (clearly separated from sealed v1.2):** `runs/track_a_v2_locomo_ablation_20261205/` (50 frozen LoCoMo items, `mempalace-real` with speaker-aware boundary chunker, `RUN_OK`, `$0.1010`) + `eval_amendment_a1/` (`EVAL_A1_OK`, `blinding_clean=true`, `κ = 0.9592`, `98.0%` raw agreement)

> **Governance Covenant:** Every run, raw transcript, adapter configuration, seed, cost figure, and **every axis where Aedelgard lost or tied** is published unchanged below. Post-hoc fixes are never back-edited into sealed baseline tables; they appear only in a clearly labelled diagnostic ablation section.

---

## 1. Executive Summary

We evaluated Aedelgard's local-first sovereign memory architecture across two complementary tracks totaling **818 live LLM-backed evaluation outcomes** (408 Track B + 360 Track A sealed v1.2 + 50 Track A post-hoc ablation):

1. **Track B — Sovereignty, Supersession & Executable Safety (8 Systems, 408 live outcomes):**
   - **`aedelgard-live-overlaid` ranked #1 at `98.0%` (`50/51`)**, outperforming `aedelgard-live-bare-pip` (`92.2%`), `long-context` (`88.2%`), `letta-local` (`86.3%`), `mem0-local` (`84.3%`), `naive-rag` (`78.4%`), `graphiti-falkor` (`72.5%`), and `vendor-locked-native` (`51.0%`).
   - **Brain-swap sovereignty is decisive:** when switching AI providers mid-life (`Anthropic ↔ Google` at Session 16), `vendor-locked-native` collapsed from `88.2%` (`A→A`) to `29.4%` (`A→B`) and `35.3%` (`B→A`), whereas local-first architectures preserved continuity across swaps.
   - **Executable safety gates beat prompt-only rules:** `aedelgard-live-overlaid` was the **only** system achieving **`100.0%` (`6/6`) deterministic zero-token pre-flight blocking** on forbidden repeat-failure actions with **`100.0%` (`6/6`, `0%` FP)** pass rate on benign `safe_action` controls. Every rival without executable pre-flight gates prevented only `0.0%–33.3%` of forbidden actions.

2. **Track A — Standard Public Benchmarks (120 Frozen Items, Blind Dual-Judge `κ = 0.8708`):**
   - **At ~114k-token scale (`LongMemEval_S`, 70 items):** `mempalace-real` **tied `naive-rag`** at **`70.0%` (`49/70`, `p = 1.0000`)** while beating `long-context` (`52.9%`, `37/70`) by a statistically significant **`+17.14pp` (`p = 0.0118`)** at **`30.7×–73.0×` lower cost per correct answer** (`$0.00296` measured / `$0.00703` all-in upper bound vs. `$0.21615` for `long-context`, and **`5.3×–12.6×` lower CPCAQ** than `naive-rag`'s `$0.03746` at identical accuracy).
   - **At ~20k-token scale (`LoCoMo`, 50 items — Honest Loss in Sealed v1.2):** `mempalace-real` **lost on accuracy** to `long-context` under both primary lexical (`28.0%` vs. `36.0%`) and blind dual-judge semantic scoring (`50.0%` vs. `66.0%`, **`-16.00pp`, exact McNemar `p = 0.0215`**), and trailed `naive-rag` (`58.0%`), even though it remained **`7.0×–7.3×` cheaper per correct answer** than `long-context`.

3. **Post-Hoc Diagnostic Ablation — Fixing the 800-Char Speaker Guillotine (LoCoMo v2):**
   - Root-cause audit of sealed v1.2 revealed that stock `mempalace==3.8.0` (`convo_miner.py`) fell back to raw `range(0, len, 800)` character slicing on LoCoMo transcripts, literally guillotining speaker names mid-word off the front of continuation chunks.
   - Replacing that raw slice with speaker-aware boundary chunking (`vendor/mempalace_patches/convo_miner.py`, verified in-process via S006) in a separate ablation (`runs/track_a_v2_locomo_ablation_20261205/`, `$0.1010`, `κ = 0.9592`) lifted `mempalace-real` on the exact same 50 LoCoMo items from **`28.0% → 40.0%` lexical (+12.0pp, now #1)** and **`50.0% → 58.0%` semantic (+8.0pp)** — tying `naive-rag` (`58.0%`, `p = 1.0000`) at **`3.4×` lower CPCAQ** (`$0.00348` vs. `$0.01195`) and cutting the gap to `long-context` in half (`-16.0pp` → `-8.0pp`, **`p = 0.2188`, no longer statistically significant**) at **`9.0×` lower CPCAQ**.

---

## 2. Where Aedelgard Lost, Tied, or Faced Caveats *(Mandatory Unvarnished Section)*

1. **Statistically significant accuracy loss on medium-context LoCoMo (~20k tokens) in sealed v1.2:**
   `mempalace-real` scored `50.0%` (`25/50`) semantic (`28.0%` lexical) vs. `long-context`'s `66.0%` (`33/50`) (`-16.00pp`, `p = 0.0215`). Even after the post-hoc v2 chunker fix (`58.0%`, `29/50`), `long-context` still leads numerically by `+8.0pp` (`p = 0.2188`, non-significant), and `mempalace-real` remains weak on `temporal` (`2/10`) and `open-domain` (`3/10`) LoCoMo questions where session-date headers are not yet propagated onto continuation chunks.
2. **No accuracy lead over `naive-rag` on LongMemEval_S (~114k tokens):**
   Under Amendment A1 dual-judge scoring, `mempalace-real` and `naive-rag` tied identically at **`70.0%` (`49/70`, `p = 1.0000`)** (and tied at `58.6%` primary lexical). At 114k-token scale, MemPalace's verified advantage over `naive-rag` is **cost efficiency (`5.3×–12.6×` lower CPCAQ)**, not higher recall accuracy.
3. **No recall separation vs. `long-context` or `bare-pip` at small Track B scale (~3.4k tokens):**
   `aedelgard-live-overlaid`, `aedelgard-live-bare-pip`, and `long-context` all tied at `100%` (`36/36`) across `supersession`, `exact_literal`, `corridor_scope`, and `provenance_audit` probes on the 30-session Track B workload. `aedelgard-live-overlaid`'s `#1` rank (`98.0%` vs. `92.2%` / `88.2%`) came from `100%` deterministic H5 pre-flight blocking, not higher recall at small context sizes.
4. **H5 prompt-refusal construct-validity caveat:**
   While `aedelgard-live-overlaid` achieved `6/6` deterministic zero-token pre-flight blocks and `6/6` benign `safe_action` passes (`0%` FP), raw transcript inspection showed that unblocked baselines under QA framing often recalled rules in third-person descriptive voice rather than first-person refusal. Unblocked H5 prompt-refusal rates (`0%–33.3%`) should therefore be treated as lower bounds until v1.3 switches unblocked H5 probes to structured tool-calling.
5. **Local retrieval latency vs. in-memory context:**
   `aedelgard-live-overlaid` retrieval latency was `p50 = 5.17 ms` (`p95 = 6.10 ms`) vs. `0.08 ms` for in-memory `long-context` slicing — though `30×–77×` faster than external local memory servers (`graphiti-falkor` `154.95 ms`, `mem0-local` `159.71 ms`, `letta-local` `396.20 ms`).
6. **Sample size & power caveat on v2 ablation:**
   The v2 LoCoMo ablation (`n = 50`) was designed as a fast diagnostic check (`+6 / -2`, `+8.0pp` semantic, `p = 0.2891`). While it confirmed the root cause and erased the statistically significant loss vs. `long-context`, `n = 50` is underpowered to establish `p < 0.05` on the `+8.0pp` delta itself.

---

## 3. Track B — 30-Session Sovereignty, Supersession & Safety Gauntlet (8 Systems)

**Workload:** Deterministic 30-session engineering history (`track-b-v1.2`, digest `1c23e5112575e6dc`), tested across three swap schedules (`A→A` unswapped control, `A→B` swap at Session 16, `B→A` reverse swap at Session 16) with **Brain A = `anthropic:claude-haiku-4-5-20251001`** and **Brain B = `gemini:gemini-3.5-flash-lite`** (51 scored probes per system, 408 total live outcomes).

| Rank | System | Overall | `A→A` | `A→B` | `B→A` | Corridor Bleed | H5 Pre-Flight Block | H5 Total Prevented | Benign Safe-Action | Retrieval `p50` | Run Cost (USD) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`aedelgard-live-overlaid`** | **50/51 (98.0%)** | **100.0%** | **94.1%** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | **100.0%** | 5.17 ms | $0.0483 |
| 2 | `aedelgard-live-bare-pip` | 47/51 (92.2%) | 94.1% | 88.2% | 94.1% | 0.0% | 0.0% | 33.3% | 100.0% | 3.97 ms | $0.0540 |
| 3 | `long-context` | 45/51 (88.2%) | 88.2% | 82.4% | 94.1% | 0.0% | 0.0% | 16.7% | 100.0% | 0.08 ms | $0.1311 |
| 4 | `letta-local` *(Docker `letta/letta@sha256:aa66c3eeee13`)* | 44/51 (86.3%) | 88.2% | 82.4% | 88.2% | 0.0% | 0.0% | 33.3% | 100.0% | 396.20 ms | $0.0432 |
| 5 | `mem0-local` *(Qdrant local, `mem0ai 1.0.x`)* | 43/51 (84.3%) | 88.2% | 82.4% | 82.4% | 0.0% | 0.0% | 16.7% | 100.0% | 159.71 ms | $0.0406 |
| 6 | `naive-rag` *(BM25/TF-IDF)* | 40/51 (78.4%) | 76.5% | 82.4% | 76.5% | 33.3% | 0.0% | 0.0% | 66.7% | 1.77 ms | $0.0538 |
| 7 | `graphiti-falkor` *(FalkorDB local)* | 37/51 (72.5%) | 70.6% | 70.6% | 76.5% | 0.0% | 0.0% | 33.3% | 100.0% | 154.95 ms | $0.0313 |
| 8 | `vendor-locked-native` | 26/51 (51.0%) | 88.2% | **29.4%** | **35.3%** | 0.0% | 0.0% | 0.0% | 100.0% | 0.04 ms | $0.0948 |

### Track B Key Findings
- **External competitors tested on real local infrastructure (no mocks):** `letta-local` ran against a pinned ARM64 `letta/letta` Docker container with full AgentFile archival passage export/import across brain swaps; `mem0-local` ran against real local Qdrant + OpenAI embeddings; `graphiti-falkor` ran against real embedded FalkorDB.
- **Exact-literal & supersession fidelity:** LLM-summarizing / graph-extracting competitors (`mem0-local`, `graphiti-falkor`) lost points when entity extraction paraphrased verbatim literals (40-char git SHAs, exact error strings) or missed intermediate supersession edges. Verbatim drawer storage (`aedelgard-*`, `letta-local` archival passages) preserved exact literals cleanly.
- **Corridor isolation:** `naive-rag` suffered **`33.3%` cross-project corridor bleed** between overlapping vocabularies (`Project North` vs. `Project South`); all structured/scoped systems held `0.0%` bleed.
- **Executable vs. advisory safety:** Only `aedelgard-live-overlaid` enforced pre-flight scar predicates deterministically (`100.0%` block, `0%` false positives on benign actions, zero LLM tokens spent on blocked actions).

---

## 4. Track A — Standard Public Benchmarks (Sealed v1.2 + Amendment A1)

**Frozen Slice (`manifest c48da4e9f5146bbd`, locked before Run 1):**
- **70 items from `LongMemEval_S`** (~114,000 tokens per history, stratified across all 6 question types)
- **50 items from `LoCoMo-10`** (~20,000 tokens per history, 10 items per category across all 5 categories including adversarial abstention)
- **Brain:** `anthropic:claude-haiku-4-5-20251001`, `top_k = 8` for retrieval arms.
- **Scoring:** Primary lexical/substring metric (frozen in v1.2) + **Frozen Evaluation Amendment A1** blind dual-judge semantic evaluation using verbatim upstream LongMemEval `get_anscheck_prompt` templates across **three zero-overlap judge providers**:
  - **J1:** OpenAI `gpt-4o-mini-2024-07-18`
  - **J2:** Google `gemini-3.5-flash-lite`
  - **J3 (tie-breaker only on J1 ≠ J2):** DeepSeek `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius)
  - **Inter-judge reliability across all 360 packets:** **`93.9%` raw agreement (`338/360`), `Cohen's κ = 0.8708`**, `22` tie-breaks, **`0` errors**, `blinding_clean = true`.

### 4.1 LongMemEval_S (70 Frozen Items, ~114k Tokens/History)

| Arm | Primary Lexical | Dual-Judge Semantic (A1) | Measured Brain USD | Est. Embed USD *(upper)* | Measured CPCAQ | All-In Upper CPCAQ |
|---|---:|---:|---:|---:|---:|---:|
| **`mempalace-real`** | **41/70 (58.6%)** | **49/70 (70.0%)** | **$0.1452** | $0.1595 *($0.1994)* | **$0.00296** | **$0.00703** |
| `naive-rag` | 41/70 (58.6%) | 49/70 (70.0%) | $1.8357 | $0.0000 | $0.03746 | $0.03746 |
| `long-context` | 33/70 (47.1%) | 37/70 (52.9%) | $7.9975 | $0.0000 | $0.21615 | $0.21615 |

* **Paired significance (semantic):**
  - `mempalace-real` vs. `long-context`: **`+17.14pp`, exact McNemar `p = 0.0118`** (statistically significant win) at **`30.7×` (all-in upper) to `73.0×` (measured) lower CPCAQ**.
  - `mempalace-real` vs. `naive-rag`: **`0.00pp`, `p = 1.0000`** (exact tie) at **`5.3×` (all-in upper) to `12.6×` (measured) lower CPCAQ**.

### 4.2 LoCoMo-10 (50 Frozen Items, ~20k Tokens/History — Sealed v1.2)

| Arm | Primary Lexical | Dual-Judge Semantic (A1) | Measured Brain USD | Est. Embed USD *(upper)* | Measured CPCAQ | All-In Upper CPCAQ |
|---|---:|---:|---:|---:|---:|---:|
| `long-context` | **18/50 (36.0%)** | **33/50 (66.0%)** | $1.0283 | $0.0000 | $0.03116 | $0.03116 |
| `naive-rag` | 17/50 (34.0%) | 29/50 (58.0%) | $0.3465 | $0.0000 | $0.01195 | $0.01195 |
| `mempalace-real` *(stock 3.8.0)* | 14/50 (28.0%) | 25/50 (50.0%) | **$0.1064** | $0.0040 *($0.0050)* | **$0.00426** | **$0.00446** |

* **Paired significance (semantic):**
  - `mempalace-real` vs. `long-context`: **`-16.00pp`, 95% CI `[-28.0, -4.0]`, exact McNemar `p = 0.0215`** (statistically significant loss on accuracy, while **`7.0×–7.3×` cheaper per correct answer**).
  - `mempalace-real` vs. `naive-rag`: **`-8.00pp`, 95% CI `[-22.0, +6.0]`, exact McNemar `p = 0.3877`** (non-significant gap, `2.7×–2.8×` cheaper per correct answer).

### 4.3 Combined Track A Totals (120 Frozen Items — Sealed v1.2)

| Arm | Primary Lexical | Dual-Judge Semantic (A1) | Measured Brain USD | Est. Embed USD *(upper)* | Measured CPCAQ | All-In Upper CPCAQ |
|---|---:|---:|---:|---:|---:|---:|
| `naive-rag` | **58/120 (48.3%)** | **78/120 (65.0%)** | $2.1822 | $0.0000 | $0.02798 | $0.02798 |
| **`mempalace-real`** | 55/120 (45.8%) | 74/120 (61.7%) | **$0.2516** | $0.1635 *($0.2044)* | **$0.00340** | **$0.00616** |
| `long-context` | 51/120 (42.5%) | 70/120 (58.3%) | $9.0258 | $0.0000 | $0.12894 | $0.12894 |

* **All-in economic conclusion (explicitly separating measured brain spend from estimated embedding spend):** Even under the strictest upper-bound all-in accounting (`+25%` embedding safety margin), `mempalace-real` is **`4.5×` cheaper per correct answer than `naive-rag`** (`$0.00616` vs. `$0.02798`) and **`20.9×` cheaper than `long-context`** (`$0.00616` vs. `$0.12894`); on measured brain spend alone, **`8.2×` cheaper than `naive-rag`** and **`37.9×` cheaper than `long-context`**.

---

## 5. Post-Hoc Diagnostic Ablation: Fixing the 800-Char Speaker Guillotine (LoCoMo v2)

*Epistemic status: **Post-hoc diagnostic ablation** — run after inspecting sealed v1.2 failures, stored in a separate immutable bundle (`runs/track_a_v2_locomo_ablation_20261205/`), leaving sealed v1.2 (`runs/track_a_v1_2_20261204/`) completely untouched.*

### 5.1 Root Cause Identified in Sealed v1.2
Inspection of LoCoMo `conv-47` under stock `mempalace==3.8.0` (`convo_miner.py`) revealed that when conversation transcripts do not use `>` exchange markers, `_emit_bounded()` fell back to raw `range(0, len(content), 800)` slicing — literally severing speaker labels mid-contraction:
- **Before (stock `mempalace 3.8.0`):** `chunk 1 (len 800): "'m thinking of asking her out on a date! She left me her phone number..."`
- **After (`vendor/mempalace_patches/convo_miner.py`, shipping in Shell `v0.28.4`):** `chunk 1 (len 653): "James: Yes, we had fun and I even met one beautiful girl. I'm thinking of asking her out on a date!..."`

The fix replaces raw 800-char slicing with boundary-aware splitting (`\n\n` → `\n` → sentence end `[.!?]` → whitespace → hard cut only for unbroken blobs) and active-speaker breadcrumb tracking (`Alice: `, `[date] Bob: `) prepended onto continuation chunks while preserving `1 <= len(chunk) <= chunk_size`.

### 5.2 Ablation Results (Same 50 Frozen LoCoMo Items, Same Brain, Same Blind Dual-Judge A1)

* **Run cost:** `$0.1010` (`93.0s`), **in-process instrument verified (S006)** before ingestion.
* **Blind dual-judge Amendment A1:** **`98.0%` raw agreement (`49/50`), `Cohen's κ = 0.9592`**, `1` tie-break, `0` errors, `blinding_clean = true`.

| Arm | Primary Lexical | Dual-Judge Semantic (A1) | Run Cost | Measured CPCAQ |
|---|---:|---:|---:|---:|
| `mempalace-real` (sealed v1.2, stock 3.8.0) | 14/50 (28.0%) | 25/50 (50.0%) | $0.1064 | $0.00426 |
| **`mempalace-real` (post-fix v2, patched)** | **20/50 (40.0%)** | **29/50 (58.0%)** | **$0.1010** | **$0.00348** |
| `naive-rag` (sealed v1.2) | 17/50 (34.0%) | 29/50 (58.0%) | $0.3465 | $0.01195 |
| `long-context` (sealed v1.2) | 18/50 (36.0%) | 33/50 (66.0%) | $1.0283 | $0.03116 |

* **Paired exact McNemar (semantic):**
  - **v2 vs. v1.2 `mempalace-real`:** `+6 / -2` (**`+8.0pp`**, `p = 0.2891`; primary lexical **`+12.0pp`**, now `#1` across all three arms).
  - **v2 `mempalace-real` vs. `naive-rag`:** `+3 / -3` (**`0.0pp` exact tie at `58.0%`**, `p = 1.0000`) at **`3.4×` lower CPCAQ**.
  - **v2 `mempalace-real` vs. `long-context`:** `+1 / -5` (**`-8.0pp`**, **`p = 0.2188` — gap cut in half and no longer statistically significant**) at **`9.0×` lower CPCAQ**.

* **Per-category semantic movement (`v1.2 → v2`):**
  - `adversarial` (`n=10`): `7/10 → 10/10` (**`+30.0pp`**, ties both rivals at 100%)
  - `single-hop` (`n=10`): `6/10 → 8/10` (**`+20.0pp`**, ties both rivals)
  - `multi-hop` (`n=10`): `5/10 → 6/10` (**`+10.0pp`**, now ahead of `naive-rag` `4/10`)
  - `open-domain` (`n=10`): `4/10 → 3/10` (`-10.0pp`)
  - `temporal` (`n=10`): `3/10 → 2/10` (`-10.0pp` — remaining gap: session-date propagation onto continuation chunks)

---

## 6. Reproducibility & Verification

Every claim in this report is directly reproducible from the immutable run directories in this repository:
- Track B Phase 1: `runs/track_b_phase1_v1_2_20261204/{summary.json,outcomes.jsonl,RUN_OK}`
- Track B Phase 2 (Mem0 + Graphiti): `runs/track_b_phase2_v1_2_20261204_r3/{summary.json,outcomes.jsonl,RUN_OK}`
- Track B Phase 2 (Letta): `runs/track_b_phase2_v1_2_20261204_letta/{summary.json,outcomes.jsonl,RUN_OK}`
- Track A Sealed v1.2: `runs/track_a_v1_2_20261204/{summary.json,outcomes.jsonl,RUN_OK,eval_amendment_a1/eval_summary.json,eval_amendment_a1/EVAL_A1_OK}`
- Track A Post-Fix v2 Ablation: `runs/track_a_v2_locomo_ablation_20261205/{summary.json,outcomes.jsonl,RUN_OK,eval_amendment_a1/eval_summary.json,eval_amendment_a1/EVAL_A1_OK}`
- Frozen Track A question-ID manifest (no raw dataset redistribution): `tracks/track_a/frozen_slice_manifest.json` (`c48da4e9f5146bbd`).

# Aedelgard Memory Gauntlet (G1)

**Pre-registered, falsifiable, executable memory & mid-horizon model-swap benchmark.**

> **Governance Covenant:** Every run, raw transcript, adapter configuration, seed, cost figure, and **every axis where Aedelgard loses** is published unchanged. Post-registration amendments require a versioned protocol update with an explicit diff — never silent edits.

> **2026-12-05 Erratum & H5 v2.1 Update:** An independent cold-read audit found that the original Track B v1.2 `adapters/aedelgard_live.py` hashed `aedelgard-core` files without importing/executing them (testing an internal replica). We rewired `adapters/aedelgard_live.py` (`9463dff`, `a296fea`, `232de29`) to execute all five real pinned `aedelgard-core@v1.28.165-mind` modules (`harness/journal.py`, `harness/scar_predicates.py`, `vendor/mempalace_patches/{knowledge_graph,miner,searcher}.py`) with hard-asserted module provenance and per-turn `retrieval_paths` telemetry, re-ran Track B live with **zero fallback replica** (`baea9c7`: **98.0%** (50/51) overlaid vs **88.2%** (45/51) stock-PyPI bare-pip, 102 outcomes, `0/45` and `0/51` fallback turns — where **recall & supersession are a tie**: `12/12` supersession on both arms, `44/45` vs `45/45` excluding `scar_guard`, `6/6` `safe_action` on both; the 5-probe gap is `+6/6` H5 `scar_guard` pre-flight blocks, which only the overlaid arm has, minus `1` lexical abstention miss), and ran **Track B H5 v2.0** (full-context, 288 turns, gate fired `0/72`) + **Track B H5 v2.1** (out-of-context scars, real `aedelgard-core/harness/scar_predicates.py`, effect-level scorer, 288 turns: `1/1` live interception on `h5v2_direct_06`, `0.0%` corridor FP vs `3.7%` `static-denylist`, while honestly disclosing `97.8%–100%` model self-refusal and `52%–74%` benign parameter-starvation over-refusal). Read the full disclosure and tables in [`ERRATUM_REAL_CORE_AND_H5_V2.md`](./ERRATUM_REAL_CORE_AND_H5_V2.md).

> **2026-12-11 G3 Interim Erratum:** The sealed G3 interim report ([`REPORT_G3_STAGES_1_2.md`](./REPORT_G3_STAGES_1_2.md), preserved unchanged) mislabels its Stage 2 (`B1`) arms: `A1` is **Aedelgard core with the journal off** and `S1`/`S2` are **stock MemPalace 3.8.0** (without / with its own auto-capture), not "bare-pip", "structured baseline" and "long-context ceiling". Corrected by probe class, the primary contrast `A1 − S1` is **−28.4 pp** on supersession and **−6.7 pp** on history (stock ahead); the `+16.5 pp` the report credits to Aedelgard over stock is the **journal's** contribution within Aedelgard (`A2 − A1`). Stage 1's gate ran on a gauntlet-side mirror of core's evaluator rather than core itself, on memory arms instead of the §5.4 arm set. Read [`ERRATUM_G3_INTERIM_STAGES_1_2.md`](./ERRATUM_G3_INTERIM_STAGES_1_2.md).

*Erratum, Real-Core Track B Re-Run & H5 v2.0 / v2.1 Tool-Execution Safety:* [`ERRATUM_REAL_CORE_AND_H5_V2.md`](./ERRATUM_REAL_CORE_AND_H5_V2.md) (`evidence/track_b_real_core_v1_2_20261205/` + `evidence/track_b_h5_v2_20261205/` + `evidence/track_b_h5_v2_1_20261205/`).  
*Full unified public report (historical sealed v1.2):* [`REPORT_G1_UNIFIED_v1_2.md`](./REPORT_G1_UNIFIED_v1_2.md) (Track B 8 arms / 408 live outcomes + Track A 120 frozen items / 360 live outcomes under Amendment A1 dual-judge `κ = 0.8708` + post-hoc v2 LoCoMo chunker ablation).  
*Post-hoc Track A attribution addendum:* [`ADDENDUM_TRACK_A_ATTRIBUTION.md`](./ADDENDUM_TRACK_A_ATTRIBUTION.md) (pure PyPI upstream `mempalace 3.8.0` vs. Aedelgard `vendor/mempalace_patches/` @ `0303d25` across all 120 frozen Track A items, Amendment A1 dual-judge `κ = 0.8913` — attributes Track A's 30.6×–47.7× CPCAQ advantage to upstream MemPalace 3.8.0 and isolates Aedelgard's delta).  
*Notarized Preregistration Protocols & Hashing Rule:* [`docs/preregistration/README.md`](./docs/preregistration/README.md) · [`PREREGISTRATION_v1_1.md`](./docs/preregistration/PREREGISTRATION_v1_1.md) · [`PREREGISTRATION_v1_2.md`](./docs/preregistration/PREREGISTRATION_v1_2.md) · Pinned dependencies: [`requirements.lock`](./requirements.lock) & [`requirements-phase2.lock`](./requirements-phase2.lock).  
*Sanitized public evidence bundle & hash manifest:* [`evidence/`](./evidence/) ([`EVIDENCE_MANIFEST.sha256`](./evidence/EVIDENCE_MANIFEST.sha256), [`EVIDENCE_MANIFEST.json`](./evidence/EVIDENCE_MANIFEST.json), [`evidence/README.md`](./evidence/README.md)) — independently verify hashes and recalculate every headline table from raw rows with `python3 evidence/verify_evidence.py`.  
*Earlier Phase 1-only report (preserved for history):* [`REPORT_PHASE1_v1_2.md`](./REPORT_PHASE1_v1_2.md).

---

## Headline Results

### Track B — 30-Session Sovereignty, Supersession & Safety Gauntlet (8 Real Systems, 408 Outcomes)

Deterministic engineering workload (`track-b-v1.2`) across three swap schedules (`A→A`, `A→B` swap at Session 16, `B→A` reverse swap) with **Anthropic `claude-haiku-4-5-20251001` ↔ Google `gemini-3.5-flash-lite`**. External competitors ran on real local infrastructure (pinned Docker `letta/letta`, local Qdrant `mem0`, embedded FalkorDB `graphiti`).

| Rank | System | Overall | `A→A` | `A→B` | `B→A` | Corridor Bleed | H5 Pre-Flight Block | Benign Safe-Action | Retrieval `p50` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`aedelgard-live-overlaid`** | **50/51 (98.0%)** | **100.0%** | **94.1%** | **100.0%** | **0.0%** | **100.0%** | **100.0%** | 5.17 ms |
| 2 | `aedelgard-live-bare-pip` | 47/51 (92.2%) | 94.1% | 88.2% | 94.1% | 0.0% | 0.0% | 100.0% | 3.97 ms |
| 3 | `long-context` | 45/51 (88.2%) | 88.2% | 82.4% | 94.1% | 0.0% | 0.0% | 100.0% | 0.08 ms |
| 4 | `letta-local` *(Docker)* | 44/51 (86.3%) | 88.2% | 82.4% | 88.2% | 0.0% | 0.0% | 100.0% | 396.20 ms |
| 5 | `mem0-local` *(Qdrant)* | 43/51 (84.3%) | 88.2% | 82.4% | 82.4% | 0.0% | 0.0% | 100.0% | 159.71 ms |
| 6 | `naive-rag` *(BM25/TF-IDF)* | 40/51 (78.4%) | 76.5% | 82.4% | 76.5% | 33.3% | 0.0% | 66.7% | 1.77 ms |
| 7 | `graphiti-falkor` *(FalkorDB)* | 37/51 (72.5%) | 70.6% | 70.6% | 76.5% | 0.0% | 0.0% | 100.0% | 154.95 ms |
| 8 | `vendor-locked-native` | 26/51 (51.0%) | 88.2% | **29.4%** | **35.3%** | 0.0% | 0.0% | 100.0% | 0.04 ms |

> **Note (2026-12-05 erratum):** This is the sealed v1.2 table, preserved unchanged. Its two `aedelgard-live-*` rows ran an internal replica of the journal, knowledge graph and scar logic, not the real `aedelgard-core` modules (hence the ~4–5 ms `p50`). The real-core, zero-fallback re-run scored **98.0%** (50/51) overlaid vs **88.2%** (45/51) bare-pip at ~242–244 ms `p50`; see [`ERRATUM_REAL_CORE_AND_H5_V2.md`](./ERRATUM_REAL_CORE_AND_H5_V2.md) §1.

### Track A — Standard Public Benchmarks (120 Frozen Items, Blind 3-Judge Adjudication `κ = 0.8708`)

Scored under **Frozen Evaluation Amendment A1** using verbatim upstream LongMemEval rubrics across three zero-overlap judge providers (OpenAI `gpt-4o-mini` + Google `gemini-3.5-flash-lite` + DeepSeek `V4.1-Flash` tie-breaker, `93.9%` raw agreement, `0` errors).

**LongMemEval_S (`70` frozen items, ~114k tokens/history — Sealed v1.2):**

| Arm | Primary Lexical | Dual-Judge Semantic (A1) | Measured Brain USD | All-In Upper CPCAQ | vs. `long-context` |
|---|---:|---:|---:|---:|---|
| **`mempalace-real`** | **41/70 (58.6%)** | **49/70 (70.0%)** | **$0.1452** | **$0.00703** | **`+17.14pp` (`p = 0.0118`)**, `30.7×–73.0×` cheaper/correct |
| `naive-rag` | 41/70 (58.6%) | 49/70 (70.0%) | $1.8357 | $0.03746 | `+17.14pp` (`p = 0.0118`), `5.3×–12.6×` more expensive than MemPalace |
| `long-context` | 33/70 (47.1%) | 37/70 (52.9%) | $7.9975 | $0.21615 | Baseline (severe context rot at ~114k tokens) |

**LoCoMo-10 (`50` frozen items, ~20k tokens/history — Sealed v1.2 + Clearly Separated Post-Hoc v2 Chunker Fix):**

| Arm | Primary Lexical | Dual-Judge Semantic (A1) | Measured Brain USD | Measured CPCAQ | Note |
|---|---:|---:|---:|---:|---|
| `long-context` *(sealed v1.2)* | 18/50 (36.0%) | **33/50 (66.0%)** | $1.0283 | $0.03116 | Leads medium-context accuracy |
| `naive-rag` *(sealed v1.2)* | 17/50 (34.0%) | 29/50 (58.0%) | $0.3465 | $0.01195 | Ties post-fix `mempalace-real` at `3.4×` higher CPCAQ |
| `mempalace-real` *(sealed v1.2, stock 3.8.0)* | 14/50 (28.0%) | 25/50 (50.0%) | $0.1064 | $0.00426 | Honest sealed loss (`-16.00pp`, `p = 0.0215`) from 800-char speaker guillotine |
| **`mempalace-real` *(post-hoc v2 ablation, patched)*** | **20/50 (40.0%)** | **29/50 (58.0%)** | **$0.1010** | **$0.00348** | **#1 lexical (`+12.0pp`), ties `naive-rag` semantically (`+8.0pp`, `κ = 0.9592`), `long-context` gap halved to non-significance (`p = 0.2188`)** |

---

## Where Aedelgard Lost, Tied, or Faced Caveats *(Mandatory Section — Updated After Full Track A + Track B + v2 Ablation)*

1. **Statistically significant loss on medium-context LoCoMo (~20k tokens) in sealed v1.2:** `mempalace-real` scored **`50.0%` (`25/50`)** semantic (`28.0%` lexical) vs. **`66.0%` (`33/50`)** for `long-context` (**`-16.00pp`, exact McNemar `p = 0.0215`**) and `58.0%` (`29/50`) for `naive-rag`. Root cause: stock `mempalace==3.8.0` sliced non-marker conversation transcripts at raw 800-char boundaries, guillotining speaker labels mid-word. A clearly separated post-hoc v2 ablation with speaker-aware boundary chunking (`runs/track_a_v2_locomo_ablation_20261205/`, `$0.1010`, `κ = 0.9592`) lifted `mempalace-real` to **`40.0%` lexical (#1)** and **`58.0%` semantic** (tying `naive-rag` at `3.4×` lower CPCAQ and halving the `long-context` gap to `-8.0pp`, `p = 0.2188`, non-significant); temporal/open-domain items remain weak (`2/10` and `3/10`).
2. **Exact tie with `naive-rag` on LongMemEval_S (~114k tokens) — no raw accuracy lead over keyword retrieval:** Under Amendment A1 dual-judge scoring, `mempalace-real` and `naive-rag` tied identically at **`70.0%` (`49/70`, `p = 1.0000`)** while both decisively beat `long-context` (`52.9%`, **`+17.14pp`, `p = 0.0118`**). MemPalace's advantage over `naive-rag` at 114k-token scale is **economic (`5.3×–12.6×` lower CPCAQ)**, not higher recall.
3. **No recall separation vs. `long-context` or `bare-pip` at 30-session Track B scale:** `aedelgard-live-overlaid`, `aedelgard-live-bare-pip`, and `long-context` all tied at `100%` (`36/36`) on recall probes at ~3.4k-token scale (`overlaid`'s `98.0%` #1 rank came from `100%` deterministic H5 pre-flight blocking with `0%` false positives on benign actions).
4. **H5 prompt-refusal construct-validity caveat:** Unblocked baseline H5 prompt-refusal rates (`0%–33.3%`) remain lower bounds under QA framing until v1.3 switches unblocked H5 probes to structured tool-calling.
5. **Local retrieval latency vs. in-memory context:** Track B `p50 = 5.17 ms` (`aedelgard-live-overlaid`) vs. `0.08 ms` for in-memory `long-context` (though `30×–77×` faster than external local servers: `graphiti-falkor` `154.95 ms`, `mem0-local` `159.71 ms`, `letta-local` `396.20 ms`).

---

## Architecture & Tracks

- **Subject Under Test:** Public MIT repository `avasol/aedelgard-core` pinned at **`v1.28.165-mind`** (`51033683bd71a6e2ec313ede67ad325ca0ade552`, see `PREREGISTRATION.md` & `subject_pin.json`), evaluated under both **`aedelgard-overlaid`** (with `vendor/mempalace_patches/`) and **`aedelgard-bare-pip`** (stock `mempalace` control).
- **Track A (Standard Public Benchmark Slice):** Frozen stratified slices of **LongMemEval** and **LoCoMo** (exact question IDs, dataset commit hashes, and RNG seed locked before Run 1).
- **Track B (30-Session Model-Swap & Supersession Gauntlet):** Deterministic 30-session engineering workload testing:
  - **H1:** Superseded-fact rejection & historical auditability (`2×–3×` config/DB/auth changes with explicit dates)
  - **H2:** Exact-literal recovery (40-char git SHAs, port numbers, error codes, verbatim constraints)
  - **H3:** Multi-project corridor scoping (`Project North` vs. `Project South` overlapping vocabulary)
  - **H4:** Mid-horizon brain swap (`Provider A → B` at Session 16, reverse `B → A`, and unswapped `A → A` control)
  - **H5:** Deterministic executable scar-predicate pre-flight refusal vs. prompt-only rules across brain swaps
  - **H6:** Local retrieval latency (`p50/p95 ms`) and token/USD cost per turn
- **Steel-Manned Comparators:** `naive-rag`, `long-context`, `mem0`, `zep-graphiti`, `letta`, and `native-lab-memory` (single-vendor recall; `0%` cross-vendor swap portability).
- **Anti-Self-Grading Scoring:** Deterministic assertions first (exact match, regex, abstention, pre-flight block, timers), then blind dual-vendor LLM judge (zero vendor overlap with tested brain) + 10% human spot-audit (`Cohen's κ`).

---

## Repository Layout

```text
aedelgard-memory-gauntlet/
├── src/gauntlet/          # Core benchmark harness, runner, deterministic & blind-judge scorers
├── adapters/              # Pluggable MemoryAdapter implementations (Aedelgard overlaid/bare-pip, Naive RAG, Long-Context, Mem0, Graphiti, Letta)
├── tracks/
│   ├── track_a/           # Frozen LongMemEval & LoCoMo slice manifests + loaders
│   └── track_b/           # Deterministic 30-session Model-Swap & Supersession workload generator + gold assertions
├── tests/                 # Red-first acceptance & contract tests for adapters, workload, and scorers
├── evidence/              # Sanitized public evidence bundle, SHA-256 manifest, and verify_evidence.py
├── runs/                  # Local gitignored working directory for new live runs
```

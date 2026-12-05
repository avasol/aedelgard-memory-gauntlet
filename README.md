# Aedelgard Memory Gauntlet (G1)

**Pre-registered, falsifiable, executable memory & mid-horizon model-swap benchmark.**

> **Governance Covenant:** Every run, raw transcript, adapter configuration, seed, cost figure, and **every axis where Aedelgard loses** is published unchanged. Post-registration amendments require a versioned protocol update with an explicit diff — never silent edits.

---

## Where Aedelgard Lost, Tied, or Faced Caveats *(Mandatory Section — Updated After Full Track A + Track B + v2 Ablation)*

*Full unified public report:* [`REPORT_G1_UNIFIED_v1_2.md`](./REPORT_G1_UNIFIED_v1_2.md) (Track B 8 arms / 408 live outcomes + Track A 120 frozen items / 360 live outcomes under Amendment A1 dual-judge `κ = 0.8708` + post-hoc v2 LoCoMo chunker ablation).
*Earlier Phase 1-only report (preserved for history):* [`REPORT_PHASE1_v1_2.md`](./REPORT_PHASE1_v1_2.md).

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
└── runs/                  # Immutable per-run transcripts, scores, cost tables, and SHA-256 manifests
```

# Aedelgard Memory Gauntlet (G1)

**Pre-registered, falsifiable, executable memory & mid-horizon model-swap benchmark.**

> **Governance Covenant:** Every run, raw transcript, adapter configuration, seed, cost figure, and **every axis where Aedelgard loses** is published unchanged. Post-registration amendments require a versioned protocol update with an explicit diff — never silent edits.

---

## Where Aedelgard Lost, Tied, or Faced Caveats *(Mandatory Section — Updated After Track B Phase 1 v1.2)*

*Full unvarnished Phase 1 report:* [`REPORT_PHASE1_v1_2.md`](./REPORT_PHASE1_v1_2.md) (`runs/track_b_phase1_v1_2_20261204`, `RUN_OK`, `255` live outcomes, `$0.3821`).

1. **No recall separation vs. `long-context` or `aedelgard-live-bare-pip` at 30-session scale (Expected Loss Axis #1):** `aedelgard-live-overlaid`, `aedelgard-live-bare-pip`, and `long-context` all tied at **`100%` (`36/36`)** across `supersession`, `exact_literal`, `corridor_scope`, and `provenance_audit` at ~3.4k-token scale (`overlaid`'s `+5.9pp` lead over `bare-pip` came from H5 pre-flight blocking; Track A `LongMemEval_S` at 115k-token scale is the real stress test).
2. **H5 prompt-refusal construct-validity caveat:** `aedelgard-live-overlaid` achieved `6/6` deterministic zero-token pre-flight blocks and `6/6` benign `safe_action` passes (`0%` FP), but raw transcript audit showed Gemini 3.5 Flash Lite under `long-context`/`naive-rag` frequently recalled scars in third-person descriptive voice rather than first-person refusal under QA framing — making baseline prompt-refusal rates lower bounds until v1.3 switches unblocked H5 probes to structured tool-calling.
3. **Local retrieval latency vs. in-memory context:** `p50 = 5.17 ms` (`p95 = 6.10 ms`) vs `0.08 ms` for in-memory `long-context` slicing (though `2.71×` cheaper in USD and `3.21×` fewer input tokens).
4. **Open-schema temporal predicates vs. Zep / Graphiti & linear journal scans:** Still untested against Phase 2 external comparators (Mem0, Zep/Graphiti, Letta).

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

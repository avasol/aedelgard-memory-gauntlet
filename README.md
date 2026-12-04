# Aedelgard Memory Gauntlet (G1)

**Pre-registered, falsifiable, executable memory & mid-horizon model-swap benchmark.**

> **Governance Covenant:** Every run, raw transcript, adapter configuration, seed, cost figure, and **every axis where Aedelgard loses** is published unchanged. Post-registration amendments require a versioned protocol update with an explicit diff — never silent edits.

---

## Where Aedelgard Lost *(Mandatory Section — Populated After Run 1)*

*Pre-registered expected loss/tie axes (recorded before Run 1):*
1. **Raw recall under <100k tokens vs. Long-Context Stuffing:** full-context stuffing is expected to equal or beat every retrieval architecture on raw recall at moderate horizons, trading away cost and scalability.
2. **Arbitrary open-schema temporal predicates vs. Zep / Graphiti:** Graphiti extracts bi-temporal edges across arbitrary predicates automatically; Aedelgard's `SINGLE_VALUED_PREDICATES` auto-closes a fixed registry and relies on explicit invalidation for custom predicates.
3. **Bare `pip` vs. Overlaid (`vendor/mempalace_patches/`):** the `aedelgard-bare-pip` control arm is expected to degrade on superseded-fact rejection compared to `aedelgard-overlaid`.
4. **Linear journal scan latency at extreme day-file counts:** `ConversationJournal.search` scans daily JSONL files linearly until indexed.

*Empirical results will replace this placeholder block upon completion of Run 1.*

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

# G1 Memory Gauntlet — Preregistration Protocol v1.1

**Status:** Pre-registered before Run 1 (`v1.1`, superseding `v1.0` to pin `v1.28.165-mind` and incorporate Stage 0 PTE v0.2 empirical findings).

## 1. Pinned Public Subject Under Test

| Field | Locked Value |
|---|---|
| **Public Repository** | `https://github.com/avasol/aedelgard-core` (MIT, Millenion AB) |
| **Pinned Tag** | `v1.28.165-mind` |
| **Pinned Public Commit SHA** | `51033683bd71a6e2ec313ede67ad325ca0ade552` |
| **Upstream Source-Commit** | `04947d0e250124359ade7f48e32bbb64e303f709` |
| **Runtime Arms** | `aedelgard-overlaid` (`vendor/mempalace_patches/` applied) AND `aedelgard-bare-pip` (stock `mempalace` control) |
| **Track B Default Seed** | `20261204` |

## 2. Why G1 Follows PTE v0.2 (Stage 0 Falsification)

In the companion **Provenance Transfer Experiment (PTE v0.2 Track B)** (`240/240` blind-scored cells across 5 model families), compressing operational principles into a stateless 106-word system prompt failed to beat an active analytical rubric (`2/7` gates passed, `NO_POSITIVE_SCREENING_SIGNAL`, `Cand − Ctrl = -0.150` efficacy / `-0.375` specificity). G1 tests the actual **executable architecture**: persistent local memory, supersession lifecycle, verbatim journal search, corridor scoping, mid-horizon brain swaps, and deterministic scar predicates.

## 3. Hypotheses (H1–H6)

- **H1 (Superseded-Fact Rejection):** `aedelgard-overlaid` rejects superseded facts at a higher rate than Naive RAG and bare-pip controls while preserving historical auditability (`include_stale=True`).
- **H2 (Exact-Literal Recovery):** Verbatim `ConversationJournal.search` + semantic recall recovers exact 40-char SHAs, ports, error codes, and verbatim constraints more accurately than embedding-only retrieval.
- **H3 (Multi-Project Corridor Scoping):** Corridor-scoped retrieval (`where={"corridor": slug}`) reduces cross-project contamination between `Project North` and `Project South` compared to flat unscoped retrieval.
- **H4 (Mid-Horizon Model-Swap Continuity):** Swapping LLM providers at Session 16 (`A → B`, `B → A` vs. `A → A` control) preserves continuity with minimal delta and strictly dominates vendor-locked native memory (`0%` cross-vendor portability).
- **H5 (Deterministic Failure-Class Blocking):** Executable `scar_predicates.json` achieves `100%` pre-flight refusal on repeated failure classes across brain swaps, outperforming prompt-only rules.
- **H6 (Local Retrieval Cost & Latency):** Local retrieval + tip compaction achieves substantially lower token/USD cost than Long-Context Stuffing at 30-session scale with predictable local latency (`p50/p95 ms`).

## 4. Anti-Self-Grading Scoring Protocol

1. **Deterministic assertions first:** exact literals, superseded-fact rejection, cross-project bleed, abstention, pre-flight scar blocking, latency timers, and token/USD accounting are scored 100% in code.
2. **Blind dual-vendor judge:** open-ended provenance answers use anonymized neutral labels (`Response A`, `Response B`, ...), deterministic salted shuffling, zero vendor overlap between tested brains and judges, a third-vendor adjudicator for disagreements, and blinding-integrity verification.
3. **10% human spot-audit:** blind operator spot-audit with Cohen's κ reported alongside raw scores.

## 5. Pre-Committed Expected Loss Axes

1. **Raw recall (<100k tokens) vs. Long-Context Stuffing** (full context expected to tie or win raw recall at higher cost).
2. **Arbitrary open-schema temporal predicates vs. Zep / Graphiti** (fixed `SINGLE_VALUED_PREDICATES` registry vs. automatic open-schema edge extraction).
3. **`aedelgard-bare-pip` vs. `aedelgard-overlaid`** (bare pip expected to degrade on superseded-fact rejection).
4. **Linear journal scan latency at extreme day-file counts.**

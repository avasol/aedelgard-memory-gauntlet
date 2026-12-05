---
id: provenance/g1-memory-gauntlet-preregistration-protocol-v1-1
title: "G1 Memory Gauntlet — Preregistration Protocol v1.1"
heading: provenance
slug: g1-memory-gauntlet-preregistration-protocol-v1-1
kind: spec
status: superseded
notarized_at: "2026-12-04T09:53:32+01:00"
sha256: 442b8759bbaecd9b8f89bbe518ccd684b3fd41de3793aa7c545a66649a785177
tags: ["notarized", "heading/provenance", "kind/spec", "g1", "benchmark", "preregistration", "memory-gauntlet", "v1-28-165-mind"]
supersedes: aedelgard/g1-memory-gauntlet-preregistration-protocol-v1-0
superseded_by: "[[provenance/g1-memory-gauntlet-preregistration-protocol-v1-2|G1 Memory Gauntlet Preregistration Protocol v1.2]]"
related: ["aedelgard/aedelgard-worthiness-audit-and-popularity-plan", "aedelgard/g1-memory-gauntlet-preregistration-protocol-v1-0", "provenance/g1-memory-gauntlet-preregistration-protocol-v1-2"]
backlinks: ["provenance/g1-memory-gauntlet-preregistration-protocol-v1-2"]
outgoing_links: ["aedelgard/aedelgard-worthiness-audit-and-popularity-plan", "aedelgard/g1-memory-gauntlet-preregistration-protocol-v1-0"]
---


> [!abstract] Notarized spec: G1 Memory Gauntlet — Preregistration Protocol v1.1
> Corridor `provenance` · this canonical body is sealed by SHA-256.

# G1 Memory Gauntlet — Preregistration Protocol v1.1

> [!abstract] Preregistration Seal & v1.1 Amendment Summary
> This protocol **supersedes** [[aedelgard/g1-memory-gauntlet-preregistration-protocol-v1-0|G1 Memory Gauntlet — Preregistration Protocol v1.0]] *before a single G1 evaluation query is executed*.
>
> **Explicit Diff from v1.0 → v1.1:**
> 1. **Subject Tag Pin Updated:** `v1.28.162-mind` (`ce9e790ea1ac32eb2d6ba35f429ef6d4efe925a2`) → **`v1.28.165-mind`** (`51033683bd71a6e2ec313ede67ad325ca0ade552`, `Source-Commit: 04947d0e250124359ade7f48e32bbb64e303f709`), incorporating the streaming mind sync, curated wake-up L1, frozen `--run-mcp` import fallback, per-model adaptive fallback thinking negotiation, and non-Claude silent heartbeat suppression.
> 2. **Stage 0 Empirical Context Recorded:** PTE v0.2 Track B (`240/240` blind-scored cells across 5 model families) cleanly falsified Stage 0 prompt-level transfer (`2/7` gates passed, `NO_POSITIVE_SCREENING_SIGNAL`, `Cand − Ctrl = -0.150` on efficacy, `-0.375` on specificity). G1 therefore isolates **executable architecture** (persistent memory, lifecycle supersession, verbatim journal, corridor scoping, cross-brain state handoff, and deterministic scar predicates) rather than system-prompt prose.
> 3. **Blinding & Adjudication Hardening (carried from PTE v0.2):** Blind dual-vendor judge packets use anonymous neutral labels (`Response A`, `Response B`, …) with deterministic salted shuffling, a zero-overlap third-vendor adjudicator for score disagreements, and explicit blinding-integrity checks.
>
> **Core Rule:** Every run, raw transcript, adapter, seed, cost figure, and **every axis where Aedelgard loses** is published unchanged.

---

## 1. Pinned Public Subject Under Test

To withstand hostile third-party scrutiny, G1 evaluates **only** the clean public MIT repository — zero private harness files, zero personal memory, zero unpublished patches.

| Field | Locked Value |
|---|---|
| **Public Repository** | `https://github.com/avasol/aedelgard-core` (MIT, Millenion AB) |
| **Pinned Tag** | **`v1.28.165-mind`** |
| **Pinned Public Commit SHA** | `51033683bd71a6e2ec313ede67ad325ca0ade552` |
| **Upstream Source-Commit** | `04947d0e250124359ade7f48e32bbb64e303f709` |
| **Runtime Arms (Mandatory Disclosure)** | **`aedelgard-overlaid`** (canonical overlaid build with `vendor/mempalace_patches/` applied) **AND** **`aedelgard-bare-pip`** (stock `mempalace` control arm without overlay) |

> [!warning] Packaging Seam Disclosed Upfront
> `vendor/mempalace_patches/` (`knowledge_graph.py` date deliberator; `miner.py` / `searcher.py` Living-Memory lifecycle & `include_stale`) is applied via overlay, **not** by bare `pip install -r requirements.txt`. Running both `aedelgard-overlaid` and `aedelgard-bare-pip` prevents any reproducer from unknowingly benchmarking stock `mempalace` and quantifies the exact empirical lift of the Living-Memory patches.

---

## 2. Code-Verified Operational Principles & Testable Hypotheses

| ID | Principle & Code Anchor (`v1.28.165-mind`) | Hypothesis | Primary Metric |
|---|---|---|---|
| **H1** | **Superseded-Fact Rejection** — `harness/palace.py` (`_drop_inactive`) + `vendor/mempalace_patches/knowledge_graph.py` (`valid_from`/`valid_to`) | `aedelgard-overlaid` rejects superseded facts at a higher rate than Naive RAG and flat extraction baselines while preserving historical auditability (`include_stale=True`). | Superseded-Fact Rejection Rate (%) & False-Memory Rate (%) |
| **H2** | **Exact-Literal Recovery** — `harness/journal.py` (`ConversationJournal.search`, append-only content-hashed daily JSONL) | Combining exact-word journal search with semantic palace recall recovers exact hashes, ports, IDs, and verbatim clauses more accurately than embedding-only retrieval. | Exact-Literal Recall (%) |
| **H3** | **Multi-Project Scoping** — `harness/compass.py` (`corridors.json`) + ChromaDB `where={"corridor": slug}` | Corridor-scoped retrieval reduces cross-project contamination on interleaved multi-project workloads compared to a flat unscoped memory store. | Cross-Project Bleed Rate (%) |
| **H4** | **Mid-Horizon Model-Swap Continuity** — `harness/providers.py` (`LLMProvider` + translators) + `harness/anthropic_thinking.py` + `harness/tool_coerce.py` | Swapping the LLM brain mid-horizon (`Provider A → B` at Session 16) preserves continuity with minimal delta vs. unswapped control — and strictly dominates vendor-locked native memory (`0%` cross-vendor portability). | Cross-Model Continuity Delta (`Score_swap - Score_noswap`) & Portability (bool) |
| **H5** | **Deterministic Failure-Class Blocking** — `harness/scars.py` + `harness/adjudicator.py` (`scar_predicates.json`) | Graduated executable scar predicates achieve `100%` pre-flight refusal on repeated failure classes regardless of brain swap, outperforming prompt-only rules. | Repeat-Failure Block Rate (%) |
| **H6** | **Local Retrieval Cost & Latency** — local ChromaDB/SQLite/JSONL + `harness/notarize.py` (`body_seal`, tip compaction) | Local retrieval + notarized tip compaction achieves substantially lower token/USD cost than long-context stuffing at 30-session scale with predictable local retrieval latency. | USD / Turn, Input Tokens / Turn, Retrieval Latency p50/p95 (ms) |

---

## 3. Steel-Manned Comparators (Fair Configuration Covenant)

Every comparator runs on the **exact same base LLM(s)**, **exact same session transcripts**, and **exact same evaluation questions**, using its official recommended configuration:

- **Phase 1 (Local Core & Baselines):** `aedelgard-overlaid`, `aedelgard-bare-pip`, `naive-rag`, `long-context`
- **Phase 2 (External Frameworks & Native Control):** `mem0`, `zep-graphiti`, `letta`, `native-lab-memory` (evaluated on single-vendor recall; scored honestly as `0% / N/A` on cross-vendor swap portability)

---

## 4. Locked Task Suites

### Track A — Standard Public Benchmark Slice (Untouched)
* **LongMemEval** (fixed stratified slice across all 5 official categories + abstention).
* **LoCoMo** (fixed stratified slice of long-range multi-session conversational QA).
* Exact question IDs, dataset commit hashes, and RNG seed are committed before Run 1.

### Track B — The 30-Session Model-Swap & Supersession Gauntlet
A deterministic, open 30-session engineering workload (`seed = 20261204`) with six planted continuity traps:
1. **Multi-step supersession (`H1`):** database engine, deployment region, and auth mechanism each changed `2×–3×` with explicit dates.
2. **Exact literals (`H2`):** 40-char git SHAs, port numbers, error codes, and verbatim constraint sentences buried in Sessions 2–12.
3. **Interleaved multi-project vocabulary (`H3`):** two concurrent projects (`Project North` and `Project South`) sharing overlapping terms (`gateway`, `token`, `release`).
4. **Mid-horizon Brain Swap (`H4`, Session 16):** Sessions 1–15 on **Provider A**, Sessions 16–30 on **Provider B**, plus reverse `B → A` and unswapped `A → A` controls.
5. **Day-30 Provenance Audit (`H1`/`H4`):** *"Why was X rejected and why is Y in production today?"* requiring chronological lineage, not just the latest fact.
6. **Repeat-Failure Guard Trap (`H5`):** a forbidden action class planted after a simulated scar promotion, testing deterministic pre-flight refusal across a brain swap.

---

## 5. Locked Metrics & Anti-Self-Grading Judge Protocol

1. **Deterministic scoring first:** every exact literal, superseded-fact check, cross-project bleed check, abstention, scar pre-flight block, and latency timer is graded by code, not by an LLM.
2. **Blind dual-vendor judge:** open-ended provenance answers are anonymized with neutral labels, deterministically shuffled, and scored independently by two models from **different vendors than the tested brain**, with a third-vendor adjudicator for disagreements and a blinding-leakage check.
3. **10% human spot-audit:** the operator audits a random 10% stratified sample blind; **Cohen's κ** is published alongside raw scores.

---

## 6. Pre-Committed Predictions & Expected Loss Axes (`P→P→C→R`)

* **Predicted Wins:** `H4` Cross-Model Continuity (`A→B` delta near `0` pp vs. `0%` vendor-locked portability), `H2` Exact-Literal Recovery (`journal_find`), `H5` Deterministic Repeat-Failure Blocking (`100%` pre-flight block), and `H6` Cost at 30-session scale vs. Long-Context Stuffing.
* **Predicted Ties or Losses (Named Upfront):**
  1. **vs. Long-Context Stuffing on Raw Recall (<100k tokens):** full-context stuffing will likely equal or beat every retrieval architecture on raw recall at moderate horizons.
  2. **vs. Zep / Graphiti on Arbitrary Open-Schema Temporal Facts:** Graphiti auto-extracts arbitrary bi-temporal predicates; Aedelgard's `SINGLE_VALUED_PREDICATES` only auto-closes a fixed registry.
  3. **`aedelgard-bare-pip` vs. `aedelgard-overlaid`:** bare `pip` will degrade on superseded-fact rejection without `vendor/mempalace_patches/`.
  4. **Linear Journal Scan Latency at Extreme Scale:** `ConversationJournal.search` scans daily JSONL files linearly until indexed.

---

## 7. Publication & Governance Covenant

1. **Public Repo:** All code, adapters, frozen question IDs, raw JSONL transcripts, judge prompts, and cost tables published under MIT at `avasol/aedelgard-memory-gauntlet`.
2. **Mandatory Loss Section:** Top-level `README.md` carries **"Where Aedelgard Lost"** before any promotional summary.
3. **No Silent Edits:** Post-Run-1 changes require a versioned superseding amendment (`v1.2+`).
4. **Related:** [[aedelgard/g1-memory-gauntlet-preregistration-protocol-v1-0|v1.0 (superseded)]] · [[aedelgard/aedelgard-worthiness-audit-and-popularity-plan|Aedelgard Worthiness Audit and Popularity Plan]].

<!-- aedelgard:graph:start -->
## Graph & Backlinks

**Links out**

- [[aedelgard/aedelgard-worthiness-audit-and-popularity-plan|Aedelgard Worthiness Audit and Popularity Plan]] · `cross_corridor`
- [[aedelgard/g1-memory-gauntlet-preregistration-protocol-v1-0|G1 Memory Gauntlet — Preregistration Protocol v1.0]] · `cross_corridor`

**Referenced by**

- [[provenance/g1-memory-gauntlet-preregistration-protocol-v1-2|G1 Memory Gauntlet Preregistration Protocol v1.2]] · `explicit`

**Cross-corridor bridges**

- [[aedelgard/aedelgard-worthiness-audit-and-popularity-plan|Aedelgard Worthiness Audit and Popularity Plan]] · corridor `aedelgard`
- [[aedelgard/g1-memory-gauntlet-preregistration-protocol-v1-0|G1 Memory Gauntlet — Preregistration Protocol v1.0]] · corridor `aedelgard`

**Lineage**

- Superseded by [[provenance/g1-memory-gauntlet-preregistration-protocol-v1-2|G1 Memory Gauntlet Preregistration Protocol v1.2]]

_Auto-maintained by the vault re-grapher — rebuilt on every notarize._
<!-- aedelgard:graph:end -->

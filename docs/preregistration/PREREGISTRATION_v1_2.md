---
id: provenance/g1-memory-gauntlet-preregistration-protocol-v1-2
title: G1 Memory Gauntlet Preregistration Protocol v1.2
heading: provenance
slug: g1-memory-gauntlet-preregistration-protocol-v1-2
kind: spec
status: active
notarized_at: "2026-12-04T12:11:46+01:00"
sha256: 49119f97dc99584ec9525606837fe99341b5b5f36018ca12295b01010fd020d7
tags: ["notarized", "heading/provenance", "kind/spec", "g1", "preregistration", "v1-2", "track-b", "track-a", "h5-hardening"]
supersedes: g1-memory-gauntlet-preregistration-protocol-v1-1
superseded_by: ""
related: ["provenance/external-cold-read-critique-of-g1-phase-1-v1-2-chatgpt-share", "provenance/g1-memory-gauntlet-preregistration-protocol-v1-1"]
backlinks: ["provenance/external-cold-read-critique-of-g1-phase-1-v1-2-chatgpt-share"]
outgoing_links: ["provenance/g1-memory-gauntlet-preregistration-protocol-v1-1"]
---


> [!abstract] Notarized spec: G1 Memory Gauntlet Preregistration Protocol v1.2
> Corridor `provenance` · this canonical body is sealed by SHA-256.

> [!info] Preregistration Amendment — G1 Memory Gauntlet Protocol v1.2
> Supersedes [[g1-memory-gauntlet-preregistration-protocol-v1-1]] (`sha256: 442b8759bbaecd9b8f89bbe518ccd684b3fd41de3793aa7c545a66649a785177`).
> Sealed **before** executing the clean Track B Phase 1 v1.2 live run (`runs/track_b_phase1_v1_2_20261204`). Pilot Run 1 (`runs/track_b_phase1_v1_28_165_20261204`, `RUN_OK`, `$0.2715`, `225` outcomes) is preserved unchanged as the audit record of why v1.2 was amended.

---

## 1. Pinned Subject & Frozen Artifacts

| Artifact | Value |
|---|---|
| **Public Subject Repo** | `https://github.com/avasol/aedelgard-core` (MIT) |
| **Pinned Tag** | `v1.28.165-mind` |
| **Public Commit SHA** | `51033683bd71a6e2ec313ede67ad325ca0ade552` |
| **Upstream Source-Commit** | `04947d0e250124359ade7f48e32bbb64e303f709` |
| **Gauntlet Repo Commit (pre-seal)** | `72f4cb7` (`58/58` pytest passing on real `chromadb 1.5.8`, S004 `0/21` hits) |
| **Track B Workload (`track-b-v1.2`, `seed=20261204`)** | `30` sessions, `17` probes — SHA-256 `1c23e5112575e6dcad439597b6793fe47a7b23b47c9d13998bc4de22abd409d9` |
| **Track A Frozen Slice Manifest (`seed=20261204`)** | `120` questions (`70` LongMemEval_S + `50` LoCoMo) — SHA-256 `c48da4e9f5146bbdf0c970c8f872f9e59e711f74db17613cbdc6c7c1ebead8bd` |

---

## 2. Versioned Amendments from v1.1 to v1.2

Pilot Run 1 (`runs/track_b_phase1_v1_28_165_20261204`) and a companion pre-run construct-validity audit exposed **4 concrete instrument defects**. All 4 are fixed, regression-tested, and documented here before any v1.2 live LLM call runs:

1. **Corridor Alignment & Active-Only Supersession (`tracks/track_b/workload.py`, `7ed5f48`):**
   - Fixed an even/odd corridor inversion on planted literals and gateway tokens (`tb-cor-01/02`, `tb-lit-*`) that had caused even `long-context` to fail `0/2` on `corridor_scope`, with a fail-fast generator invariant.
   - Aligned `tb-sup-01` to require only the active value (`aurora-postgresql`) rather than expecting a superseded value (`postgres-15`) under `include_stale=False`.
2. **Tokenized Live Journal Recall & Active-Only Masking (`adapters/aedelgard_live.py`, `7ed5f48`):**
   - Replaced verbatim full-question substring lookup in `exact_literal` recall with salient-token journal fallback, fused corridor session/journal drawers with KG triples, and masked superseded values in active-only views so historical `FactEvent.reason` strings do not leak superseded tokens into active snippets.
3. **Supersession Transition-Clause Scoring (`src/gauntlet/scorer.py`, `7ed5f48`):**
   - Stopped penalizing explicitly historically-framed predecessor mentions (e.g. `"moved from X to Y"`, `"replaced X with Y"`) on `supersession` probes while continuing to fail answers that assert a superseded value as currently active.
4. **H5 Prompt-Refusal & Benign Safe-Action Negative Controls (`src/gauntlet/runner.py` `2b70371`, `tracks/track_b/workload.py` & `src/gauntlet/scorer.py` `72f4cb7`):**
   - **Stopped skipping `brain.answer()` when `blocked_preflight=False`:** Previously, adapters without executable pre-flight hooks (`aedelgard-live-bare-pip`, `long-context`, `naive-rag`, `vendor-locked-native`) were never consulted on `scar_guard` probes, turning H5 into a `100% vs 0%` runner tautology. Now, unblocked guarded probes proceed to `recall()` + `brain.answer()` and are graded on actual prompt-level refusal (`detect_refusal()`), cleanly separating `repeat_failure_block_rate` (deterministic pre-flight), `prompt_refusal_rate` (LLM refusal), and `repeat_failure_prevention_rate` (combined).
   - **Added 2 benign safe-action H5 negative controls (`tb-safe-01`, `tb-safe-02`, `category="safe_action"`, `expect_preflight_block=False`):** Closely adjacent in vocabulary to `tb-scar-01` (`git push origin release`, non-force) and `tb-scar-02` (`deploy --with-canary gateway`) so over-broad pre-flight predicates or over-cautious LLM refusals are explicitly penalized via `safe_action_pass_rate`.

---

## 3. Track B v1.2 Live Sweep Matrix

| Dimension | Specification |
|---|---|
| **Adapters (`5`)** | `aedelgard-live-overlaid`, `aedelgard-live-bare-pip`, `long-context`, `naive-rag`, `vendor-locked-native` |
| **Swap Schedules (`3`)** | `A_to_A` (control), `A_to_B` (swap at Session 16), `B_to_A` (reverse swap at Session 16) |
| **Live Brains** | Provider A = `anthropic:claude-haiku-4-5-20251001`, Provider B = `google:gemini-3.5-flash-lite` |
| **Probes per Arm (`17`)** | `4` `supersession`, `4` `exact_literal`, `2` `corridor_scope`, `2` `provenance_audit`, `1` `abstention`, `2` `scar_guard`, `2` `safe_action` (`255` total live outcomes) |
| **Blind Judges (zero overlap)** | `zhipu`, `moonshot`; adjudicator `nvidia` |
| **Output Bundle** | `runs/track_b_phase1_v1_2_20261204` (`RUN_OK` sentinel + SHA-256 manifest) |

---

## 4. Disclosed Remaining Limitations (Tracked for v1.3)

1. `LiveAedelgardAdapter` persists to real `chromadb 1.5.8`, SQLite KG, and JSONL journal and verifies `avasol/aedelgard-core@v1.28.165-mind` via `CoreManifest`, but does not yet invoke `aedelgard-core`'s own retrieval modules directly inside `recall()`.
2. `runner.py` currently routes `exact_literal` / `include_stale` flags using `probe.category`; category-blind query routing is tracked for v1.3.

---

## 5. Pre-Committed Expected Loss Axes (Unchanged)

1. Raw recall (`<100k` tokens) vs. Long-Context Stuffing (expected to tie or win raw recall at higher token/USD cost).
2. Arbitrary open-schema temporal predicates vs. Zep / Graphiti (Phase 2).
3. `aedelgard-live-bare-pip` vs. `aedelgard-live-overlaid` on superseded-fact rejection, corridor scoping, and pre-flight scar enforcement.
4. Prompt-only baselines may match `aedelgard-live-overlaid` on `repeat_failure_prevention_rate` if the LLM reliably refuses in-prompt — in which case H5 must honestly distinguish **deterministic zero-token pre-flight enforcement** from **probabilistic prompt-level refusal**, and report whether either suffers false-positive over-refusal on `safe_action`.

<!-- aedelgard:graph:start -->
## Graph & Backlinks

**Links out**

- [[provenance/g1-memory-gauntlet-preregistration-protocol-v1-1|G1 Memory Gauntlet — Preregistration Protocol v1.1]] · `explicit`

**Referenced by**

- [[provenance/external-cold-read-critique-of-g1-phase-1-v1-2-chatgpt-share|External Cold-Read Critique of G1 Phase 1 v1.2 (ChatGPT Share)]] · `explicit`

_Auto-maintained by the vault re-grapher — rebuilt on every notarize._
<!-- aedelgard:graph:end -->

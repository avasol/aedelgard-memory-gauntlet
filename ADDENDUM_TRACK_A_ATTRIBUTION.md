# Addendum: Track A Attribution — Pure Upstream MemPalace 3.8.0 vs. Aedelgard Overlay

**Status:** Post-hoc attribution study (2026-12-05), strictly separated from the sealed Protocol v1.2 report ([`REPORT_G1_UNIFIED_v1_2.md`](REPORT_G1_UNIFIED_v1_2.md), untouched).  
**Evidence bundle:** [`evidence/track_a_attribution_20261205/`](evidence/track_a_attribution_20261205/) (verified by `python3 evidence/verify_evidence.py`, 60/60 SHA-256 `OK`).

---

## 1. Motivation

An external review of the sealed Track A v1.2 results raised a sharp attribution question:

> *Track A's strong economic result primarily concerns the actual MemPalace configuration tested. Aedelgard's incremental contribution beyond upstream MemPalace must be attributed precisely.*

In sealed Track A v1.2 (`evidence/track_a_v1_2_20261204/`), the `mempalace-real` adapter ran with stock upstream `mempalace 3.8.0` `convo_miner.py` (no speaker-aware boundary chunking). In the post-hoc v2 LoCoMo ablation (`evidence/track_a_v2_locomo_ablation_20261205/`), only LoCoMo (50 items) was tested with Aedelgard's patched `convo_miner.py`. Neither run isolated **100% pure PyPI upstream `mempalace 3.8.0`** against **Aedelgard's full `vendor/mempalace_patches/` overlay** side-by-side across all **120 frozen Track A items**.

This addendum executes that exact paired attribution experiment.

---

## 2. Headline Attribution Verdict

1. **Track A's 30.6×–47.7× cost-per-correct-answer (CPCAQ) advantage over `long-context` belongs overwhelmingly to upstream `mempalace 3.8.0` (+ OpenAI `text-embedding-3-small`), NOT to Aedelgard's overlay.** Pure PyPI upstream `mempalace 3.8.0` achieved **65.0% (`78/120`)** dual-judge semantic accuracy at **$0.00324 CPCAQ** (`72.9%` on LongMemEval_S at `$0.00285`; `54.0%` on LoCoMo at `$0.00397`).
2. **On overall Track A semantic accuracy, Aedelgard's overlay (`vendor/mempalace_patches/` @ `0303d25`) is statistically indistinguishable from pure upstream `mempalace 3.8.0`** (`62.5%` vs. `65.0%`, `−2.5 pp`, `+5/−8`, exact two-sided McNemar `p = 0.5811`), while reducing brain input tokens by **14.6%** (`$0.2209` vs. `$0.2525`, CPCAQ `$0.00295` vs. `$0.00324`, `−9.0%`).
3. **Aedelgard's incremental architectural differentiation beyond upstream MemPalace lives primarily in Track B**, not static QA retrieval: Living-Memory lifecycle filtering (`superseded` / `historical` in `searcher.py` and `miner.py`), single-valued knowledge-graph date deliberation (`knowledge_graph.py`), corridor isolation, cross-vendor portability, and scar governance.

---

## 3. Experimental Setup & Module Provenance

Both arms ran in completely isolated Python subprocesses against the identical frozen Track A slice (`tracks/track_a/frozen_slice_manifest.json`, `manifest_sha256 = c48da4e9f5146bbd...`: `70` LongMemEval_S + `50` LoCoMo = `120` items), identical answer brain (`anthropic:claude-haiku-4-5-20251001`), identical embedding model (`text-embedding-3-small`), and identical retrieval cap (`top_k = 8`).

Before ingesting a single session, each subprocess verified the exact loaded file paths, `LIVING-MEMORY` marker presence, and SHA-256 hashes of all four patched `mempalace` modules (recorded in `provenance_check.sanitized.json` inside each arm directory):

| Module | Pure Upstream `mempalace==3.8.0` (`--no-cache` PyPI) | Aedelgard Overlay (`vendor/mempalace_patches/` @ `0303d25`) |
|---|---|---|
| `convo_miner.py` | `eee8db9e2b61...` (`LIVING-MEMORY = False`, 800-char guillotine) | `f5f9d571d249...` (`LIVING-MEMORY = True`, speaker-aware boundary + session-date carry-forward) |
| `searcher.py` | `f7d8c293276f...` (`LIVING-MEMORY = False`) | `109837ffd07e...` (`LIVING-MEMORY = True`, `include_stale` lifecycle filter) |
| `miner.py` | `b674afd8410c...` (`LIVING-MEMORY = False`) | `34e66b913e50...` (`LIVING-MEMORY = True`, lifecycle/provenance metadata) |
| `knowledge_graph.py` | `d63865e0e16f...` (`LIVING-MEMORY = False`) | `e3298529a3a5...` (`LIVING-MEMORY = True`, single-valued date deliberator) |

All `240` paired outcomes (`120 × 2`) were blinded together in one randomized batch and graded under frozen **Evaluation Amendment A1** (`gpt-4o-mini-2024-07-18` + `gemini-3.5-flash-lite`, tie-broken on disagreement by `deepseek-ai/DeepSeek-V4.1-Flash-1017`):
- `blinding_clean = True`, `total_errors = 0`, `EVAL_A1_OK` sealed
- Inter-judge agreement: **`95.0%` raw agreement**, **Cohen's `κ = 0.8913`**, `12/240` tie-breaks
- Measured brain spend: `$0.2525` (upstream stock) + `$0.2209` (Aedelgard overlay) = `$0.4734`; judge evaluation overhead: `$0.0139` (excluded from CPCAQ).

---

## 4. Paired Results

| Scope | Arm | Lexical Acc | Token F1 | Dual-Judge Semantic (A1) | Input Tokens | Brain USD | CPCAQ (USD/correct) | p50 Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **All (120)** | `mempalace-upstream-stock` | 46.7% (56/120) | 0.2234 | **65.0% (78/120)** | 208,788 | $0.2525 | $0.00324 | 1,660 ms |
| **All (120)** | `mempalace-aedelgard-overlay` | **48.3% (58/120)** | **0.2512** | 62.5% (75/120) | **178,220** | **$0.2209** | **$0.00295** | **1,622 ms** |
| | *Paired delta (Overlay − Stock)* | *+1.7 pp (+7/−5, p=0.7744)* | *+0.0278* | *−2.5 pp (+5/−8, p=0.5811)* | *−14.6%* | *−12.5%* | *−9.0%* | *−38 ms* |
| **LongMemEval_S (70)** | `mempalace-upstream-stock` | **60.0% (42/70)** | 0.2400 | **72.9% (51/70)** | 121,785 | $0.1453 | $0.00285 | 1,738 ms |
| **LongMemEval_S (70)** | `mempalace-aedelgard-overlay` | 55.7% (39/70) | **0.2409** | 67.1% (47/70) | **100,165** | **$0.1227** | **$0.00261** | **1,636 ms** |
| | *Paired delta (Overlay − Stock)* | *−4.3 pp (+1/−4, p=0.3750)* | *+0.0009* | *−5.7 pp (+2/−6, p=0.2891)* | *−17.8%* | *−15.5%* | *−8.4%* | *−102 ms* |
| **LoCoMo (50)** | `mempalace-upstream-stock` | 28.0% (14/50) | 0.2001 | 54.0% (27/50) | 87,003 | $0.1072 | $0.00397 | **1,534 ms** |
| **LoCoMo (50)** | `mempalace-aedelgard-overlay` | **38.0% (19/50)** | **0.2657** | **56.0% (28/50)** | **78,055** | **$0.0982** | **$0.00351** | 1,598 ms |
| | *Paired delta (Overlay − Stock)* | *+10.0 pp (+6/−1, p=0.1250)* | *+0.0656* | *+2.0 pp (+3/−2, p=1.0000)* | *−10.3%* | *−8.4%* | *−11.6%* | *+64 ms* |

### Per-Category Semantic Breakdown

| Dataset | Category | n | Upstream Stock (A1) | Aedelgard Overlay (A1) | Delta |
|---|---|---:|---:|---:|---:|
| LongMemEval_S | `temporal-reasoning` | 11 | 6 | **8** | **+2** |
| LongMemEval_S | `single-session-user` | 11 | 10 | 10 | 0 |
| LongMemEval_S | `single-session-preference` | 10 | 2 | 2 | 0 |
| LongMemEval_S | `single-session-assistant` | 10 | **10** | 9 | −1 |
| LongMemEval_S | `multi-session` | 16 | **11** | 9 | −2 |
| LongMemEval_S | `knowledge-update` | 12 | **12** | 9 | −3 |
| LoCoMo | `single-hop` | 10 | 6 | **7** | +1 |
| LoCoMo | `multi-hop` | 10 | 6 | **7** | +1 |
| LoCoMo | `adversarial` | 10 | 9 | 9 | 0 *(lexical: 6 → 9, +3)* |
| LoCoMo | `temporal` | 10 | 2 | 2 | 0 |
| LoCoMo | `open-domain` | 10 | **4** | 3 | −1 |

---

## 5. Engineering Finding: Why the Overlay Helped LoCoMo & Temporal Reasoning, Yet Traded Away LongMemEval_S Coverage

Comparing the two datasets exposed an unexpected, actionable mechanism:

1. **Where the overlay helped:** On multi-speaker LoCoMo dialogues, speaker-aware boundary chunking prevented mid-word / speaker-prefix slicing, raising lexical accuracy by **+10.0 pp** (`28.0% → 38.0%`, F1 `0.2001 → 0.2657`) and semantic accuracy by `+2.0 pp` (`54.0% → 56.0%`). On LongMemEval_S, session-date carry-forward gained **+2** on `temporal-reasoning` (`6/11 → 8/11`).
2. **Where the overlay lost:** On long LongMemEval_S assistant/user turns, breaking early at paragraph/line/sentence boundaries rather than packing up to the `800`-character limit shrank average retrieved chunks by **17.8%** (`121,785 → 100,165` input tokens under the same fixed `top_k = 8` budget). That lost context coverage coincided with **−3** on `knowledge-update` (`12/12 → 9/12`) and **−2** on `multi-session` (`11/16 → 9/16`).
3. **Implication for chunker design:** Under a fixed-`k` retrieval cap, boundary-aware splitting should greedily **pack** multiple complete paragraphs/sentences up to `chunk_size` rather than flushing early on the first natural break — preserving speaker/date hygiene without surrendering 18% of the retrieval window.

---

## 6. Independent Verification

```bash
python3 evidence/verify_evidence.py
```

The zero-dependency verifier checks all `60` SHA-256 digests in `evidence/EVIDENCE_MANIFEST.sha256`, asserts `living_memory_marker` separation on all four `mempalace` modules in `provenance_check.sanitized.json`, and recalculates every table cell above directly from `evidence/track_a_attribution_20261205/paired_outcomes.sanitized.jsonl` and `eval_amendment_a1/eval_outcomes.sanitized.jsonl`.

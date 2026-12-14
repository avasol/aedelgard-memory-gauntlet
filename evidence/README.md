# G1 Memory Gauntlet — Sanitized Public Evidence Bundle

This directory contains the sanitized, hash-manifested experimental evidence for all
runs cited in [`REPORT_G1_UNIFIED_v1_2.md`](../REPORT_G1_UNIFIED_v1_2.md),
[`ADDENDUM_TRACK_A_ATTRIBUTION.md`](../ADDENDUM_TRACK_A_ATTRIBUTION.md),
[`REPORT_PHASE1_v1_2.md`](../REPORT_PHASE1_v1_2.md), and [`README.md`](../README.md),
enabling any external reviewer to independently recalculate every reported statistic
without redistributing third-party benchmark text or leaking local machine paths/secrets.

This manifest and `verify_evidence.py` cover the G1 bundles only. The G3 bundles
(`g3_stage*`) each carry their own `SHA256SUMS.txt`; Stage 3 pass rates are recomputed by
`scripts/recompute_g3_stage3.py`. The G2 bundles (`g2_test*`) have no checksum list yet.

## Quick Independent Verification

From the repository root (zero external dependencies — Python 3 standard library only):

```bash
# 1. Verify SHA-256 integrity of every published evidence file
(cd evidence && sha256sum -c EVIDENCE_MANIFEST.sha256)

# 2. Independently recalculate all Track B (8 arms, 408 outcomes),
#    Track A Sealed v1.2 (120 items x 3 arms = 360 outcomes, Amendment A1),
#    Post-Hoc v2 LoCoMo Ablation (50 items), and Track A Attribution (240 paired outcomes)
python3 evidence/verify_evidence.py
```

## Mapping from Documented `runs/` Paths

Local live runs write to the gitignored `runs/` directory. Each sealed run cited in the
reports is published here under `evidence/<run_id>/`:

| Documented Path in Reports | Published Evidence Bundle | Track & Role | Publication Mode |
|---|---|---|---|
| `runs/track_b_phase1_v1_28_165_20261204/` | `evidence/track_b_phase1_v1_28_165_20261204/` | Track B Pilot Run 1 (Protocol v1.1, 225 outcomes) | Verbatim (MIT synthetic workload); `run_config.sanitized.json` strips local path prefixes |
| `runs/track_b_phase1_v1_2_20261204/` | `evidence/track_b_phase1_v1_2_20261204/` | Track B Phase 1 Sealed (Protocol v1.2, 5 arms, 255 outcomes) | Verbatim (MIT synthetic workload); `run_config.sanitized.json` strips local path prefixes |
| `runs/track_b_phase2_v1_2_20261204_r3/` | `evidence/track_b_phase2_v1_2_20261204_r3/` | Track B Phase 2 Sealed (`mem0-local` + `graphiti-falkor`, 102 outcomes) | Verbatim (MIT synthetic workload); `run_config.sanitized.json` strips local path prefixes |
| `runs/track_b_phase2_v1_2_20261204_letta/` | `evidence/track_b_phase2_v1_2_20261204_letta/` | Track B Phase 2 Sealed (`letta-local`, 51 outcomes) | Verbatim (MIT synthetic workload); `run_config.sanitized.json` strips local path prefixes |
| `runs/track_a_v1_2_20261204/` | `evidence/track_a_v1_2_20261204/` | Track A Sealed v1.2 (120 items x 3 arms = 360 outcomes + Amendment A1) | Dataset text hashed/redacted; all IDs, scores, verdicts, tokens, latencies, and costs verbatim |
| `runs/track_a_v2_locomo_ablation_20261205/` | `evidence/track_a_v2_locomo_ablation_20261205/` | Track A Post-Hoc v2 LoCoMo Chunker Ablation (50 items + Amendment A1) | Dataset text hashed/redacted; all IDs, scores, verdicts, tokens, latencies, and costs verbatim |
| `runs/track_a_attribution_20261205/` | `evidence/track_a_attribution_20261205/` | Track A Attribution: Pure PyPI Upstream `mempalace 3.8.0` vs. Aedelgard Overlay (`0303d25`, 120 × 2 = 240 paired outcomes + Amendment A1) | Dataset text hashed/redacted; module provenance SHA-256 checks + all IDs, scores, verdicts, tokens, latencies, and costs preserved |

## Sanitization & Dataset Redistribution Policy

1. **Track B (100% synthetic workload):** `outcomes.jsonl`, `scores.jsonl`, `summary.json`,
   `manifest.json`, `RUN_OK`, and `blind_judge_packets.json` contain zero third-party dataset
   text and are published **byte-for-byte verbatim** matching the `manifest_sha256` hashes
   cited in the reports. Only `run_config.sanitized.json` strips local filesystem prefixes.
2. **Track A (LongMemEval_S + LoCoMo CC-BY-NC-4.0):** To respect upstream benchmark
   redistribution rights (notably LoCoMo's CC-BY-NC-4.0 license), **zero** raw dataset
   questions, reference answers, adversarial answers, retrieved dialogue turns, model answer
   quotes, or verbose judge rationales are redistributed:
   - In `outcomes.sanitized.jsonl`, `question`, `reference_answer`, `adversarial_answer`,
     and `answer_text` are replaced by their UTF-8 `<field>_sha256` digests and `<field>_len`
     character counts.
   - In `eval_amendment_a1/eval_outcomes.sanitized.jsonl` and
     `eval_amendment_a1/eval_summary.sanitized.json`, judge `reply_text` / `j*_reply` fields
     are replaced by `*_sha256` and `*_len`.
   - Every quantitative field (`item_id`, `dataset`, `category`, `adapter_key`, `correct`,
     `exact_match`, `f1`, `abstention_correct`, `verdict`, `is_yes`, `parse_ok`,
     `prompt_sha256`, `input_tokens`, `output_tokens`, `usd_cost`, `latency_ms`) is preserved
     verbatim.
3. **Provenance chain:** `EVIDENCE_MANIFEST.json` records **both** the SHA-256 of every
   published file in `evidence/` (`sha256`) and the SHA-256 of the original local sealed
   source file (`source_sealed_sha256`), linking directly to the verbatim `RUN_OK`,
   `manifest.json`, and `EVAL_A1_OK` seals.
4. **Secrets & private data:** Transient runtime files (`PID`, `EXIT_CODE`, `_launch.py`,
   `run.log`, `_live_state/`, `PRIVATE_blinding_key.json`) are excluded, local path prefixes
   are stripped, and the entire repository passes the automated private-names and secrets gate.

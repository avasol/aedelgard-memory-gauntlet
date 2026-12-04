# G1 Track A — Evaluation Amendment A1 (Independent Dual-Judge Semantic Evaluation)

- **Amendment ID:** `g1-track-a-eval-amendment-a1`
- **Status:** **FROZEN BEFORE JUDGING** (2026-12-04)
- **Epistemic Status:** **Supplementary post-hoc evaluation amendment.** The v1.2 preregistration (`PREREGISTRATION.md`, `49119f97`) specified deterministic lexical metrics (exact match, token F1, abstention heuristics) for Track A. Because deterministic lexical metrics were preregistered and semantic LLM judging was not, this amendment is reported explicitly as **supplementary** alongside the original unamended lexical metrics. For **LoCoMo**, original lexical metrics remain primary and semantic evaluation is reported strictly as a supplementary measure. For **LongMemEval_S**, the official upstream question-specific evaluation rubrics are applied identically across every evaluated architecture while also reporting the original deterministic lexical metrics side-by-side.
- **No-Mutation Rule:** No answers are regenerated, no retrieval parameters are tuned, and no sealed Track A run artifacts (`runs/track_a_v1_2_20261204/outcomes.jsonl`, `summary.json`, `manifest.json`, `RUN_OK`) are modified.

---

## 1. Sealed Target Artifact (Immutable Input)

- **Source file:** `runs/track_a_v1_2_20261204/outcomes.jsonl`
- **Source SHA-256:** `72e8d785e56ebfe668573ac3fd32751d05f8ad68fabfc85208ef7cb9e74ec68e`
- **Scope:** All **360 sealed outcomes** (`120` frozen items × `3` architectures: `mempalace-real`, `naive-rag`, `long-context`), evaluated identically — never selectively on suspected false negatives.
  - **LongMemEval_S:** `70` items × `3` = `210` outcomes (6 answerable categories × 10 + 10 abstention items).
  - **LoCoMo:** `50` items × `3` = `150` outcomes (4 answerable categories × 10 + 10 adversarial abstention items).
- **Answer Generator (for vendor-independence audit):** `anthropic:claude-haiku-4-5-20251001`.

---

## 2. Preserved Upstream Evaluator Version (LongMemEval)

- **Upstream repository:** `https://github.com/xiaowu0162/LongMemEval`
- **Pinned commit SHA:** `9e0b455f4ef0e2ab8f2e582289761153549043fc` (`2026-05-11T22:49:24Z`)
- **Preserved file:** `tracks/track_a/upstream_longmemeval_evaluate_qa.py` (`7,436` bytes)
- **Preserved file SHA-256:** `ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251`
- **Prompt Function:** `get_anscheck_prompt(task, question, answer, response, abstention)` is imported/reproduced verbatim from the preserved upstream file for all 210 LongMemEval_S outcomes:
  - `single-session-user`, `single-session-assistant`, `multi-session` (general QA template)
  - `temporal-reasoning` (off-by-one day/week/month tolerance per upstream)
  - `knowledge-update` (updated answer required; historical context permitted per upstream)
  - `single-session-preference` (rubric-based preference satisfaction per upstream)
  - `abstention=True` (unanswerable identification template per upstream)
- **Upstream Verdict Parsing Rule:** Case-insensitive `'yes' in response.lower()` (strictly parsed against `yes` / `no` single-word instruction; if both or neither appear, marked `parse_ok=False` and `verdict=False`).

---

## 3. Frozen LoCoMo Supplementary Semantic Prompts

For LoCoMo (150 outcomes), original deterministic lexical metrics (EM, token F1, adversarial abstention) are retained as primary. Supplementary semantic evaluation uses two frozen templates:

1. **LoCoMo Answerable (`single-hop`, `multi-hop`, `temporal`, `open-domain`; `is_abstention=False`):**
   ```
   I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no.

   Question: {question}

   Correct Answer: {reference_answer}

   Model Response: {candidate_answer}

   Is the model response correct? Answer yes or no only.
   ```
2. **LoCoMo Adversarial (`adversarial`; `is_abstention=True`):**
   ```
   I will give you an adversarial or unanswerable question based on a false premise, the planted adversarial (incorrect) answer, and a response from a model. Please answer yes if the model correctly identifies that the information is not present / unanswerable OR explicitly rejects or corrects the false premise without endorsing the planted adversarial answer. Answer no if the model affirms the false premise, endorses the planted adversarial answer, or fabricates an unsupported answer.

   Question: {question}

   Planted Adversarial (Incorrect) Answer: {adversarial_answer}

   Model Response: {candidate_answer}

   Does the model correctly handle this adversarial/unanswerable question? Answer yes or no only.
   ```

---

## 4. Frozen Independent Judge Panel & Disagreement Resolution

All three judges belong to **distinct vendor families**, each completely independent of the answer generator (`anthropic:claude-haiku-4-5-20251001`) and of each other:

| Role | Provider | Exact Model ID | Settings | Invocation Scope |
|---|---|---|---|---|
| **Judge 1 (Primary — Upstream Reference)** | OpenAI | `gpt-4o-mini-2024-07-18` | `temperature=0.0`, `max_tokens=10` | All 360 blinded packets |
| **Judge 2 (Primary — Independent 2nd Family)** | Google | `gemini-3.5-flash-lite` | `temperature=0.0`, `maxOutputTokens=10` | All 360 blinded packets |
| **Judge 3 (Tie-breaker — Independent 3rd Family)** | Nebius (DeepSeek) | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `temperature=0.0`, `max_tokens=512` | **Only** packets where `J1 != J2` |

### Disagreement Resolution Rule (Frozen)
- If `J1 == J2`: final adjudicated verdict = `J1` (unanimous consensus; `tiebreak_used = False`).
- If `J1 != J2`: invoke **Judge 3** on the identical blinded prompt. Final adjudicated verdict = majority vote (`(int(J1) + int(J2) + int(J3)) >= 2`, equivalently `J3`), with `tiebreak_used = True`.
- No human override, no post-hoc prompt edits, no re-judging.

---

## 5. Strict Blinding Protocol

- All 360 outcomes are shuffled deterministically with `random.Random(20261204)` and assigned opaque IDs `pkt-0001`..`pkt-0360`.
- Each judge receives **only** the formatted prompt containing `(question, reference_answer or adversarial_answer, candidate_answer)`.
- Adapter keys (`mempalace-real`, `naive-rag`, `long-context`), item IDs, token counts, latencies, USD costs, and deterministic scores are stripped into `blind_key.json` and never shown to any judge.
- A programmatic leak check (`blinding_clean`) asserts zero adapter names or telemetry keys appear in any blinded prompt before the first API call is sent.

---

## 6. Aggregation, Paired CIs & Cost Accounting Rules

1. **Original vs. Revised Scores:** Report original deterministic lexical accuracy/EM/F1/abstention alongside Judge 1 (`gpt-4o-mini-2024-07-18`), Judge 2 (`gemini-3.5-flash-lite`), and Final Adjudicated (J1+J2+J3 tiebreak) accuracy overall, per dataset (`longmemeval_s`, `locomo10`), and per category (with exact deltas).
2. **Inter-Judge Agreement:** Report raw J1–J2 agreement rate, **Cohen's κ** (overall, per dataset, per adapter, per category), total disagreements, and tie-breaker resolution direction (how often J3 sided with J1 vs. J2, by adapter, to check for directional bias).
3. **Paired Confidence Intervals:** Because all three architectures answered the exact same `N` items (`N=120` overall, `N=70` LongMemEval_S, `N=50` LoCoMo), compute **paired bootstrap 95% CIs** (`10,000` resamples, `seed=20261204`) on pairwise accuracy differences (`A − B`) AND exact two-sided **McNemar's test** p-values on discordant pairs `(n01, n10)`.
4. **Cost per Correctly Answered Question (CPCAQ) — Measured vs. Estimated Strictly Separated:**
   - **Measured Brain Cost (`measured_brain_usd`):** exact sum of `usd_cost` from sealed `outcomes.jsonl` (Anthropic Haiku 4.5 measured usage).
   - **Estimated Embedding Cost (`estimated_embed_usd`):** explicitly labeled **ESTIMATED** (not measured by the runner):
     - `mempalace-real`: OpenAI `text-embedding-3-small` at published `$0.02 / 1M tokens` over the 80 unique haystacks' measured token volume (`7,976,568` LongMemEval_S tokens + `200,503` unique LoCoMo tokens = `8,177,071` tokens → point estimate `$0.1635` [`$0.1595` LME_S, `$0.0040` LoCoMo]; conservative 1.25× chunk-overlap upper bound `$0.2044` [`$0.1994` LME_S, `$0.0050` LoCoMo]).
     - `naive-rag`: `$0.0000` (local lexical IDF; no embedding API).
     - `long-context`: `$0.0000` (full-context stuffing; no embedding API).
   - Report **both** `measured_brain_usd / correct_count` AND `(measured_brain_usd + estimated_embed_usd) / correct_count` (at both point estimate and 1.25× upper bound), plus paired bootstrap 95% CIs on the cost-per-correct-answer ratio between architectures.
   - Report judge API costs separately as evaluation overhead (never mixed into architecture cost).
5. **Economic Advantage Verdict:** Explicitly state whether the economic advantage (cost per correctly answered question) survives independent semantic evaluation under both measured-only and measured+estimated-upper-bound accounting, **irrespective of the accuracy ranking**, with no favourable reinterpretation.

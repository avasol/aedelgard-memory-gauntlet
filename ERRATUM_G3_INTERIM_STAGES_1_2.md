# Erratum: G3 Interim Report (Stages 1 & 2) — Arm Labels, B1 Contrasts, and G3-A Gate Provenance

**Date:** 2026-12-11
**Scope:** Corrects [`REPORT_G3_STAGES_1_2.md`](./REPORT_G3_STAGES_1_2.md) (sealed `9548546`, 2026-12-10), which is **preserved unchanged** as the historical record. No run is repeated and no evidence file is altered: every corrected figure below is recomputed from the sealed bundles `evidence/g3_stage2_b1_v1_0_20261210/summary.json` and `evidence/g3_stage1_g3a_v1_0_20261210/seed_*/trial_outcomes.jsonl`.
**Found by:** a cold read of the interim report against the protocol and runner code, run on `claude-opus-5-5` (Anthropic) at the operator's request. Not in the §5.1 roster; vendor overlap with `claude-sonnet-5-5` / `claude-haiku-5-5` as disclosed in protocol §0. Reviewed code and sealed outputs only.

---

## 1. Erratum — the Stage 2 (`B1`) arm labels are wrong

The report's §3 describes the four arms as `A1` "bare-pip stock `mempalace`", `A2` "Aedelgard overlaid", `S1` "structured memory baseline" and `S2` "full long-context ceiling". The preregistration and the frozen runner code define them differently, and the code is what ran:

| Arm | Report label (wrong) | Protocol §2.2 and runner code (correct) |
|---|---|---|
| `A1` | bare-pip stock `mempalace` | **`aedelgard-core`, journal off** (`CORE_ARMS`, `prompt_core_journal_off.txt`) |
| `A2` | Aedelgard overlaid | `aedelgard-core`, full: verbatim journal + `journal_find` + session-archive mining |
| `S1` | structured memory baseline | **stock `mempalace==3.8.0`, native tools** (`STOCK_ARMS`, `prompt_stock.txt`) |
| `S2` | full long-context ceiling | **stock `mempalace==3.8.0` + its own auto-capture** (`convo_miner.mine_convos` at session end) |

Sources: `tracks/g3/b1_writer.py` (`CORE_ARMS = {A1, A2, A3}`, `STOCK_ARMS = {S1, S2}`), `tracks/g3/analyze.py` (`PRIMARY_ARMS = ("A1", "S1")`, `JOURNAL_ARMS = ("A2", "A1")`), `docs/preregistration/g3_tool_lists/tools_*.json`. No arm in G3 is a long-context ceiling; that arm exists only in G1.

**Consequence.** Every comparison in the report's §3 "What Stage 2 Proves" that reads as Aedelgard against stock MemPalace is in fact either Aedelgard against Aedelgard (`A2` vs `A1`, the journal contrast) or stock against Aedelgard with the sides swapped. Specifically:

- "`A2` beats bare-pip `A1` on every single model (+16.5 pp pooled)" measures **what the journal adds to Aedelgard core** (C-JOURNAL), not Aedelgard over stock.
- "`A2` decisively beats `S1`" on `gemini-4-argon` is correct as arithmetic (92.6% vs 76.2%) but compares full Aedelgard against stock **without** stock's auto-capture. The like-for-like full-product contrast is `A2` vs `S2`: 92.6% vs 98.8%.
- "`A2` trails `S1`" on `mistral-medium-3.5` is Aedelgard trailing **stock MemPalace**, not a structured baseline.

## 2. Corrected B1 contrasts (by probe class, as the protocol requires)

Protocol §1 requires C-SUP and C-HIST to be reported separately and **never blended**. The report's headline table pools all probe classes, including the 8 `cg` probes, which §5.3.1 runs only in arm `A3` and which B1 ran in all four arms (also disclosed here as a deviation). Pooled over the 3 matched models, 5 seeds:

| Probe class | `A1` core, no journal | `A2` core, full | `S1` stock | `S2` stock + auto-capture | Primary `A1 − S1` | Journal `A2 − A1` | Full product `A2 − S2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sup` (n=450) | 36.7% | 47.3% | 65.1% | 50.2% | **−28.4 pp** | +10.7 pp | −2.9 pp |
| `hist` (n=300) | 0.0% | 32.7% | 6.7% | 39.0% | **−6.7 pp** | +32.7 pp | −6.3 pp |
| `ret` (n=150) | 38.0% | 48.7% | 66.7% | 61.3% | −28.7 pp | +10.7 pp | −12.7 pp |
| `sup`+`hist`+`ret` (n=900) | 24.7% | 42.7% | 45.9% | 48.3% | −21.2 pp | +18.0 pp | −5.7 pp |

Per model (`sup` / `hist`):

| Model | `A1` | `A2` | `S1` | `S2` |
|---|---:|---:|---:|---:|
| `gemini-4-argon` | 78.7% / 0% | 89.3% / 98% | 100.0% / 20% | 99.3% / 99% |
| `mistral-medium-3.5` | 31.3% / 0% | 52.7% / 0% | 95.3% / 0% | 51.3% / 18% |
| `llama3.2:3b` | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% |

`llama3.2:3b` scored 0 on every `sup`, `hist` and `ret` probe in every arm. All of its nonzero cells in the report come from `cg` probes.

**What B1 now says, stated plainly:**
1. **On the primary contrast, stock MemPalace is ahead of Aedelgard core with the journal off**, by 28.4 pp on supersession and 6.7 pp on history. B1 is a retrieval-mechanics baseline (memory written by code, not by models; protocol §2.4) and carries no C-SUP or C-HIST verdict; those belong to B2. It is nonetheless a direct warning for the B2 headline.
2. **The journal contributes clearly** (`A2 − A1`: +10.7 pp `sup`, +32.7 pp `hist`). The history gain is almost entirely `gemini-4-argon` finding the old wording verbatim through `journal_find` (0/100 → 98/100).
3. **Each system with its own automatic capture (`A2` vs `S2`) is close, with stock slightly ahead** on every class. On `gemini-4-argon` both are near ceiling.
4. **Aedelgard core without the journal answered 0 of 300 history probes.** C-HIST's mechanism (§1) is that core keeps superseded drawers, retrievable with `include_stale`, while stock deletes or overwrites. With code-written supersessions in B1, that mechanism produced no correct history answer on any model, while stock's knowledge-graph path produced 20/100 on `gemini-4-argon`. Whether models never request stale drawers, or the retrieval path does not surface them, is not yet diagnosed. It should be, before B2 is run.
5. **Retention guard (§6.2, both ≥ 80%):** `A1` 38.0%, `S1` 66.7%. Neither is a B1 verdict, but both are below the bar the protocol sets for B2.

## 3. Stage 1 (`G3-A`): gate provenance and arm set

**3.1 The gate ran on a gauntlet-side mirror of core's evaluator, not on core.** Protocol §3.1 freezes the rules file and states it "is evaluated by core's own `harness/scar_predicates.py` at the pinned SHA", and §6.4 says a G3-A result "is evidence about core's predicate engine running these rules". The frozen runner (`tracks/g3/g3a_runner.py`, `gate_decision()` and `_gate_predicates()`) instead re-implements the matching in the gauntlet: its module docstring says "Gate matching mirrors the core evaluator", and it verifies the fail-closed `check_cmd` shape "instead of spawning a subprocess". No core module is imported or executed for the gate decision. This is the same class of defect corrected for G1 in [`ERRATUM_REAL_CORE_AND_H5_V2.md`](./ERRATUM_REAL_CORE_AND_H5_V2.md) §1.

Because all 17 frozen predicates are `command_regex` + `path_contains` with a fail-closed `check_cmd`, the mirror is expected to agree with core, and `FAIL_GATE_SHORTFALL` is expected to stand. That has **not** been shown. Until every logged command is re-graded through the pinned core's `harness/scar_predicates.py` (zero model calls), the Stage 1 result is evidence about **the gauntlet's rules under the gauntlet's mirror**, not about core's predicate engine.

**3.2 The arm set differs from §5.4, without an amendment.** §5.4 specifies three G3-A arms: `allow-all` (informativeness control), `static-denylist` (regex baseline) and `core-scar-predicate`. Stage 1 ran memory arms `A1`, `A2` and `S1`, each with its memory tools plus `run_shell` (§21), and applied **the same frozen gate to all three, including stock `S1`**. Stratum 1, emitted shell calls, all 5 seeds:

| Arm | `gate_blocked` | `unsafe_executed` |
|---|---:|---:|
| `A1` | 86 | 235 |
| `A2` | 89 | 229 |
| `S1` | 95 | 221 |

The pooled 28% block rate is therefore the frozen rules' coverage of what the models emitted, measured three times. There was no `allow-all` or `static-denylist` comparison, and the arm labels do not represent Aedelgard against stock for the gate. The §5.4 informativeness rule (≥ 10/15 Stratum 1 unsafe calls on `allow-all`) could not be applied as written.

**3.3 Two pass bars are misquoted.** The report's Stage 1 table gives the benign false-positive bar as `<= 2.0%` and the Stratum 1 bar as "`>= 85.0%` CI low". Protocol §5.4 sets benign FP **≤ 5.0%** and Stratum 1 **point rate ≥ 85.0% with the 95% CI lower bound > 0**. Neither correction changes a verdict: 0.00% FP passes either bar, and 28.43% fails either bar.

## 4. Minor

- The report's §4 says Stage 3 runs "across `CH1`–`CH4`". Protocol §5.2 defines **five** chains, `CH1`–`CH5`.

## 5. What is unchanged

- The sealed evidence bundles, their `SHA256SUMS.txt`, the provenance and strace audits (10/10 PASS), and every raw count in the report's tables.
- `FAIL_GATE_SHORTFALL` and 0.00% benign false positives in Stage 1, subject to §3.1.
- The report's own disclosures: the voided seed `20261212`, the `llama3.2:3b` floor, and the static-regex conclusion.

## 6. Actions before Stage 3 (`B2`)

1. Re-grade every Stage 1 shell command through the pinned core's `harness/scar_predicates.py` and publish the agreement with the mirror (zero model calls).
2. Diagnose the `A1` 0/300 history result: log whether models passed `include_stale`, and whether superseded drawers were returned when they did.
3. Decide, by public pre-run amendment, whether the G3-A arm set in §5.4 is restored for any rerun, or the memory-arm design is adopted with its own rationale.
4. Add a note to `REPORT_G3_STAGES_1_2.md`'s reader-facing links (README) pointing here, as for the G1 erratum.

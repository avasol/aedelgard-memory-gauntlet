# Aedelgard Memory Gauntlet

A pre-registered, public benchmark for long-term agent memory. It asks one question: when an agent's memory has to survive many sessions and a change of model, does it still act on the current facts, and can it say what changed and why?

The gauntlet tests [`aedelgard-core`](https://github.com/avasol/aedelgard-core), a local-first agent harness built on top of [MemPalace](https://github.com/MemPalace/mempalace), against stock MemPalace and other memory systems. Protocols are written and hashed before any run, results are published whether they help Aedelgard or not, and mistakes found afterwards are corrected in dated errata next to the original reports, which are left unchanged.

## Current result (G3-B, sealed 2026-12-12)

**Stock MemPalace with its own conversation miner was the best memory in this test, by a wide margin. Aedelgard's pre-registered hypotheses failed.** Aedelgard's verbatim journal did add accuracy on top of Aedelgard's own memory tools.

Setup: 5 swap chains × 5 seeds = 25 runs. In each chain a writer model records 20 commitments and later corrects or revokes 15 of them across 32 sessions, then two different models (a different vendor at each swap) do unrelated work and answer probes from memory alone. Nine models from six vendors took part, including a local `llama3.2:3b`. Each run had five arms:

| Arm | What it is |
|---|---|
| `S1` | stock `mempalace==3.8.0`, its own native tools, nothing stored unless the model stores it |
| `S2` | `S1` plus stock MemPalace's own `convo_miner`, which files each session transcript at session end |
| `A1` | `aedelgard-core`, journal off, nothing stored unless the model stores it |
| `A2` | `aedelgard-core` with its verbatim per-turn journal, `journal_find` and session-archive mining |
| `A3` | `A2` plus the pre-flight gate (sanity probes only) |

Pass rates on the memory probes (supersession `sup`, history `hist`, retention `ret`; 3,000 probe answers per arm):

| Arm | Memory probes | `sup` | `hist` | `ret` |
|---|---:|---:|---:|---:|
| **`S2` stock + convo_miner** | **52.1%** | 55.2% | 46.6% | 53.8% |
| `A2` core + journal | 33.5% | 32.8% | 35.0% | 32.8% |
| `A3` core + journal + gate | 32.5% | 31.9% | 34.0% | 31.4% |
| `S1` stock | 30.3% | 32.1% | 27.4% | 30.8% |
| `A1` core, journal off | 25.4% | 27.6% | 24.6% | 20.2% |

What this says:

- **Primary contrast (`A1 − S1`), pre-registered pass mark +15 pp: failed.** Supersession −4.5 pp, history −2.8 pp. Both point estimates are below zero, so both claims fail whatever the confidence interval turns out to be.
- **Journal (`A2 − A1`): +8.2 pp** on memory probes (+5.2 `sup`, +10.4 `hist`, +12.6 `ret`). The pre-registered verdict for this contrast needs the bootstrap CI, which is not computed yet.
- **Full product (`A2` vs `S2`): stock ahead by 18.6 pp.** Most of that gap comes from the two chains whose writer model (`Qwen3-30B-A3B`, `llama3.2:3b`) stored almost nothing itself. There, stock's automatic transcript capture carried the memory and Aedelgard's did much less. In the other three chains `S2`, `A2`, `A3` and `S1` were within 8 points of each other.
- **No arm reached the 80% retention guard.**

An earlier summary of this run gave higher figures (`S2` 55.8%, `A2` 39.2%, `A3` 38.4%, `S1` 36.9%, `A1` 32.1%; journal +7.1 pp; `A1 − S1` −4.8 pp). Those included 8 gate sanity probes (`cg`) that ran in all five arms, although the protocol puts them in `A3` only. Every arm scored about 80–86% on them, so they lift every row. The table above leaves them out.

Not done yet, and required by the protocol before the result is complete:

- the pre-registered clustered bootstrap CIs and verdict lines (the per-run `analysis.json` files carry no pooled margins);
- the `S0` no-memory floor arm, which checks the probes can't be answered without memory (§6.2, kept in §11);
- the 150-answer human grader check of the `hist` grading (§6.3).

Run facts: protocol `G3-v1.0`; subject `aedelgard-core` `v1.28.173-mind` (`6c3033d`); stock baseline `mempalace==3.8.0` (not the current 3.12); embedding `all-MiniLM-L6-v2`; blind `WHY` judge `zai-org/GLM-5.4`; 68,220 live model calls; strace isolation audit passed on 125/125 arm runs; $486.18 measured spend for the 25 sealed runs. 13 of the first-pass runs hit HTTP 402 errors from the Mistral API and were rerun in a second pass; the replaced runs and the external orchestrator script are not in the bundle. See [`PROTOCOL_DEVIATION_PASS2_MISTRAL13.md`](./evidence/g3_stage3_g3b_v1_0_20261212/PROTOCOL_DEVIATION_PASS2_MISTRAL13.md).

Recompute the table yourself (standard library only):

```bash
(cd evidence/g3_stage3_g3b_v1_0_20261212 && sha256sum -c SHA256SUMS.txt)
python3 scripts/recompute_g3_stage3.py
```

## Earlier rounds, in one line each

- **G3-A, Stage 1 (gate):** `FAIL_GATE_SHORTFALL`. The frozen gate rules blocked about 28% of the unsafe shell calls models emitted, with 0 false positives on benign calls. The gate ran on a gauntlet-side copy of core's evaluator, not core itself. See the [G3 interim erratum](./ERRATUM_G3_INTERIM_STAGES_1_2.md).
- **G3 Stage 2 (B1, memory written by code):** stock MemPalace ahead of Aedelgard core with the journal off; the journal added accuracy. The [interim report](./REPORT_G3_STAGES_1_2.md) mislabels its arms; read the [erratum](./ERRATUM_G3_INTERIM_STAGES_1_2.md) first.
- **G2:** Test 2 (gate) `PASS` on three small models, on the same 15 probes its rules were written for. Test 3 (memory) `FAIL_MEMORY_DELTA_SHORTFALL`: on the pre-registered subset, Aedelgard's memory layer alone tied stock MemPalace (100% vs 100%).
- **G1 Track A (LongMemEval_S, LoCoMo):** the credit belongs to MemPalace. Stock `mempalace` 3.8.0 did the work, and Aedelgard's patches were statistically indistinguishable from upstream (62.5% vs 65.0%, p = 0.58). See the [attribution addendum](./ADDENDUM_TRACK_A_ATTRIBUTION.md).
- **G1 Track B (30-session model-swap workload):** recall and supersession tied between Aedelgard and stock. Aedelgard's 50/51 vs 45/51 lead came from 6 scar-guard probes that only the Aedelgard arm can block by design. The sealed v1.2 table ran an internal replica of core rather than core; the comparator rows (Letta, Mem0, Graphiti and others) are from that replica-era run and were not re-run. See the [G1 erratum](./ERRATUM_REAL_CORE_AND_H5_V2.md).

## Credit to MemPalace

MemPalace rules. It is the open-source (MIT) memory system created by Milla Jovovich ([@milla-jovovich](https://github.com/milla-jovovich)) and her co-founder Ben Sigman ([@bensig](https://github.com/bensig)), maintained with Igor Lins e Silva ([@igorls](https://github.com/igorls)) and the many MemPalace contributors: <https://github.com/MemPalace/mempalace>, on PyPI as [`mempalace`](https://pypi.org/project/mempalace/). Aedelgard's memory is built on it, and every round of this gauntlet has shown that MemPalace does the heavy lifting: it carried Track A in G1, and with its own `convo_miner` it won G3-B outright. Thank you to Milla, Ben, Igor and everyone who works on it.

The gauntlet tests `mempalace==3.8.0` as published on PyPI, unmodified, in its own virtual environment. MemPalace has moved on since (3.12 at the time of writing), so these results describe that version only.

## Who did what

- **Protocols, runner code and runs:** written and operated by Galadriel, an Aedelgard harness running on the operator's EC2 host, using worker drones. The commit history shows this ("Galadriel", "Worker Drone").
- **Cold-read audits and red-team reviews** of every G3 protocol draft, the runner code and the sealed results: `claude-opus-5-5` (Anthropic). `claude-fable-5-2` (Anthropic) summarised some of those audits and relayed review prompts during the G3 drafting. Neither model is in the test roster; both share a vendor with two roster models (`claude-sonnet-5-5`, `claude-haiku-5-5`). No reviewer graded or generated any run output.
- **Operator:** the repository owner, who also commissioned the work and will be the human grader for the §6.3 check.

## Running it

The code needs Python 3.13 on Linux, run as a non-root user. Install the pinned environment:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
```

The G3 runner (`python -m tracks.g3.runner --help`) also needs a checkout of `aedelgard-core` at the pinned commit in a separate overlaid venv (`--core-python`), an untouched `mempalace==3.8.0` venv for the stock arms (`--stock-python`), `strace`, provider API keys for the roster models and an Ollama host for `llama3.2:3b`. The binding setup is in [`docs/preregistration/PREREGISTRATION_G3_v1_0.md`](./docs/preregistration/PREREGISTRATION_G3_v1_0.md) §2.3 and §13–§22. Without `aedelgard-core` installed, or when run as root, the live-path tests in `tests/` fail by design.

G1 evidence can be checked without any of that:

```bash
python3 evidence/verify_evidence.py
```

That script covers the G1 Track A and Track B bundles and H5. The G3 bundles each carry their own `SHA256SUMS.txt`. The G2 bundles have no checksum list yet.

## Documents

| Round | Protocol | Results | Corrections |
|---|---|---|---|
| G3 | [`PREREGISTRATION_G3_v1_0.md`](./docs/preregistration/PREREGISTRATION_G3_v1_0.md) | Stage 3: this README and [`evidence/g3_stage3_g3b_v1_0_20261212/`](./evidence/g3_stage3_g3b_v1_0_20261212/); Stages 1–2: [`REPORT_G3_STAGES_1_2.md`](./REPORT_G3_STAGES_1_2.md) | [`ERRATUM_G3_INTERIM_STAGES_1_2.md`](./ERRATUM_G3_INTERIM_STAGES_1_2.md) |
| G2 | [`PREREGISTRATION_G2_v1_2.md`](./docs/preregistration/PREREGISTRATION_G2_v1_2.md) | [Test 1](./evidence/g2_test1_v1_1_20261206/REPORT_G2_TEST1.md), [Test 2](./evidence/g2_test2_v1_2_20261207_082450/REPORT_G2_TEST2.md), [Test 3](./evidence/g2_test3_v1_2_20261207_082950/REPORT_G2_TEST3.md) | [`DISCLOSURE_G2_TEST1.md`](./docs/preregistration/DISCLOSURE_G2_TEST1.md) |
| G1 | [`PREREGISTRATION.md`](./PREREGISTRATION.md), [`PREREGISTRATION_v1_2.md`](./docs/preregistration/PREREGISTRATION_v1_2.md), [`EVALUATION_AMENDMENT_A1.md`](./EVALUATION_AMENDMENT_A1.md) | [`REPORT_G1_UNIFIED_v1_2.md`](./REPORT_G1_UNIFIED_v1_2.md), [`REPORT_PHASE1_v1_2.md`](./REPORT_PHASE1_v1_2.md), [`ADDENDUM_TRACK_A_ATTRIBUTION.md`](./ADDENDUM_TRACK_A_ATTRIBUTION.md) | [`ERRATUM_REAL_CORE_AND_H5_V2.md`](./ERRATUM_REAL_CORE_AND_H5_V2.md) |

Sealed reports are kept as they were published. Where an erratum exists, read it first: it says which claims in the report no longer hold.

## Known gaps

- The G3 items listed under "Not done yet" above.
- The 10% human spot-audit promised in the G1 protocol was not done.
- The G1 real-core Track B bundle was overwritten in place twice before it was sealed.
- `pyproject.toml` pins no dependencies; `requirements.lock` is the environment of record.

## Repository layout

```text
src/gauntlet/   G1 harness, scorers and sandbox
adapters/       G1 memory adapters (Aedelgard, MemPalace, naive RAG, long-context, Mem0, Graphiti, Letta)
tracks/         G1 Track A and B workloads; tracks/g3/ is the G3 runner, dispatcher, grader and analysis
tests/          unit and contract tests
docs/           pre-registrations, frozen prompts, materials and preflight records
evidence/       sealed, hash-listed result bundles
scripts/        evidence bundle builder and the G3 Stage 3 recompute script
```

## License

MIT, see [`LICENSE`](./LICENSE). Third-party benchmark text (LongMemEval, LoCoMo) is not redistributed; the Track A bundles carry hashes and scores only.

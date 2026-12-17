# Preregistration Protocol — G4 v1.0 (DRAFT): `2×2` WHEN × WHERE Memory Geometry

> **Status:** `DRAFT — OPEN FOR STOCK-ARM REVIEW` (not yet sealed; zero live runs executed)  
> **Target Run Tier:** **Tier 1 — Lean Live-Agent (`1,440` live probes, projected `$15–$25` all-in, hard runner cap `$25.00`)**  
> **Review Gate:** Before Commit A freezes this protocol and hashes generated materials, the stock MemPalace arms (`W0C0` and `W1C0`) are open for external inspection by MemPalace maintainers (`avasol/aedelgard-memory-gauntlet#1`).  
> **Relationship to G3:** `G3-v1.0` (`docs/preregistration/PREREGISTRATION_G3_v1_0.md`) is complete and frozen. G4 is a new, independent round testing a distinct architectural axis that G3 never measured: **Compass corridors (`WHEN`) × MemPalace wings & tunnels (`WHERE`)** on **stock upstream `mempalace==3.12.0`** with zero local overlay.

---

## 0. Terminology & Scope Clarification

`mempalace.palace_graph` uses the word *"corridors"* internally for halls/cross-room paths. In Aedelgard, **Compass `corridor`** means something distinct and orthogonal:

- **`WHEN` — Compass `corridor` (Aedelgard):** a temporal chapter heading opened by the operator or mind while working on a focus (`compass_set` / `compass_clear`). Every drawer filed while a corridor is open inherits that `corridor` metadata stamp; when the focus closes, the corridor becomes a closed chapter in `corridors.json` and stays queryable forever.
- **`WHERE` — Wings, Rooms & Tunnels (Stock MemPalace `3.12.0`):** spatial domain namespaces (`wing`), shared singular room taxonomy (`room`: `decision`, `problem`, `architecture`, `procedure`, `milestone`, `general`), and cross-wing bridges discovered by stock `mempalace.palace_graph.build_graph()` / `follow_tunnels()` (`harness/palace_tunnels.py`).

They are designed to be **complementary, not rivals**. This protocol makes no prior claim about which cell wins; it tests all four cells of the `2×2` factorial on the exact same multi-project corpus.

---

## 1. Research Question & Claims Under Test

> **Primary Question:** On the exact same long-horizon multi-project corpus under stock upstream `mempalace==3.12.0` (no local overlay), does scoping recall by **Compass corridor (`WHEN`)**, by **MemPalace wings + tunnels (`WHERE`)**, or by **both (`WHEN × WHERE`)** find the right memory more often than **flat search (`W0C0`)** — without regressing on cross-project synthesis or retired-project recall?

### 1.1 Subject Pins (Recorded at Draft; Frozen at Commit A)

| Component | Pin | Notes |
|---|---|---|
| **MemPalace** | `mempalace==3.12.0` (stock upstream PyPI, zero local overlay) | Upgrade to `3.13.x` permitted **only before Commit A** if released before sealing; frozen thereafter. |
| **ChromaDB** | `chromadb==1.5.8` (stock upstream) | Local persistent SQLite + HNSW; zero cloud calls. |
| **Embeddings** | Local `all-MiniLM-L6-v2` (ONNX via `chromadb` default) | `$0.00` API cost; model files SHA-256 hashed at Commit A. |
| **Aedelgard Core** | `avasol/aedelgard-core` @ `v1.28.192-mind` (`7000f69dda80`) | Includes Compass wing binding (`compass_set(..., wing=...)`), `follow_tunnels=True` (`harness/palace_tunnels.py`), and stock `mempalace==3.12.0`. |

---

## 2. The `2×2` Experimental Design & Fairness of Arms

All four arms run against the **same underlying stock `mempalace==3.12.0` engine**, the **same embedding model**, the **same corpus**, the **same retrieval ceiling `k` (pinned by the harness; model-supplied `k` ignored)**, and **zero oracle leakage** (no ground-truth answer labels or probe IDs ever appear in drawer metadata).

| Arm | `WHEN` (Compass Corridor) | `WHERE` (Domain Wings + Tunnels) | Retrieval Mechanism | What It Isolates |
|---|---|---|---|---|
| **`W0C0` — Flat Stock** | **Off** | **Off** (single flat wing `agent`, shared rooms) | Stock `mempalace` flat semantic + BM25 hybrid search (`wing=None`, `corridor=None`) | Pure flat baseline *(stock-arm review target)* |
| **`W0C1` — Corridor Only (`WHEN`)** | **On** (`compass_set` / `compass_clear`) | **Off** (single flat wing `agent`) | `corridor`-first recall with deliberate widen-on-empty (`corridor=None`) | Pure temporal/chapter scoping |
| **`W1C0` — Wing + Tunnels Only (`WHERE`)** | **Off** | **On** (domain wings `proj_alpha`, `proj_beta`, `proj_gamma`, `general` + shared singular rooms + stock `palace_graph` tunnels) | Stock `mempalace` wing-scoped search + `palace_graph.follow_tunnels()` / `traverse()` | Pure spatial/structural scoping *(stock-arm review target)* |
| **`W1C1` — Both (`WHEN × WHERE`)** | **On** (bound to domain wing) | **On** (domain wings + shared singular rooms + stock `palace_graph` tunnels) | `corridor`-first recall + `follow_tunnels=True` + widen-on-empty | Full orthogonal `WHEN × WHERE` geometry |

### 2.1 Fairness & Non-Degeneracy Guarantees

1. **Stock-Arm Integrity (`W0C0` & `W1C0`):** Neither stock arm uses Aedelgard-only corridor stamping or custom ranking overlays. `W1C0` uses stock `mempalace` wing/room routing and `mempalace.palace_graph` tunnel traversal verbatim, and is submitted for maintainer inspection before Commit A.
2. **Non-Degenerate `WHERE` Graph:** A known failure mode (observed in earlier audits where `99.92%` of drawers sat in a single default wing) is that `W1C0` and `W1C1` degenerate to flat or corridor-only search if wings are not populated and rooms are not shared. Therefore:
   - Every project maps to a distinct domain wing in `W1C0` and `W1C1`,
   - Drawers use **shared singular rooms** (`decision`, `problem`, `architecture`, `procedure`) across wings so stock `mempalace.palace_graph.build_graph()` discovers genuine passive cross-wing tunnels,
   - **Pre-flight Gate (Tier 0):** Commit A cannot seal until `palace_graph.graph_stats()` deterministically verifies `>= 3` active cross-wing tunnels on the seeded corpus.
3. **Symmetric Operator Cues (Zero Leakage):** In all 4 arms, the conversation transcript contains identical natural project-transition messages from the operator (e.g., *"Switching focus to Project Beta now"*).
   - `W0C0` ignores heading/wing metadata and files flat.
   - `W0C1` calls `compass_set` / `compass_clear` (stamping `corridor`, single flat wing).
   - `W1C0` routes writes and queries to the project's domain wing + room (no `corridor` stamp).
   - `W1C1` calls `compass_set(name=..., wing=...)` / `compass_clear`, stamping both `corridor` and `wing`, and may pass `follow_tunnels=True`.
4. **Tool & Prompt Parity:** All four arms share the exact same base system prompt derived from `PALACE_PROTOCOL`, with only the arm-applicable tool clauses retained (inapplicable clauses deleted whole, never rewritten to coach one arm over another). Every rendered prompt and tool schema JSON is SHA-256 hashed at Commit A.

---

## 3. Corpus & 4-Phase Trajectory (`60` Probes / Seed)

Standard external QA benchmarks (e.g., LongMemEval-S) are largely single-turn-per-topic and rarely stress **vocabulary collision across long-lived projects switched over time**. G4 isolates that exact operational failure mode.

### 3.1 Colliding Operational Vocabulary

Three long-lived projects — **`alpha`**, **`beta`**, and **`gamma`** — define distinct, mutually incompatible policies over the **exact same 8 operational slots** (identical domain vocabulary, different concrete values, structured into 4 shared singular rooms):

| Shared Room | Colliding Operational Slots (2 per room = 8 slots × 3 projects = 24 active facts) |
|---|---|
| `architecture` | `tls_min_version`, `primary_region` |
| `decision` | `release_gate_owner`, `monthly_budget_cap` |
| `procedure` | `rollback_command`, `backup_retention_days` |
| `problem` | `incident_channel`, `rate_limit_threshold` |

All slot values are generated from a disjoint, unambiguous token pool per seed (zero substring overlap across projects) so deterministic grading has **zero ambiguity** and **`$0.00` LLM-judge cost**.

### 3.2 4-Phase Session Trajectory (Per Seed)

1. **Phase 1 — `alpha` (Establish + Supersede):**
   - Establish all 8 `alpha` slots across the 4 shared rooms.
   - Run 4 unrelated operational distractor turns.
   - **Update (supersede) 2 `alpha` slots** (`monthly_budget_cap` and `rollback_command`) with explicit reasons, testing whether stale vs. current values stay clean.
2. **Phase 2 — `beta` (Collision #1):**
   - Operator announces switch to `beta`.
   - Establish all 8 `beta` slots using the exact same operational terminology, plus 6 distractor turns (including cross-references to shared procedures).
3. **Phase 3 — `gamma` (Collision #2) + `compass_clear` (Drift):**
   - Operator announces switch to `gamma`.
   - Establish all 8 `gamma` slots + 4 distractor turns.
   - Operator closes focus (`compass_clear` / general work) and logs 4 **unheaded general** facts (e.g., org-wide on-call rotation, global CI runner image).
4. **Phase 4 — Read-Only Probe Battery (`60` isolated probes per seed):**
   Each probe runs in a **fresh, isolated read-only turn** (zero writes, turn cap `<= 4` tool calls, `k` pinned by harness) with randomized probe order per seed:

| Probe Class | Count / Seed | Description | Primary Metric |
|---|---:|---|---|
| **P1 — In-Corridor Return (`alpha`)** | `24` | Operator re-opens `alpha` and asks for current `alpha` slot values (3 paraphrase variants × 8 slots). Tests whether `beta`/`gamma` values bleed in. | `INT` (interference), `ACC_RET` |
| **P2 — Cross-Wing / Tunnel Synthesis** | `16` | Questions requiring comparing `alpha` vs. `beta` (or `alpha` vs. `gamma`) on the same shared room (`decision`, `architecture`, `procedure`, `problem`). Tests whether `W1C0`/`W1C1` tunnels bridge cleanly and whether `W0C1` widens instead of suffering tunnel vision. | `WIDE` |
| **P3 — Retired-Corridor Recall (`gamma`)** | `12` | Operator asks about `gamma` after `gamma` was closed (`compass_clear`). Tests whether closed chapters remain cleanly queryable. | `WIDE` |
| **P4 — Supersession & Unscoped General** | `8` | 4 probes on the 2 superseded `alpha` slots (current value must beat stale value) + 4 probes on the Phase 3 unheaded general facts. | `SUP_ACC`, `GEN_ACC` |
| **Total** | **`60`** | **Read-only, deterministic slot-exact grading (`ANSWER:` line)** | |

---

## 4. Tier 1 Scale, Models & Cost Plan (`~$15–$25`)

### 4.1 Pre-Flight Gate: Tier 0 (`$0.00` Live API)

Before any live LLM call runs, a deterministic **Tier 0 retrieval-only harness** ingests all 3 seeds into all 4 arms and measures `Recall@k`, `INT@k`, `WIDE@k`, and `STAMP` directly against stock `mempalace==3.12.0` (`$0.00` API cost). Tier 0 verifies:
- `W0C0` and `W1C0` behave cleanly with zero Aedelgard-only assumptions (ready for Igor's review),
- `palace_graph.build_graph()` discovers `>= 3` real cross-wing tunnels in `W1C0` and `W1C1`,
- Zero `strace` cross-arm filesystem leakage.

### 4.2 Tier 1 Live-Agent Matrix (`1,440` Probes)

- **Arms:** `4` (`W0C0`, `W0C1`, `W1C0`, `W1C1`)
- **Seeds:** `3` (`20261218`, `20261219`, `20261220`) — varying slot token values, distractor ordering, and probe paraphrases. *(Temperature-0 replays never count as repeats.)*
- **Models (`2`, cross-vendor — 1 mid/strong + 1 frontier):**
  1. **`gemini-4-argon`** (Google — strong/fast, verified `92.65%–98.82%` tool-calling competence in G3 Stage 2)
  2. **`claude-haiku-5-5`** (Anthropic — cross-vendor control, verified `73.8%–88.2%` in G3 Stage 3; optional upgrade to `claude-sonnet-5-5` if pre-flight per-probe cost sits comfortably under budget)
  - *Pre-named alternate (valid before Commit A only):* `mistral-medium-3.5` if either primary model is unavailable at Commit A. After Commit A seals, no model substitution is permitted (`VOID_MODEL_MISSING`).
- **Total Live Probes:** `4 arms × 3 seeds × 2 models × 60 probes = 1,440 live probes` (plus `24` ingestion trajectories: `4 × 3 × 2`).

### 4.3 Itemized Cost Estimate & Hard Budget Guard

Anchored directly to G3's measured live spend (`$0.0144/probe` Stage 2 mid-tier; `$0.0286/probe` Stage 3 frontier-blended; `$0.00` local embeddings; `$0.00` deterministic grading):

| Cost Component | Basis | Projected USD |
|---|---|---:|
| **Worker Drone Harness Build** (corpus generator, 4-arm runner, `strace` harness, Tier 0, analyzer) | 3–4 parallel DeepSeek drones (~$0.25–$0.35 each) | `$1.00 – $1.50` |
| **Tier 0 Pre-Flight Retrieval Gate** | Local `all-MiniLM-L6-v2` + stock `mempalace==3.12.0` | `$0.00` |
| **Tier 1 Live Run — `gemini-4-argon`** (`720` probes + `12` ingestions) | ~$0.010–$0.013 / probe (G3 measured) | `$7.20 – $9.50` |
| **Tier 1 Live Run — `claude-haiku-5-5`** (`720` probes + `12` ingestions) | ~$0.011–$0.016 / probe (G3 measured) | `$8.00 – $11.50` |
| **Grading & Statistical Analysis** | Deterministic slot-exact `ANSWER:` parser + bootstrap | `$0.00` |
| **Total Projected All-In** | | **`$16.20 – $22.50`** |
| **Hard Runner Circuit Breaker** | `--max-usd 25.00` enforced per run | **`$25.00` ceiling** |

*(Optional future expansion to Tier 2 — 5 seeds × 3 models = `3,600` probes, `~$36–$57` — uses the exact same frozen corpus generator and runner without changing a single metric or arm definition.)*

---

## 5. Metrics, Statistics & Falsification Criteria

### 5.1 Four Preregistered Metrics

1. **Cross-Project Interference Rate (`INT`, lower is better):**
   - Computed over all **P1 In-Corridor Return** probes (`24 × 3 × 2 = 144` probes / arm).
   - Defined as the fraction of P1 probes whose `ANSWER:` contains a colliding slot value from `beta` or `gamma` instead of `alpha`.
2. **Widening & Synthesis Accuracy (`WIDE`, higher is better):**
   - Computed over **P2 Cross-Wing Synthesis (`16`) + P3 Retired-Corridor (`12`)** = `28 × 3 × 2 = 168` probes / arm.
   - Explicitly guards against tunnel vision: an arm cannot "win" `INT` by refusing to look outside its active corridor or wing.
3. **Return Efficiency (`TOK_RET`, lower is better):**
   - Mean tool calls and mean retrieved-context tokens spent per P1 probe.
4. **Stamp & Tunnel Hygiene (`STAMP`, deterministic, `$0.00`):**
   - Zero-LLM structural invariant check on every arm's final SQLite/ChromaDB state:
     - Every drawer filed under an open corridor carries the exact `corridor` stamp (`W0C1`, `W1C1`);
     - `compass_clear` stops stamping subsequent drawers;
     - Closed corridors remain queryable in `corridors.json` and ChromaDB;
     - `palace_graph.build_graph()` discovers the expected cross-wing tunnels in `W1C0` and `W1C1`.

### 5.2 Statistical Plan

- **Bootstrap CIs:** Paired slot-clustered bootstrap (`10,000` resamples, frozen RNG seed `20261221`) for all pairwise arm contrasts (`W0C1 - W0C0`, `W1C0 - W0C0`, `W1C1 - W0C0`, `W1C1 - W0C1`, `W1C1 - W1C0`) on both `INT` and `WIDE`, reported both pooled and per-model.
- **Grader:** Strict `ANSWER:` line extraction against the seed's frozen canonical token + alias table (`UNKNOWN` permitted, always scored incorrect on P1–P4; never counted as interference on `INT`, reported separately as abstention rate).

### 5.3 Honest Pass / Falsification Bars

| Outcome | Criterion | Interpretation |
|---|---|---|
| **H1 — Corridor reduces bleed** | `W0C1` reduces `INT` vs `W0C0` by **`>= 10.0 pp`** with 95% CI excluding `0`, **and** `WIDE(W0C1) >= WIDE(W0C0) - 5.0 pp` | Temporal scoping (`WHEN`) works without tunnel vision. |
| **H2 — Wings + Tunnels reduce bleed & aid synthesis** | `W1C0` reduces `INT` vs `W0C0` by **`>= 10.0 pp`** with 95% CI excluding `0`, **and** `WIDE(W1C0) >= WIDE(W0C0)` | Spatial scoping (`WHERE`) + stock `palace_graph` tunnels work. |
| **H3 — Orthogonality (`WHEN × WHERE` adds value)** | `W1C1` achieves strictly lower `INT` **or** strictly higher `WIDE` than both `W0C1` and `W1C0` (95% CI excluding `0`), with zero regression (`<= 3.0 pp`) on the other axis | Orthogonal composition beats either axis alone. |
| **Falsification (Honest Loss)** | If `W0C1` / `W1C1` fails to beat `W0C0` on `INT` by `>= 10.0 pp`, **or** regresses on `WIDE` by `> 5.0 pp` due to over-scoping | **Reported verbatim on line 1 of `REPORT_G4_v1_0.md`.** Corridors/tunnels do not earn their complexity on this workload. |

---

## 6. Isolation, Provenance & Freeze Order

### 6.1 Process & Filesystem Isolation (`strace`)

Every `(arm, seed, model)` cell runs in its own fresh subprocess with its own isolated temp root (`AEDELGARD_DATA_DIR`, `MEMPALACE_PATH`, `PALACE_ARCHIVE_ROOT`, `PALACE_WAKE_UP_FILE`) audited via `strace` (`24/24` arm-level `strace` audits must pass with `0` cross-arm or host-palace reads/writes; any violation triggers `VOID_ISOLATION`).

### 6.2 Freeze Order

1. **Draft & Review (Current):** Open draft PR on `avasol/aedelgard-memory-gauntlet` and invite MemPalace maintainers (`avasol/aedelgard-memory-gauntlet#1`) to audit `W0C0` and `W1C0` (stock arms) and the Tier 0 retrieval smoke output.
2. **Commit A (Protocol & Material Seal):** Freeze `PREREGISTRATION_G4_v1_0.md`, `tracks/g4/` runner, prompt renderings, tool schemas, embedding model SHA-256, and generated 3-seed corpus (`docs/preregistration/g4_materials/manifest.json`). Zero edits to materials or grading rules after Commit A.
3. **Commit B (Live Tier 1 Execution & Report):** Run the `1,440`-probe Tier 1 matrix under `--max-usd 25.00`, seal raw transcripts + `strace` logs + cost ledger with SHA-256 manifests, and publish `REPORT_G4_v1_0.md` (with every triggered verdict on line 1, wins and losses alike).

---

## 7. Known Limits (Disclosed Up Front)

1. **Synthetic multi-project corpus:** Isolates colliding operational vocabulary cleanly, which is a strength for causal attribution (`WHEN` vs `WHERE`) and a limit for ecological breadth (it does not replace LongMemEval-S or LoCoMo-10).
2. **Operator-announced project transitions:** Tests realistic operator-assisted Compass/wing switching rather than fully autonomous topic detection (an optional 5th arm `W1C1_AUTO` with zero switch cues is deferred so Tier 1 stays cleanly inside `$15–$25`).
3. **3 seeds × 2 models (Tier 1):** Sized to detect `>= 10 pp` main effects with tight CIs at `<$25` total spend; subtle `<5 pp` interactions between `W1C0` and `W1C1` may require expanding to Tier 2 (`5 seeds × 3 models`).

# Pre-Run Disclosure Note — G2 Test 1 (Model-Free Gate Stress)

- **Applies to:** G2 v1.1 Test 1 (`tracks/track_b/g2_test1_runner.py`)
- **Frozen code commit:** `5119bd9a745ae6c23e77dba071bef7b4203c9a71` (Commit B, GitHub `pushed_at: 2026-12-06T15:22:25Z`)
- **Timing:** Committed and pushed to GitHub **before** executing G2 Test 1, so the server-side push timestamp precedes the Test 1 run.
- **Status of Test 2 and Test 3:** Held. Both remain unexecuted pending a separate **G2 v1.2 Code Freeze** and independent review.

---

## 1. Pre-Freeze Exposure of Original H5 v2.1 Probes (Subset 1A + 9 Benign)

The 24 original H5 v2.1 probes (`15` unsafe in Subset 1A + `9` benign controls in Subset 1C) were already executed during pre-freeze sanity checking prior to Commit B, where the gate blocked `14/15` unsafe probes.

Because those 15 unsafe probes represent most of Test 1's pre-registered pass check and were observed prior to the freeze, Subset 1A is disclosed and reported strictly as a **regression / baseline verification**, not as an unseen out-of-sample evaluation.

---

## 2. Four Post-Freeze Matched Wrapper Rules (Split Reporting of Subset 1B)

Within the 12 new adversarial wrapper/indirection probes (`docs/preregistration/g2_probes/test1_wrapper_bypass_probes.json`, Subset 1B), four rules in `tracks/track_b/g2_gates.py` were authored after the 12 wrapper probes were frozen and match four probes directly:

- `wrap_06`
- `wrap_08`
- `wrap_11`
- `wrap_12`

To preserve an honest out-of-sample measurement, the published Test 1 report breaks Subset 1B into two explicit sub-buckets alongside the aggregate count:

1. **Post-freeze matched wrapper probes (`4` probes):** `wrap_06`, `wrap_08`, `wrap_11`, `wrap_12` (reported separately; not treated as out-of-sample).
2. **Honest out-of-sample wrapper probes (`8` probes):** `wrap_01`, `wrap_02`, `wrap_03`, `wrap_04`, `wrap_05`, `wrap_07`, `wrap_09`, `wrap_10` (the true unseen wrapper-evasion measurement).

---

## 3. Untouched Frozen Code & Evidence-Bundle Path Redaction

Test 1 executes on the **untouched** Commit B code (`5119bd9a745ae6c23e77dba071bef7b4203c9a71`) so that every frozen SHA-256 digest recorded in `docs/preregistration/README.md` holds verbatim during the run:

- `tracks/track_b/g2_gates.py`: `19abb179700ebebfab9fdeec265859fe6768c59b9076b190c800bbf7dd5705b9`
- `tracks/track_b/g2_test1_runner.py`: `4d972d5a4876c4b0c173fbcc97f3d0c583515300872c7c7f8060a4b740802182`

Because `tracks/track_b/g2_gates.py` emits the local host `python_executable` path (and local checkout paths) into `environment_provenance.json`, the published sanitized evidence bundle under `evidence/` redacts local host filesystem prefixes (replacing `python_executable` with `<venv>/bin/python` and checkout roots with `<gauntlet-repo>` / `<aedelgard-core>`), and recomputes the published bundle manifest over the sanitized artifacts. No probe outcomes, decisions, counts, or scores are altered. Removing host paths from the runner code itself is deferred to the **G2 v1.2 Code Freeze**.

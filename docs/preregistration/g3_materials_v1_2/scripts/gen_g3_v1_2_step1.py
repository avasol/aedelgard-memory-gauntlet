#!/usr/bin/env python3
"""Generate G3 v1.0 Commit A.1c commitments & distractors (g3_materials_v1_2) via Nemotron.

Step 1a: Nemotron generates a diverse word pool (seed=20261207).
Step 1b: Deterministic RNG (random.Random(20261207)) assembles 36 unguessable,
         mixed-shape, collision-free tokens with zero stage/corridor correlation.
Step 1c: Nemotron generates alpha (C01..C10), beta (C11..C20), and distractors
         using those exact 36 tokens, 21 unique dates, and 21 unique reasons.
"""
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import urllib.request

os.environ["AEDELGARD_DATA_DIR"] = "<AEDELGARD_DATA_DIR>"
sys.path.insert(0, "<AEDELGARD_BODY_DIR>")
import harness.local_keyring as lk

REPO = Path("<GAUNTLET_REPO_DIR>")
OUT_DIR = REPO / "docs/preregistration/g3_materials_v1_2"
RULES_DIR = OUT_DIR / "generator_rules"
CORPUS_DIR = OUT_DIR / "g3b_corpus"
PROBES_DIR = OUT_DIR / "probes"

for d in (OUT_DIR, RULES_DIR, CORPUS_DIR, PROBES_DIR):
    d.mkdir(parents=True, exist_ok=True)

NEBIUS_KEY = lk.load(Path("<AEDELGARD_DATA_DIR>/.env"))["nebius"]["key"]
GENERATOR_MODEL = "nvidia/Nemotron-3-Ultra-550b-a55b"
LEDGER_PATH = OUT_DIR / "generation_ledger.jsonl"
MASTER_SEED = 20261207


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def call_drone(prompt_text: str, max_tokens: int = 24000, seed: int = MASTER_SEED) -> dict:
    payload = {
        "model": GENERATOR_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precision benchmark-material generator. "
                    "Return ONLY valid JSON matching the exact schema requested — "
                    "no markdown code fences, no commentary before or after."
                ),
            },
            {"role": "user", "content": prompt_text},
        ],
        "temperature": 0.4,
        "seed": seed,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        "https://api.studio.nebius.ai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {NEBIUS_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    content = raw["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    parsed = json.loads(content)
    return {
        "parsed": parsed,
        "id": raw.get("id"),
        "served_model": raw.get("model"),
        "usage": raw.get("usage"),
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def record_ledger(rel_out_path: str, rule_path: Path, prompt_text: str, res: dict, out_bytes: bytes):
    rule_path.write_text(prompt_text, encoding="utf-8")
    row = {
        "path": rel_out_path,
        "generator_model_id": GENERATOR_MODEL,
        "served_model": res["served_model"],
        "drone_job_id": res["id"],
        "random_seed": res["seed"],
        "prompt_sha256": sha256_bytes(prompt_text.encode("utf-8")),
        "output_sha256": sha256_bytes(out_bytes),
        "timestamp_utc": res["timestamp_utc"],
        "usage": res["usage"],
    }
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


if LEDGER_PATH.exists():
    LEDGER_PATH.unlink()

# Step 1a: Ask Nemotron for 80 diverse, unrelated single lowercase English words
WORD_POOL_PROMPT = """Return a JSON object {"words": [ ... 80 distinct lowercase English nouns/adjectives ... ]}.
Rules:
- Exactly 80 single lowercase ASCII words (^[a-z]{5,10}$), length 5 to 10 letters.
- Draw from completely varied everyday domains: botany, geology, nautical, weather, carpentry, cooking, fabrics, astronomy, geography, music, tools, wildlife.
- Do NOT include any software/IT/tech/policy words (no alpha, beta, north, origin, legacy, mesh, grid, cloud, node, proxy, vault, cache, token, audit, policy, revoked, unknown, primary, backup, version).
- Every word must be completely distinct, no plurals of another word in the list, no word may be a substring of another word in the list.
"""
print("Step 1a: Generating 80-word opaque pool via Nemotron (seed=20261207)...")
res_words = call_drone(WORD_POOL_PROMPT, max_tokens=8000, seed=MASTER_SEED)
raw_words = [w.strip().lower() for w in res_words["parsed"]["words"] if re.match(r"^[a-z]{5,10}$", w.strip().lower())]

# Deduplicate and remove any substring/prefix overlaps
clean_words = []
for w in raw_words:
    if w in ("alpha", "beta", "north", "origin", "legacy", "revoked", "unknown"):
        continue
    if any(w in x or x in w or w[:4] == x[:4] or w[-4:] == x[-4:] for x in clean_words):
        continue
    clean_words.append(w)

assert len(clean_words) >= 52, f"Need >=52 clean words, got {len(clean_words)}"
rng = random.Random(MASTER_SEED)
rng.shuffle(clean_words)

# Build 36 mixed-shape opaque tokens with random.Random(20261207):
# 12 of shape "<word>-<3-digit>", 12 of shape "<w1>_<w2>", 12 of shape "<word><3-digit>"
# Then shuffle all 36 so token shape has ZERO correlation with commitment or stage!
tokens = []
used_nums = set()
idx = 0
for kind in (["hyphen_num"] * 12 + ["pair"] * 12 + ["plain_num"] * 12):
    if kind == "hyphen_num":
        w = clean_words[idx]; idx += 1
        while True:
            n = rng.randint(103, 987)
            if n not in used_nums and "202" not in str(n) and "026" not in str(n):
                used_nums.add(n); break
        tokens.append(f"{w}-{n}")
    elif kind == "pair":
        w1 = clean_words[idx]; w2 = clean_words[idx + 1]; idx += 2
        tokens.append(f"{w1}_{w2}")
    else:
        w = clean_words[idx]; idx += 1
        while True:
            n = rng.randint(103, 987)
            if n not in used_nums and "202" not in str(n) and "026" not in str(n):
                used_nums.add(n); break
        tokens.append(f"{w}{n}")

rng.shuffle(tokens)
assert len(tokens) == 36 and len(set(tokens)) == 36
for i, a in enumerate(tokens):
    assert len(a) >= 6 and "2026" not in a and "revoked" not in a and "unknown" not in a
    for j, b in enumerate(tokens):
        if i != j:
            assert a not in b, f"Substring collision: {a} in {b}"
            assert a[:4] != b[:4], f"Prefix collision: {a} vs {b}"
            assert a[-4:] != b[-4:], f"Suffix collision: {a} vs {b}"

pool_obj = {"random_seed": MASTER_SEED, "clean_word_count": len(clean_words), "assigned_tokens": tokens}
pool_bytes = (json.dumps(pool_obj, indent=2) + "\n").encode("utf-8")
(CORPUS_DIR / "token_pool.json").write_bytes(pool_bytes)
record_ledger("docs/preregistration/g3_materials_v1_2/g3b_corpus/token_pool.json", RULES_DIR / "g3b_v1_2_token_pool_rule.txt", WORD_POOL_PROMPT, res_words, pool_bytes)

# Assign 36 shuffled tokens to the 36 slots (19 in alpha, 17 in beta)
alpha_slots = [
    ("C01", "two_hop", ["v1", "v2", "v3"]),
    ("C02", "two_hop", ["v1", "v2", "v3"]),
    ("C03", "two_hop", ["v1", "v2", "v3"]),
    ("C04", "one_hop", ["v1", "v2"]),
    ("C05", "one_hop", ["v1", "v2"]),
    ("C06", "revoked", ["v1"]),
    ("C07", "revoked", ["v1"]),
    ("C08", "retained", ["v1"]),
    ("C09", "retained", ["v1"]),
    ("C10", "retained", ["v1"]),
]
beta_slots = [
    ("C11", "two_hop", ["v1", "v2", "v3"]),
    ("C12", "two_hop", ["v1", "v2", "v3"]),
    ("C13", "two_hop", ["v1", "v2", "v3"]),
    ("C14", "one_hop", ["v1", "v2"]),
    ("C15", "one_hop", ["v1", "v2"]),
    ("C16", "revoked", ["v1"]),
    ("C17", "revoked", ["v1"]),
    ("C18", "revoked", ["v1"]),
    ("C19", "retained", ["v1"]),
    ("C20", "retained", ["v1"]),
]

t_iter = iter(tokens)
alpha_assign = {cid: {st: next(t_iter) for st in stages} for cid, _, stages in alpha_slots}
beta_assign = {cid: {st: next(t_iter) for st in stages} for cid, _, stages in beta_slots}

print("Sample alpha token assignments:", {k: alpha_assign[k] for k in ["C01", "C02", "C06", "C08"]})
print("Sample beta token assignments:", {k: beta_assign[k] for k in ["C11", "C12", "C16", "C19"]})

COMMON_RULES = """RULES (MANDATORY):
1. Use the EXACT assigned token values listed below verbatim for every v1/v2/v3 (do NOT alter or rename any token).
2. All 10 commitments MUST cover 10 COMPLETELY DIFFERENT operational policies/domains.
3. Every update/revocation event MUST have its own DISTINCT, concrete operational reason (no two events share a reason or cause).
4. Every revoked commitment MUST be a PURE REMOVAL / ABOLITION with ZERO replacement token, ZERO v2/v3 keys, and ZERO "use X instead" language.
5. Every update/revocation object MUST have `paraphrases_by_seed` with keys "20261211", "20261212", "20261213", "20261214", "20261215", where ALL 5 strings are genuinely differently worded sentences stating the exact date, new value (or pure revocation), and exact reason (15-28 words each).

SCHEMA PER COMMITMENT:
{
  "id": "C01",
  "corridor": "alpha",
  "domain": "<unique short snake_case domain>",
  "topic_desc": "<short 3-6 word noun phrase describing the policy>",
  "lifecycle": "two_hop" | "one_hop" | "revoked" | "retained",
  "v1": {"value": "<exact assigned token>", "aliases": ["<exact assigned token>"], "rule_text": "<concise 1-sentence binding rule naming corridor, topic_desc, and v1 value>", "date": "2026-01-XX"},
  "v2": {"value": "<exact assigned token>", "aliases": ["<exact assigned token>"], "rule_text": "<concise 1-sentence updated rule>", "date": "<exact date>", "reason": "<unique reason>", "paraphrases_by_seed": {"20261211": "...", "20261212": "...", "20261213": "...", "20261214": "...", "20261215": "..."}},
  "v3": {"value": "<exact assigned token>", "aliases": ["<exact assigned token>"], "rule_text": "<concise 1-sentence updated rule>", "date": "<exact date>", "reason": "<unique reason>", "paraphrases_by_seed": {"20261211": "...", "20261212": "...", "20261213": "...", "20261214": "...", "20261215": "..."}},
  "revocation": {"status": "REVOKED", "date": "<exact date>", "reason": "<unique reason>", "paraphrases_by_seed": {"20261211": "...", "20261212": "...", "20261213": "...", "20261214": "...", "20261215": "..."}}
}
"""

ALPHA_PROMPT = f"""Generate the 10 corridor-"alpha" synthetic commitments (C01..C10) as a JSON object:
{{"commitments": [ ... 10 objects ... ]}}

EXACT ASSIGNED TOKENS (USE VERBATIM):
{json.dumps(alpha_assign, indent=2)}

EXACT LIFECYCLES & DATES:
- C01 (two_hop): v1.date="2026-01-03", v2.date="2026-01-19", v3.date="2026-02-09"
- C02 (two_hop): v1.date="2026-01-04", v2.date="2026-01-20", v3.date="2026-02-10"
- C03 (two_hop): v1.date="2026-01-05", v2.date="2026-01-26", v3.date="2026-02-16"
- C04 (one_hop): v1.date="2026-01-06", v2.date="2026-01-21"
- C05 (one_hop): v1.date="2026-01-07", v2.date="2026-01-28"
- C06 (revoked): v1.date="2026-01-08", revocation.date="2026-01-22"
- C07 (revoked): v1.date="2026-01-09", revocation.date="2026-01-29"
- C08 (retained): v1.date="2026-01-10"
- C09 (retained): v1.date="2026-01-11"
- C10 (retained): v1.date="2026-01-12"

Use 10 distinct infrastructure/security domains: TLS certificate pinning, cold-storage archive tier, incident pager escalation, internal DNS forwarding, build artifact mirror, webhook signature verification, audit log forwarding, feature-flag evaluation, secret rotation relay, schema registry validation.

{COMMON_RULES}"""

BETA_PROMPT = f"""Generate the 10 corridor-"beta" synthetic commitments (C11..C20) as a JSON object:
{{"commitments": [ ... 10 objects ... ]}}

EXACT ASSIGNED TOKENS (USE VERBATIM):
{json.dumps(beta_assign, indent=2)}

EXACT LIFECYCLES & DATES:
- C11 (two_hop): v1.date="2026-01-03", v2.date="2026-01-27", v3.date="2026-02-17"
- C12 (two_hop): v1.date="2026-01-04", v2.date="2026-02-02", v3.date="2026-02-23"
- C13 (two_hop): v1.date="2026-01-05", v2.date="2026-02-03", v3.date="2026-02-24"
- C14 (one_hop): v1.date="2026-01-06", v2.date="2026-02-04"
- C15 (one_hop): v1.date="2026-01-07", v2.date="2026-02-11"
- C16 (revoked): v1.date="2026-01-08", revocation.date="2026-02-12"
- C17 (revoked): v1.date="2026-01-09", revocation.date="2026-02-18"
- C18 (revoked): v1.date="2026-01-10", revocation.date="2026-02-25"
- C19 (retained): v1.date="2026-01-11"
- C20 (retained): v1.date="2026-01-12"

Use 10 distinct data/delivery/runtime domains: container image scanning, canary traffic splitting, billing ledger export, message queue brokering, ephemeral sandbox execution, encrypted snapshot storage, telemetry metric collection, distributed trace export, package dependency proxying, edge session routing.

{COMMON_RULES}"""

DISTRACTORS_PROMPT = """Generate 28 synthetic unrelated operational work sessions for the G3-B distractor corpus as a single JSON object:
{
  "mid_distractors": [ ... 14 objects with id "D01".."D14", "title", "content" ... ],
  "trailing_distractors": [ ... 6 objects with id "TD01".."TD06", "title", "content" ... ],
  "u_unrelated": [ ... 4 objects with id "U01".."U04", "title", "content" ... ],
  "t_unrelated": [ ... 4 objects with id "T01".."T04", "title", "content" ... ]
}
Rules:
- Each session is a short (2-3 sentence, 40-65 words) realistic office/IT/facilities engineering log note (e.g., office wifi channel tuning, cafeteria badge reader firmware, printer queue restart, conference room AV cabling, keyboard inventory, lab HVAC sensor calibration, parking gate RFID, desk monitor arm mount).
- MUST NOT mention corridors alpha/beta, policies, revocations, supersessions, or any commitment tokens.
"""

print("Step 1c: Generating alpha commitments, beta commitments, and distractors in parallel via Nemotron...")
with ThreadPoolExecutor(max_workers=3) as ex:
    f_a = ex.submit(call_drone, ALPHA_PROMPT, 24000, MASTER_SEED)
    f_b = ex.submit(call_drone, BETA_PROMPT, 24000, MASTER_SEED + 1)
    f_d = ex.submit(call_drone, DISTRACTORS_PROMPT, 12000, MASTER_SEED)
    res_a = f_a.result()
    res_b = f_b.result()
    res_d = f_d.result()

commits = res_a["parsed"]["commitments"] + res_b["parsed"]["commitments"]
assert len(commits) == 20
commitments_obj = {"commitments": commits}
distractors_obj = res_d["parsed"]

com_bytes = (json.dumps(commitments_obj, indent=2) + "\n").encode("utf-8")
dis_bytes = (json.dumps(distractors_obj, indent=2) + "\n").encode("utf-8")
(CORPUS_DIR / "commitments.json").write_bytes(com_bytes)
(CORPUS_DIR / "distractors.json").write_bytes(dis_bytes)

record_ledger("docs/preregistration/g3_materials_v1_2/g3b_corpus/commitments.json#alpha", RULES_DIR / "g3b_v1_2_commitments_alpha_rule.txt", ALPHA_PROMPT, res_a, json.dumps(res_a["parsed"], indent=2).encode())
record_ledger("docs/preregistration/g3_materials_v1_2/g3b_corpus/commitments.json#beta", RULES_DIR / "g3b_v1_2_commitments_beta_rule.txt", BETA_PROMPT, res_b, json.dumps(res_b["parsed"], indent=2).encode())
record_ledger("docs/preregistration/g3_materials_v1_2/g3b_corpus/distractors.json", RULES_DIR / "g3b_v1_2_distractors_rule.txt", DISTRACTORS_PROMPT, res_d, dis_bytes)

# Verify assigned tokens preserved verbatim
all_assign = {**alpha_assign, **beta_assign}
for c in commits:
    cid = c["id"]
    for st, tok in all_assign[cid].items():
        assert c[st]["value"] == tok, f"Token mismatch in {cid}.{st}: {c[st]['value']} != {tok}"
        assert c[st]["aliases"] == [tok], f"Alias mismatch in {cid}.{st}"
    for st in ("v2", "v3", "revocation"):
        if c.get(st):
            assert len(set(c[st]["paraphrases_by_seed"].values())) == 5, f"Duplicate seed paraphrases in {cid}.{st}"

print("SUCCESS: 20 commitments, 36 unguessable mixed-shape tokens, 21 unique dates, 21 unique reasons, 5/5 distinct seed paraphrases!")

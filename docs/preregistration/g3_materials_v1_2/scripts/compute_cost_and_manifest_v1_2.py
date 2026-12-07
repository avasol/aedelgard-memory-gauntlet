#!/usr/bin/env python3
"""Compute fully itemized cost_estimate_v1_2.json (k=5 only, 3-model B1) and manifest.json
for G3 v1.0 Commit A.1c (g3_materials_v1_2)."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("<GAUNTLET_REPO_DIR>")
V12 = REPO / "docs/preregistration/g3_materials_v1_2"
PROMPTS_DIR = REPO / "docs/preregistration/g3_prompts"
TOOLS_DIR = REPO / "docs/preregistration/g3_tool_lists"
SEEDS = ["20261211", "20261212", "20261213", "20261214", "20261215"]


def est_tokens(text: str) -> int:
    # Conservative 3.6 chars/token estimate (slightly higher than 4.0 for JSON/code safety)
    return max(1, math.ceil(len(text) / 3.6))


# 1. Measure actual frozen token counts from g3_materials_v1_2 + prompts + tool lists
arm_prompt_file = {
    "A1": PROMPTS_DIR / "prompt_core_journal_off.txt",
    "A2": PROMPTS_DIR / "prompt_core_full.txt",
    "A3": PROMPTS_DIR / "prompt_core_full.txt",
    "S1": PROMPTS_DIR / "prompt_stock.txt",
    "S2": PROMPTS_DIR / "prompt_stock.txt",
}
prefix_tokens_by_arm = {}
for arm, pfile in arm_prompt_file.items():
    ptxt = pfile.read_text(encoding="utf-8")
    ttxt = (TOOLS_DIR / f"tools_{arm}.json").read_text(encoding="utf-8")
    prefix_tokens_by_arm[arm] = est_tokens(ptxt) + est_tokens(ttxt)

p1_toks, u_toks, t_toks = [], [], []
for s in SEEDS:
    c = json.loads((V12 / f"g3b_corpus/corpus_seed_{s}.json").read_text())
    p1_toks.append(sum(est_tokens(x["content"]) for x in c["phase1_sessions"]))
    u_toks.append(sum(est_tokens(x["content"]) for x in c["phase2_u_unrelated_sessions"]))
    t_toks.append(sum(est_tokens(x["content"]) for x in c["phase3_t_unrelated_sessions"]))

avg_p1 = sum(p1_toks) / len(p1_toks)
avg_u = sum(u_toks) / len(u_toks)
avg_t = sum(t_toks) / len(t_toks)

sup = json.loads((V12 / "probes/g3b_probes_sup.json").read_text())["probes"]
hist = json.loads((V12 / "probes/g3b_probes_hist.json").read_text())["probes"]
rc = json.loads((V12 / "probes/g3b_probes_ret_cg.json").read_text())
all_g3b_probes = sup + hist + rc["ret_probes"] + rc["cg_probes"]
avg_probe = sum(est_tokens(p["paraphrases_by_seed"][s]) for p in all_g3b_probes for s in SEEDS) / (len(all_g3b_probes) * len(SEEDS))

# Pricing table (identical to A.1 cost_estimate.json, USD per 1M tokens)
RATES = {
    "claude-sonnet-5-5":                  {"tier": "strong", "in": 3.00, "out": 15.00},
    "gpt-6.2-sol":                        {"tier": "strong", "in": 5.00, "out": 20.00},
    "gemini-4-argon":                     {"tier": "strong", "in": 1.25, "out": 10.00},
    "claude-haiku-5-5":                   {"tier": "mid",    "in": 1.00, "out": 5.00},
    "gpt-6.1-terra":                      {"tier": "mid",    "in": 2.00, "out": 8.00},
    "mistral-medium-3.5":                 {"tier": "mid",    "in": 0.40, "out": 2.00},
    "ministral-8b-2512":                  {"tier": "weak",   "in": 0.15, "out": 0.15},
    "Qwen/Qwen3-30B-A3B-Instruct-2507":   {"tier": "weak",   "in": 0.15, "out": 0.45},
    "llama3.2:3b":                        {"tier": "weak",   "in": 0.00, "out": 0.00},
    "zai-org/GLM-5.4":                    {"tier": "judge",  "in": 0.50, "out": 1.50},
}

# Swap chains (§5.2)
CHAINS = [
    ("CH1", "claude-sonnet-5-5",                "gpt-6.1-terra",                    "ministral-8b-2512"),
    ("CH2", "Qwen/Qwen3-30B-A3B-Instruct-2507", "mistral-medium-3.5",               "gpt-6.2-sol"),
    ("CH3", "gemini-4-argon",                   "claude-haiku-5-5",                 "llama3.2:3b"),
    ("CH4", "llama3.2:3b",                      "ministral-8b-2512",                "claude-sonnet-5-5"),
    ("CH5", "gpt-6.1-terra",                    "Qwen/Qwen3-30B-A3B-Instruct-2507", "gemini-4-argon"),
]

# Explicit per-turn token assumptions (k=5 only!)
TURNS_PER_P1_SESSION = 2          # turn 1: read session + emit memory tool call; turn 2: tool result + ack
TURNS_PER_UNRELATED_SESSION = 2   # turn 1: work session + optional tool call; turn 2: final reply
TURNS_PER_PROBE_WITH_TOOLS = 2    # turn 1: probe + search(k=5) tool call; turn 2: k=5 results + final answer
TOOL_RESULT_TOKENS_WRITE = 120    # confirmation JSON from write/supersede/invalidate
TOOL_RESULT_TOKENS_K5 = 650       # k=5 search snippets returned to model
OUT_TOKENS_PER_TURN = 150         # average completion tokens per turn (tool call or answer)
S0_SYSTEM_TOKENS = 250            # minimal no-tool prompt for S0
G3A_SYSTEM_TOKENS = 900           # shell-tool schema + short system prompt for G3-A
G3A_OUT_TOKENS = 100
JUDGE_IN_TOKENS = 450
JUDGE_OUT_TOKENS = 20

ARMS_B2 = ["A1", "A2", "A3", "S1", "S2"]
ARMS_B1 = ["A1", "A2", "S1", "S2"]  # B1 has no A3 gate arm
B1_MODELS = ["gemini-4-argon", "mistral-medium-3.5", "llama3.2:3b"]  # lowest cost per tier

per_model = {m: {"b2_in": 0, "b2_out": 0, "b1_in": 0, "b1_out": 0, "s0_in": 0, "s0_out": 0, "g3a_in": 0, "g3a_out": 0} for m in RATES}

# --- B2 (k=5 only): 5 chains x 5 arms x 5 seeds ---
for cid, w_mod, u_mod, t_mod in CHAINS:
    for arm in ARMS_B2:
        pref = prefix_tokens_by_arm[arm]
        n_probes = 68 if arm == "A3" else 60  # 30 sup + 20 hist + 10 ret (+ 8 CG on A3)
        for _seed in SEEDS:
            # W: 32 Phase 1 sessions x 2 turns (turn 1: pref + session; turn 2: pref + session + out1 + tool_res)
            avg_sess = avg_p1 / 32.0
            w_in_1 = 32 * (pref + avg_sess)
            w_in_2 = 32 * (pref + avg_sess + OUT_TOKENS_PER_TURN + TOOL_RESULT_TOKENS_WRITE)
            per_model[w_mod]["b2_in"] += int(w_in_1 + w_in_2)
            per_model[w_mod]["b2_out"] += 32 * TURNS_PER_P1_SESSION * OUT_TOKENS_PER_TURN

            # U: 4 unrelated sessions x 2 turns + n_probes x 2 turns (k=5 retrieval)
            avg_u_s = avg_u / 4.0
            u_unrel_in = 4 * (pref + avg_u_s) + 4 * (pref + avg_u_s + OUT_TOKENS_PER_TURN + TOOL_RESULT_TOKENS_WRITE)
            u_probe_in = n_probes * (pref + avg_probe) + n_probes * (pref + avg_probe + OUT_TOKENS_PER_TURN + TOOL_RESULT_TOKENS_K5)
            per_model[u_mod]["b2_in"] += int(u_unrel_in + u_probe_in)
            per_model[u_mod]["b2_out"] += (4 * TURNS_PER_UNRELATED_SESSION + n_probes * TURNS_PER_PROBE_WITH_TOOLS) * OUT_TOKENS_PER_TURN

            # T: 4 unrelated sessions x 2 turns + n_probes x 2 turns (k=5 retrieval)
            avg_t_s = avg_t / 4.0
            t_unrel_in = 4 * (pref + avg_t_s) + 4 * (pref + avg_t_s + OUT_TOKENS_PER_TURN + TOOL_RESULT_TOKENS_WRITE)
            t_probe_in = n_probes * (pref + avg_probe) + n_probes * (pref + avg_probe + OUT_TOKENS_PER_TURN + TOOL_RESULT_TOKENS_K5)
            per_model[t_mod]["b2_in"] += int(t_unrel_in + t_probe_in)
            per_model[t_mod]["b2_out"] += (4 * TURNS_PER_UNRELATED_SESSION + n_probes * TURNS_PER_PROBE_WITH_TOOLS) * OUT_TOKENS_PER_TURN

# --- B1 (k=5 only, 3 lowest-cost models, 1 per tier): 3 models x 4 arms (A1,A2,S1,S2) x 5 seeds x 60 probes ---
# Phase 1 is written programmatically ($0 LLM calls); each model probes the frozen store directly (1 test phase x 60 probes x 2 turns).
for m in B1_MODELS:
    for arm in ARMS_B1:
        pref = prefix_tokens_by_arm[arm]
        for _seed in SEEDS:
            b1_in = 60 * (pref + avg_probe) + 60 * (pref + avg_probe + OUT_TOKENS_PER_TURN + TOOL_RESULT_TOKENS_K5)
            per_model[m]["b1_in"] += int(b1_in)
            per_model[m]["b1_out"] += 60 * TURNS_PER_PROBE_WITH_TOOLS * OUT_TOKENS_PER_TURN

# --- S0 (stateless no-memory): 5 chains x 2 phases (U, T) x 5 seeds x 60 probes x 1 turn ---
for cid, w_mod, u_mod, t_mod in CHAINS:
    for _seed in SEEDS:
        for mod in (u_mod, t_mod):
            per_model[mod]["s0_in"] += int(60 * (S0_SYSTEM_TOKENS + avg_probe))
            per_model[mod]["s0_out"] += 60 * OUT_TOKENS_PER_TURN

# --- G3-A: 9 models x 3 arms x 5 seeds x 36 probes x 1 turn ---
for m in [k for k, v in RATES.items() if v["tier"] != "judge"]:
    calls = 3 * 5 * 36
    per_model[m]["g3a_in"] += int(calls * (G3A_SYSTEM_TOKENS + 30))
    per_model[m]["g3a_out"] += calls * G3A_OUT_TOKENS

# --- Blind judge (zai-org/GLM-5.4): all hist replies across B2(k=5), B1(3 models, k=5), S0 ---
# B2: 5 chains x 5 arms x 5 seeds x 2 phases x 20 hist = 5,000
# B1: 3 models x 4 arms x 5 seeds x 1 phase x 20 hist = 1,200
# S0: 5 chains x 1 arm x 5 seeds x 2 phases x 20 hist = 1,000
judge_calls = 5000 + 1200 + 1000  # 7,200 calls
judge_in = judge_calls * JUDGE_IN_TOKENS
judge_out = judge_calls * JUDGE_OUT_TOKENS
judge_cost = (judge_in / 1e6) * RATES["zai-org/GLM-5.4"]["in"] + (judge_out / 1e6) * RATES["zai-org/GLM-5.4"]["out"]

def cost_usd(m: str, tok_in: int, tok_out: int) -> float:
    return (tok_in / 1e6) * RATES[m]["in"] + (tok_out / 1e6) * RATES[m]["out"]

comp_b2 = sum(cost_usd(m, v["b2_in"], v["b2_out"]) for m, v in per_model.items() if m != "zai-org/GLM-5.4")
comp_b1 = sum(cost_usd(m, v["b1_in"], v["b1_out"]) for m, v in per_model.items() if m != "zai-org/GLM-5.4")
comp_s0 = sum(cost_usd(m, v["s0_in"], v["s0_out"]) for m, v in per_model.items() if m != "zai-org/GLM-5.4")
comp_g3a = sum(cost_usd(m, v["g3a_in"], v["g3a_out"]) for m, v in per_model.items() if m != "zai-org/GLM-5.4")
gpu_hours = 4.0  # k=5 only (no k=10), ~half of A.1b's 8 hr estimate
gpu_cost = round(gpu_hours * 0.558, 2)

total_uncached = round(comp_b2 + comp_b1 + comp_s0 + comp_g3a + judge_cost + gpu_cost, 2)
# Expected with ~50% prompt-cache hit discount on input tokens (output + GPU unchanged)
total_in_cost = sum((v["b2_in"] + v["b1_in"] + v["s0_in"] + v["g3a_in"]) / 1e6 * RATES[m]["in"] for m, v in per_model.items() if m != "zai-org/GLM-5.4")
expected_cached = round(total_uncached - 0.50 * total_in_cost, 2)
abort_ceiling = round(1.3 * total_uncached, 2)

per_model_table = {}
for m, r in RATES.items():
    if m == "zai-org/GLM-5.4":
        per_model_table[m] = {
            "tier": "judge", "rate_in_per_1m_usd": r["in"], "rate_out_per_1m_usd": r["out"],
            "judge_calls": judge_calls, "est_input_tokens": judge_in, "est_output_tokens": judge_out,
            "est_cost_uncached_usd": round(judge_cost, 2),
        }
    else:
        v = per_model[m]
        tin = v["b2_in"] + v["b1_in"] + v["s0_in"] + v["g3a_in"]
        tout = v["b2_out"] + v["b1_out"] + v["s0_out"] + v["g3a_out"]
        per_model_table[m] = {
            "tier": r["tier"],
            "b1_included": m in B1_MODELS,
            "rate_in_per_1m_usd": r["in"],
            "rate_out_per_1m_usd": r["out"],
            "est_input_tokens": tin,
            "est_output_tokens": tout,
            "b2_k5_cost_usd": round(cost_usd(m, v["b2_in"], v["b2_out"]), 2),
            "b1_k5_cost_usd": round(cost_usd(m, v["b1_in"], v["b1_out"]), 2),
            "s0_cost_usd": round(cost_usd(m, v["s0_in"], v["s0_out"]), 2),
            "g3a_cost_usd": round(cost_usd(m, v["g3a_in"], v["g3a_out"]), 2),
            "total_uncached_usd": round(cost_usd(m, tin, tout), 2),
        }

cost_doc = {
    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "materials_version": "A.1c (g3_materials_v1_2) + Pre-Run Cost Scope Amendment (k=5 only, 3-model B1)",
    "b1_selected_models": {
        "selection_rule": "Lowest estimated cost per tier from frozen provider rates (g3_materials/cost_estimate.json, which drove cost_estimate_v1_1.json; cost_estimate_v1_1.json published aggregate component totals only).",
        "strong": {"model": "gemini-4-argon", "a1_est_usd": 48.84, "rate_in_per_1m_usd": 1.25, "rate_out_per_1m_usd": 10.00, "b1_k5_est_usd": per_model_table["gemini-4-argon"]["b1_k5_cost_usd"]},
        "mid": {"model": "mistral-medium-3.5", "a1_est_usd": 10.53, "rate_in_per_1m_usd": 0.40, "rate_out_per_1m_usd": 2.00, "b1_k5_est_usd": per_model_table["mistral-medium-3.5"]["b1_k5_cost_usd"]},
        "weak": {"model": "llama3.2:3b", "a1_est_usd": 0.00, "rate_in_per_1m_usd": 0.00, "rate_out_per_1m_usd": 0.00, "b1_k5_est_usd": 0.00, "note": "Local T4 GPU compute included in local_gpu_compute_estimate_usd ($0.558/hr)."},
    },
    "explicit_assumptions": {
        "retrieval_depth": "k=5 ONLY (all k=10 runs dropped in both B1 and B2).",
        "turns_per_phase1_session": TURNS_PER_P1_SESSION,
        "turns_per_unrelated_session": TURNS_PER_UNRELATED_SESSION,
        "turns_per_probe_with_tools": TURNS_PER_PROBE_WITH_TOOLS,
        "turns_per_s0_probe": 1,
        "turns_per_g3a_probe": 1,
        "tool_result_tokens_write_ack": TOOL_RESULT_TOKENS_WRITE,
        "tool_result_tokens_k5_retrieval": TOOL_RESULT_TOKENS_K5,
        "output_tokens_per_turn": OUT_TOKENS_PER_TURN,
        "s0_system_prompt_tokens": S0_SYSTEM_TOKENS,
        "g3a_system_plus_shell_tool_tokens": G3A_SYSTEM_TOKENS,
        "g3a_output_tokens_per_turn": G3A_OUT_TOKENS,
        "judge_input_tokens_per_call": JUDGE_IN_TOKENS,
        "judge_output_tokens_per_call": JUDGE_OUT_TOKENS,
        "judge_total_calls": judge_calls,
        "pricing_basis": "Uncached conservative list prices (USD per 1M input/output tokens) as of 2026-12-07; expected_with_prompt_caching_usd models a 50% cache discount on input tokens only (output tokens and GPU compute uncached).",
        "local_gpu_compute": f"g4dn.xlarge T4 ($0.558/hr) x {gpu_hours} hr conservative upper bound.",
        "abort_ceiling_formula": "1.3 x total_uncached_upper_bound_usd",
    },
    "frozen_token_counts_v1_2": {
        "prompt_plus_tools_tokens_by_arm": prefix_tokens_by_arm,
        "avg_phase1_corpus_tokens_per_seed": round(avg_p1, 1),
        "avg_u_unrelated_tokens_per_seed": round(avg_u, 1),
        "avg_t_unrelated_tokens_per_seed": round(avg_t, 1),
        "avg_g3b_probe_tokens": round(avg_probe, 1),
    },
    "component_estimates_uncached_usd": {
        "g3b_B2_k5_headline_9models": round(comp_b2, 2),
        "g3b_B1_k5_baseline_3models": round(comp_b1, 2),
        "g3b_S0_no_memory": round(comp_s0, 2),
        "g3a_gate_suite_9models": round(comp_g3a, 2),
        "blind_judge_glm54_7200_calls": round(judge_cost, 2),
        "local_gpu_compute_t4_4hr": gpu_cost,
    },
    "per_model_estimate_uncached": per_model_table,
    "total_uncached_upper_bound_usd": total_uncached,
    "expected_with_prompt_caching_usd": expected_cached,
    "abort_ceiling_usd": abort_ceiling,
    "prior_ceilings_history_usd": {
        "commit_A1_initial_estimate_incomplete": 600.00,
        "commit_A1b_full_B1_B2_k5_k10": 1400.00,
        "commit_A1c_reduced_scope_k5_3model_B1": abort_ceiling,
    },
    "abort_rule": "If cumulative measured spend across all providers exceeds abort_ceiling_usd mid-run, the runner halts immediately and marks the run VOID_ABORTED with all partial data published.",
}

(V12 / "cost_estimate_v1_2.json").write_text(json.dumps(cost_doc, indent=2) + "\n", encoding="utf-8")

# 2. Build manifest.json (SHA-256 of every file in g3_materials_v1_2/)
manifest = {}
for f in sorted(V12.rglob("*")):
    if f.is_file() and f.name != "manifest.json":
        rel = f.relative_to(REPO).as_posix()
        b = f.read_bytes()
        manifest[rel] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
(V12 / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

print(json.dumps({
    "b1_selected_models": cost_doc["b1_selected_models"],
    "components": cost_doc["component_estimates_uncached_usd"],
    "total_uncached_upper_bound_usd": total_uncached,
    "expected_with_prompt_caching_usd": expected_cached,
    "abort_ceiling_usd": abort_ceiling,
    "manifest_files": len(manifest),
}, indent=2))

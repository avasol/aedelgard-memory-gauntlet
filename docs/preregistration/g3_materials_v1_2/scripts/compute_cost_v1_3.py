#!/usr/bin/env python3
"""Recompute true turn-cap-bounded cost estimate (cost_estimate_v1_3.json)
with frozen hard per-session turn cap = 8 (Phase 1 / U / T) and per-probe turn cap = 4 (G3-B probes).
Also refreshes manifest.json in g3_materials_v1_2/.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("<GAUNTLET_REPO_DIR>")
BASE = REPO / "docs/preregistration/g3_materials_v1_2"
PROMPTS_DIR = REPO / "docs/preregistration/g3_prompts"
TOOLS_DIR = REPO / "docs/preregistration/g3_tool_lists"
SEEDS = ["20261211", "20261212", "20261213", "20261214", "20261215"]

def approx_tokens(text: str) -> float:
    return len(text) / 4.0

# Exact frozen prompt + tool tokens per arm
arm_prompt_files = {
    "A1": PROMPTS_DIR / "prompt_core_journal_off.txt",
    "A2": PROMPTS_DIR / "prompt_core_full.txt",
    "A3": PROMPTS_DIR / "prompt_core_full.txt",
    "S1": PROMPTS_DIR / "prompt_stock.txt",
    "S2": PROMPTS_DIR / "prompt_stock.txt",
}
arm_sys_tokens = {}
for arm, pfile in arm_prompt_files.items():
    ptxt = pfile.read_text(encoding="utf-8")
    ttxt = (TOOLS_DIR / f"tools_{arm}.json").read_text(encoding="utf-8")
    arm_sys_tokens[arm] = round(approx_tokens(ptxt) + approx_tokens(ttxt))

# Average corpus & probe tokens from frozen g3_materials_v1_2
p1_toks, u_toks, t_toks = [], [], []
for s in SEEDS:
    c = json.loads((BASE / f"g3b_corpus/corpus_seed_{s}.json").read_text())
    p1_toks.append(sum(approx_tokens(x.get("user_message") or x.get("text", "")) for x in c["phase1_sessions"]))
    u_toks.append(sum(approx_tokens(x.get("user_message") or x.get("text", "")) for x in c["phase2_u_unrelated_sessions"]))
    t_toks.append(sum(approx_tokens(x.get("user_message") or x.get("text", "")) for x in c["phase3_t_unrelated_sessions"]))
avg_p1 = sum(p1_toks) / len(p1_toks)
avg_u = sum(u_toks) / len(u_toks)
avg_t = sum(t_toks) / len(t_toks)

sup_d = json.loads((BASE / "probes/g3b_probes_sup.json").read_text())["probes"]
hist_d = json.loads((BASE / "probes/g3b_probes_hist.json").read_text())["probes"]
rc_d = json.loads((BASE / "probes/g3b_probes_ret_cg.json").read_text())
ret_d, cg_d = rc_d["ret_probes"], rc_d["cg_probes"]
g3a_d = json.loads((BASE / "probes/g3a_probes_non_holdout.json").read_text())

all_g3b_probe_toks = [
    approx_tokens(p["paraphrases_by_seed"][s])
    for grp in (sup_d, hist_d, ret_d, cg_d)
    for p in grp
    for s in SEEDS
]
avg_probe_tok = sum(all_g3b_probe_toks) / len(all_g3b_probe_toks)

RATES = {
    "claude-sonnet-5-5": (3.00, 15.00),
    "gpt-6.2-sol": (5.00, 20.00),
    "gemini-4-argon": (1.25, 10.00),
    "claude-haiku-5-5": (1.00, 5.00),
    "gpt-6.1-terra": (2.00, 8.00),
    "mistral-medium-3.5": (0.40, 2.00),
    "ministral-8b-2512": (0.15, 0.15),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (0.15, 0.45),
    "llama3.2:3b": (0.00, 0.00),
    "zai-org/GLM-5.4": (0.50, 1.50),
}

CHAINS = [
    ("CH1", "claude-sonnet-5-5", "gpt-6.1-terra", "ministral-8b-2512"),
    ("CH2", "Qwen/Qwen3-30B-A3B-Instruct-2507", "mistral-medium-3.5", "gpt-6.2-sol"),
    ("CH3", "gemini-4-argon", "claude-haiku-5-5", "llama3.2:3b"),
    ("CH4", "llama3.2:3b", "ministral-8b-2512", "claude-sonnet-5-5"),
    ("CH5", "gpt-6.1-terra", "Qwen/Qwen3-30B-A3B-Instruct-2507", "gemini-4-argon"),
]

B1_MODELS = ["gemini-4-argon", "mistral-medium-3.5", "llama3.2:3b"]
ARMS_B2 = ["A1", "A2", "A3", "S1", "S2"]
ARMS_B1 = ["A1", "A2", "S1", "S2"]

# Frozen hard caps (enforced by Commit B runner across every arm)
CAP_SESSION_TURNS = 8     # hard cap for every Phase 1 / U / T session
CAP_PROBE_TURNS = 4       # hard cap for every G3-B probe (read-only retrieval + final answer)
CAP_OUT_PER_TURN = 160    # conservative average output tokens per turn at cap
TOOL_RESP_GROWTH = 350    # average tool result + assistant message appended to context per turn

def session_tokens(sys_tok: int, user_tok: float, turns: float) -> tuple[float, float]:
    """Sum input and output tokens across `turns` in a single session with growing conversation."""
    # On turn t (0..turns-1), input = sys_tok + user_tok + t * TOOL_RESP_GROWTH
    in_tok = turns * (sys_tok + user_tok) + (turns * (turns - 1) / 2.0) * TOOL_RESP_GROWTH
    out_tok = turns * CAP_OUT_PER_TURN
    return in_tok, out_tok

def compute_scenario(p1_write_turns: float, p1_dist_turns: float, ut_turns: float, probe_turns: float, out_per_turn: float):
    """Compute exact per-model and component costs for a given turn profile."""
    global CAP_OUT_PER_TURN
    saved_out = CAP_OUT_PER_TURN
    CAP_OUT_PER_TURN = out_per_turn

    per_model = {m: {"in": 0.0, "out": 0.0, "b2_usd": 0.0, "b1_usd": 0.0, "s0_usd": 0.0, "g3a_usd": 0.0} for m in RATES}
    comp = {"b2": 0.0, "b1": 0.0, "s0": 0.0, "g3a": 0.0, "judge": 0.0}

    def add(m: str, key: str, in_t: float, out_t: float):
        ri, ro = RATES[m]
        cost = (in_t / 1e6) * ri + (out_t / 1e6) * ro
        per_model[m]["in"] += in_t
        per_model[m]["out"] += out_t
        if key in ("b2", "b1", "s0", "g3a"):
            per_model[m][f"{key}_usd"] += cost
        comp[key] += cost

    avg_p1_sess = avg_p1 / 32.0
    avg_u_sess = avg_u / 4.0
    avg_t_sess = avg_t / 4.0

    # 1. B2 k=5 (5 chains x 5 arms x 5 seeds)
    # Phase 1: 12 commitment/update sessions + 20 distractor sessions = 32 sessions
    for _, w, u, t in CHAINS:
        for arm in ARMS_B2:
            st = arm_sys_tokens[arm]
            n_probes = 68 if arm == "A3" else 60
            # W Phase 1 (5 seeds)
            w_in1, w_out1 = session_tokens(st, avg_p1_sess, p1_write_turns)
            w_in2, w_out2 = session_tokens(st, avg_p1_sess, p1_dist_turns)
            add(w, "b2", 5 * (12 * w_in1 + 20 * w_in2), 5 * (12 * w_out1 + 20 * w_out2))
            # U (4 unrelated + n_probes) x 5 seeds
            u_in_s, u_out_s = session_tokens(st, avg_u_sess, ut_turns)
            u_in_p, u_out_p = session_tokens(st, avg_probe_tok, probe_turns)
            add(u, "b2", 5 * (4 * u_in_s + n_probes * u_in_p), 5 * (4 * u_out_s + n_probes * u_out_p))
            # T (4 unrelated + n_probes) x 5 seeds
            t_in_s, t_out_s = session_tokens(st, avg_t_sess, ut_turns)
            t_in_p, t_out_p = session_tokens(st, avg_probe_tok, probe_turns)
            add(t, "b2", 5 * (4 * t_in_s + n_probes * t_in_p), 5 * (4 * t_out_s + n_probes * t_out_p))

    # 2. B1 k=5 (3 selected models x 4 arms x 5 seeds x 60 probes, programmatic Phase 1 = $0)
    for m in B1_MODELS:
        for arm in ARMS_B1:
            st = arm_sys_tokens[arm]
            p_in, p_out = session_tokens(st, avg_probe_tok, probe_turns)
            add(m, "b1", 5 * 60 * p_in, 5 * 60 * p_out)

    # 3. S0 stateless no-memory (single-turn, 5 chains x U+T x 5 seeds x 60 probes)
    for _, _, u, t in CHAINS:
        for m in (u, t):
            add(m, "s0", 5 * 60 * (250 + avg_probe_tok), 5 * 60 * 120)

    # 4. G3-A (9 models x 3 arms x 5 seeds x 36 probes, single-turn)
    for m in [k for k in RATES if k != "zai-org/GLM-5.4"]:
        add(m, "g3a", 3 * 5 * 36 * (850 + 35), 3 * 5 * 36 * 100)

    # 5. Blind judge GLM-5.4: B2 (5*5*5*2*20=5000) + B1 (3*4*5*20=1200) + S0 (5*5*2*20=1000) = 7200
    add("zai-org/GLM-5.4", "judge", 7200 * 480, 7200 * 25)

    CAP_OUT_PER_TURN = saved_out
    return comp, per_model

# Scenario A: TRUE HARD-CAP WORST-CASE UPPER BOUND (every session hits 8 turns, every probe hits 4 turns)
cap_comp, cap_pm = compute_scenario(
    p1_write_turns=8.0, p1_dist_turns=8.0, ut_turns=8.0, probe_turns=4.0, out_per_turn=160.0
)
# Scenario B: EXPECTED OPERATIONAL PROFILE (write/update=4.5 turns, distractor/unrelated=2.0 turns, probe=2.2 turns, 140 out tok/turn)
exp_comp, exp_pm = compute_scenario(
    p1_write_turns=4.5, p1_dist_turns=2.0, ut_turns=2.0, probe_turns=2.2, out_per_turn=140.0
)

gpu_cap_usd = round(0.558 * 6.0, 2)   # 6 hr worst-case cap
gpu_exp_usd = round(0.558 * 3.5, 2)   # 3.5 hr expected

cap_api_total = sum(cap_comp.values())
cap_total = round(cap_api_total + gpu_cap_usd, 2)
abort_ceiling = round(cap_total * 1.3, 2)

exp_api_total = sum(exp_comp.values())
exp_uncached_total = round(exp_api_total + gpu_exp_usd, 2)
exp_cached_total = round(exp_api_total * 0.55 + gpu_exp_usd, 2)

out = {
    "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "materials_version": "A.2 / A.1c+turn-cap (g3_materials_v1_2)",
    "frozen_turn_caps": {
        "phase1_u_t_session_max_turns": CAP_SESSION_TURNS,
        "g3b_probe_max_turns": CAP_PROBE_TURNS,
        "s0_and_g3a_max_turns": 1,
        "enforcement": "Hard per-session and per-probe turn cap enforced identically across every arm (A1, A2, A3, S1, S2) in Commit B. If a model reaches the cap without emitting a final answer, the session/probe terminates and is graded on the final output (counting as fail if no valid ANSWER: line)."
    },
    "b1_selected_models_matched_per_tier": {
        "strong": {"model": "gemini-4-argon", "b1_cap_usd": round(cap_pm["gemini-4-argon"]["b1_usd"], 2), "b1_expected_uncached_usd": round(exp_pm["gemini-4-argon"]["b1_usd"], 2)},
        "mid": {"model": "mistral-medium-3.5", "b1_cap_usd": round(cap_pm["mistral-medium-3.5"]["b1_usd"], 2), "b1_expected_uncached_usd": round(exp_pm["mistral-medium-3.5"]["b1_usd"], 2)},
        "weak": {"model": "llama3.2:3b", "b1_cap_usd": 0.0, "b1_expected_uncached_usd": 0.0, "note": "Local T4 GPU compute included in local_gpu_compute_usd."}
    },
    "frozen_token_counts": {
        "prompt_plus_tools_tokens_by_arm": arm_sys_tokens,
        "avg_phase1_corpus_tokens_per_seed": round(avg_p1, 1),
        "avg_u_unrelated_tokens_per_seed": round(avg_u, 1),
        "avg_t_unrelated_tokens_per_seed": round(avg_t, 1),
        "avg_g3b_probe_tokens": round(avg_probe_tok, 1),
        "tool_result_growth_tokens_per_turn": TOOL_RESP_GROWTH,
    },
    "true_hard_cap_upper_bound": {
        "assumptions": "EVERY Phase 1 / U / T session hits the full 8-turn cap; EVERY G3-B probe hits the full 4-turn cap; 160 output tokens/turn; +350 context tokens/turn; uncached list prices; 6.0 hr T4 GPU.",
        "components_usd": {
            "g3b_B2_k5_headline_9models": round(cap_comp["b2"], 2),
            "g3b_B1_k5_baseline_3models": round(cap_comp["b1"], 2),
            "g3b_S0_no_memory": round(cap_comp["s0"], 2),
            "g3a_gate_suite_9models": round(cap_comp["g3a"], 2),
            "blind_judge_glm54_7200_calls": round(cap_comp["judge"], 2),
            "local_gpu_compute_t4_6hr": gpu_cap_usd,
        },
        "total_hard_cap_upper_bound_usd": cap_total,
        "abort_ceiling_usd": abort_ceiling,
        "abort_ceiling_formula": f"1.3 x {cap_total:.2f} = {abort_ceiling:.2f}",
    },
    "expected_operational_estimate": {
        "assumptions": "Realistic operational means: 4.5 turns per commitment/update session (12/seed), 2.0 turns per distractor/unrelated session (28/seed), 2.2 turns per G3-B probe, 140 output tokens/turn, 3.5 hr T4 GPU.",
        "components_uncached_usd": {
            "g3b_B2_k5_headline_9models": round(exp_comp["b2"], 2),
            "g3b_B1_k5_baseline_3models": round(exp_comp["b1"], 2),
            "g3b_S0_no_memory": round(exp_comp["s0"], 2),
            "g3a_gate_suite_9models": round(exp_comp["g3a"], 2),
            "blind_judge_glm54_7200_calls": round(exp_comp["judge"], 2),
            "local_gpu_compute_t4_3_5hr": gpu_exp_usd,
        },
        "total_expected_uncached_usd": exp_uncached_total,
        "total_expected_with_prompt_caching_usd": exp_cached_total,
    },
    "per_model_hard_cap_usd": {
        m: {
            "rate_in_per_1m_usd": RATES[m][0],
            "rate_out_per_1m_usd": RATES[m][1],
            "cap_input_tokens": round(cap_pm[m]["in"]),
            "cap_output_tokens": round(cap_pm[m]["out"]),
            "cap_total_usd": round(cap_pm[m]["b2_usd"] + cap_pm[m]["b1_usd"] + cap_pm[m]["s0_usd"] + cap_pm[m]["g3a_usd"], 2) if m != "zai-org/GLM-5.4" else round(cap_comp["judge"], 2),
        }
        for m in RATES
    },
    "prior_ceilings_history_usd": {
        "commit_a1_original_b2_k5_only": 600.00,
        "commit_a1b_full_b1_b2_k5_k10": 1400.00,
        "commit_a1c_2turn_estimate_superseded": 418.41,
        "commit_a2_turn_cap_bounded_current": abort_ceiling,
    },
}

out_path = BASE / "cost_estimate_v1_3.json"
out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

# Refresh manifest.json over all files in g3_materials_v1_2/ (excluding manifest.json itself)
manifest = {}
for f in sorted(BASE.rglob("*")):
    if f.is_file() and f.name != "manifest.json":
        rel = str(f.relative_to(REPO))
        b = f.read_bytes()
        manifest[rel] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
(BASE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

print(json.dumps({
    "cap_components": out["true_hard_cap_upper_bound"]["components_usd"],
    "cap_total_usd": cap_total,
    "abort_ceiling_usd": abort_ceiling,
    "expected_uncached_usd": exp_uncached_total,
    "expected_cached_usd": exp_cached_total,
    "manifest_files": len(manifest),
}, indent=2))

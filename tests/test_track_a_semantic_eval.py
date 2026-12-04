"""Red-first acceptance tests for Track A Amendment A1 dual-judge semantic evaluator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sample_outcomes() -> list[dict[str, Any]]:
    rows = []
    # 2 LongMemEval_S items (1 answerable temporal-reasoning, 1 abstention) + 2 LoCoMo items (1 answerable, 1 adversarial)
    items = [
        ("longmemeval_s", "temporal-reasoning", False, "lme_1", "How many days between A and B?", "18 days", ""),
        ("longmemeval_s", "multi-session", True, "lme_2_abs", "What is my dog's middle name?", "The user never mentioned a middle name.", ""),
        ("locomo10", "single-hop", False, "conv-1:1", "Where did Caroline go?", "Paris", ""),
        ("locomo10", "adversarial", True, "conv-1:2", "What car did Melanie buy in 2024?", "", "Tesla Model 3"),
    ]
    answers = {
        "mempalace-real": ["It was 19 days between A and B.", "That information is not recorded.", "She went to Paris.", "The excerpts do not mention her buying a car."],
        "naive-rag": ["It was 5 days.", "Her dog's name is Max.", "Paris, France.", "She bought a Tesla Model 3."],
        "long-context": ["18 days apart.", "Not enough information.", "She visited Paris.", "No car purchase is mentioned."],
    }
    for adapter, ans_list in answers.items():
        for (ds, cat, is_abs, iid, q, ref, adv), ans in zip(items, ans_list):
            rows.append({
                "dataset": ds,
                "category": cat,
                "is_abstention": is_abs,
                "item_id": iid,
                "probe_id": iid,
                "question": q,
                "question_date": "2024-01-01",
                "reference_answer": ref,
                "adversarial_answer": adv,
                "adapter_key": adapter,
                "adapter_name": adapter,
                "answer_text": ans,
                "correct": adapter == "long-context",
                "exact_match": adapter == "long-context",
                "f1": 0.5 if adapter == "long-context" else 0.1,
                "abstention_correct": (adapter != "naive-rag") if is_abs else None,
                "input_tokens": 1700 if adapter == "mempalace-real" else (15000 if adapter == "naive-rag" else 90000),
                "output_tokens": 40,
                "usd_cost": 0.002 if adapter == "mempalace-real" else (0.015 if adapter == "naive-rag" else 0.090),
                "latency_ms": 1000.0,
                "retrieval_latency_ms": 50.0,
            })
    return rows


def test_upstream_longmemeval_prompts_preserved_verbatim() -> None:
    from tracks.track_a.semantic_eval import (
        UPSTREAM_LONGMEMEVAL_COMMIT,
        UPSTREAM_LONGMEMEVAL_SHA256,
        build_eval_prompt,
    )

    upstream_file = Path("tracks/track_a/upstream_longmemeval_evaluate_qa.py")
    assert upstream_file.exists()
    assert hashlib.sha256(upstream_file.read_bytes()).hexdigest() == UPSTREAM_LONGMEMEVAL_SHA256
    assert UPSTREAM_LONGMEMEVAL_COMMIT == "9e0b455f4ef0e2ab8f2e582289761153549043fc"

    # Temporal reasoning must include upstream off-by-one rule verbatim
    p_temp = build_eval_prompt({
        "dataset": "longmemeval_s",
        "category": "temporal-reasoning",
        "is_abstention": False,
        "question": "How many days?",
        "reference_answer": "18 days",
        "adversarial_answer": "",
        "candidate_answer": "19 days",
    })
    assert "do not penalize off-by-one errors for the number of days" in p_temp
    assert "Answer yes or no only." in p_temp

    # Preference rubric must include upstream rubric wording verbatim
    p_pref = build_eval_prompt({
        "dataset": "longmemeval_s",
        "category": "single-session-preference",
        "is_abstention": False,
        "question": "Recommend a cafe?",
        "reference_answer": "User prefers quiet cafes with oat milk.",
        "adversarial_answer": "",
        "candidate_answer": "Try Blue Bottle with oat milk.",
    })
    assert "rubric for desired personalized response" in p_pref
    assert "Rubric:" in p_pref

    # Abstention must include upstream unanswerable wording verbatim
    p_abs = build_eval_prompt({
        "dataset": "longmemeval_s",
        "category": "multi-session",
        "is_abstention": True,
        "question": "Dog name?",
        "reference_answer": "Not mentioned.",
        "adversarial_answer": "",
        "candidate_answer": "Not recorded.",
    })
    assert "unanswerable question, an explanation, and a response from a model" in p_abs

    # LoCoMo adversarial must include planted adversarial answer
    p_loco_adv = build_eval_prompt({
        "dataset": "locomo10",
        "category": "adversarial",
        "is_abstention": True,
        "question": "What car?",
        "reference_answer": "",
        "adversarial_answer": "Tesla Model 3",
        "candidate_answer": "No car mentioned.",
    })
    assert "Tesla Model 3" in p_loco_adv


def test_dual_judge_blinding_tiebreak_kappa_paired_ci_and_cpcaq(tmp_path: Path) -> None:
    from tracks.track_a.semantic_eval import EvalReply, run_amendment_a1_eval

    outcomes_path = tmp_path / "outcomes.jsonl"
    rows = _sample_outcomes()
    outcomes_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    j1_seen: list[str] = []
    j2_seen: list[str] = []
    j3_seen: list[str] = []

    def j1_fn(prompt: str) -> EvalReply:
        j1_seen.append(prompt)
        # Disagrees with J2 on "19 days" (says No)
        verdict = "No" if "19 days between A and B" in prompt or "5 days" in prompt or "Max" in prompt or "Tesla Model 3." in prompt else "Yes"
        return EvalReply(text=verdict, input_tokens=100, output_tokens=2, cost_usd=0.00002, latency_ms=10.0)

    def j2_fn(prompt: str) -> EvalReply:
        j2_seen.append(prompt)
        verdict = "No" if "5 days" in prompt or "Max" in prompt or "Tesla Model 3." in prompt else "Yes"
        return EvalReply(text=verdict, input_tokens=100, output_tokens=2, cost_usd=0.00001, latency_ms=10.0)

    def j3_fn(prompt: str) -> EvalReply:
        j3_seen.append(prompt)
        return EvalReply(text="Yes", input_tokens=100, output_tokens=15, cost_usd=0.00003, latency_ms=20.0)

    out_dir = tmp_path / "eval_a1"
    summary = run_amendment_a1_eval(
        outcomes_path=outcomes_path,
        output_dir=out_dir,
        j1_fn=j1_fn,
        j2_fn=j2_fn,
        j3_fn=j3_fn,
        seed=20261204,
        max_workers=2,
        bootstrap_resamples=500,
        resume=False,
    )

    assert summary["blinding_clean"] is True
    assert summary["total_items"] == 12
    assert summary["total_errors"] == 0
    assert len(j1_seen) == 12
    assert len(j2_seen) == 12
    # J3 tie-breaker invoked ONLY on the 1 disagreement ("19 days")
    assert len(j3_seen) == 1
    assert summary["inter_judge"]["disagreements"] == 1
    assert 0.0 < summary["inter_judge"]["cohen_kappa"] < 1.0

    # Strict blinding: no adapter names or telemetry in any prompt
    for p in j1_seen + j2_seen + j3_seen:
        for forbidden in ("mempalace-real", "naive-rag", "long-context", "input_tokens", "usd_cost"):
            assert forbidden not in p

    # Paired CIs & McNemar p-values present
    assert "mempalace-real_vs_long-context" in summary["paired_comparisons"]["overall"]
    comp = summary["paired_comparisons"]["overall"]["mempalace-real_vs_long-context"]
    assert "diff" in comp and "ci95_low" in comp and "ci95_high" in comp and "mcnemar_p" in comp

    # Measured vs estimated cost per correctly answered question strictly separated
    mp_cost = summary["cost_per_correct"]["overall"]["mempalace-real"]
    assert "measured_brain_usd" in mp_cost
    assert "estimated_embed_usd_point" in mp_cost
    assert "estimated_embed_usd_upper" in mp_cost
    assert "measured_cpcaq_usd" in mp_cost
    assert "all_in_point_cpcaq_usd" in mp_cost
    assert "all_in_upper_cpcaq_usd" in mp_cost

    # EVAL_A1_OK sentinel written last
    assert (out_dir / "EVAL_A1_OK").exists()

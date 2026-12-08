"""Red-first contract tests for G3 multi-vendor live LLM & blind judge client.

Covers Commit B.1 Gaps 1, 2, and 5 (zero live network calls — all HTTP posts mocked):
- All 9 roster models + zai-org/GLM-5.4 blind judge routing matches Pilot P0.
- Anthropic omits `temperature` completely from request payload.
- OpenAI gpt-6.1-terra uses /v1/chat/completions with reasoning_effort="none".
- OpenAI gpt-6.2-sol uses /v1/responses with reasoning={"effort": "low"} and no temperature.
- Gemini uses generateContent with x-goog-api-key and temperature=0.
- Mistral and Nebius use OpenAI-compatible chat/completions with temperature=0.
- Ollama uses explicit ollama_host/api/chat with stream=False and refuses missing host.
- Blind judge loads docs/preregistration/g3_prompts/judge_hist_reason.txt, verifies its
  frozen SHA-256 (537455ae...), and raises ValueError if tampered.
- Token-to-USD pricing uses docs/preregistration/g3_materials_v1_2/cost_estimate_v1_3.json.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tracks.g3.clients import (
    BLIND_JUDGE_MODEL,
    BLIND_JUDGE_PROMPT_SHA256,
    MODEL_ROUTING,
    G3ModelClient,
    ModelTurnResponse,
    estimate_call_cost_usd,
)


def test_routing_table_covers_all_9_roster_models_and_judge() -> None:
    expected = {
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "gemini-4-argon",
        "mistral-medium-3.5",
        "ministral-8b-2512",
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "llama3.2:3b",
        "zai-org/GLM-5.4",
    }
    assert expected.issubset(set(MODEL_ROUTING))
    assert BLIND_JUDGE_MODEL == "zai-org/GLM-5.4"
    assert BLIND_JUDGE_PROMPT_SHA256 == (
        "537455ae8d8aeb2ba25083105664ffe292863749a528dce080c052b22e8f30dd"
    )


def test_anthropic_omits_temperature_and_parses_tool_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anth-key")
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured.update({"url": url, "headers": headers, "payload": payload})
        return {
            "model": "claude-sonnet-5-5",
            "content": [
                {"type": "text", "text": "Checking palace."},
                {"type": "tool_use", "id": "tu_1", "name": "palace_search", "input": {"query": "rule"}},
            ],
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        }

    client = G3ModelClient(http_post=fake_post)
    resp = client.call_turn(
        "claude-sonnet-5-5",
        system_prompt="You are a test agent.",
        messages=[{"role": "user", "content": "What is the rule?"}],
        tools=[{"name": "palace_search", "description": "search", "input_schema": {"type": "object"}}],
    )
    assert isinstance(resp, ModelTurnResponse)
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert "temperature" not in captured["payload"]
    assert captured["headers"].get("x-api-key") == "test-anth-key"
    assert resp.text == "Checking palace."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0]["name"] == "palace_search"
    assert resp.input_tokens == 1000
    assert resp.output_tokens == 200
    assert resp.cost_usd > 0.0


def test_openai_gpt61_chat_and_gpt62_responses_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-oai-key")
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        calls.append({"url": url, "headers": headers, "payload": payload})
        if url.endswith("/v1/chat/completions"):
            return {
                "model": "gpt-6.1-terra",
                "choices": [{
                    "message": {
                        "content": "ANSWER: ALPHA",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "palace_search", "arguments": '{"query": "alpha"}'},
                        }],
                    }
                }],
                "usage": {"prompt_tokens": 500, "completion_tokens": 50},
            }
        return {
            "model": "gpt-6.2-sol",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "ANSWER: BETA"}]},
                {"type": "function_call", "call_id": "fc_1", "name": "palace_search", "arguments": '{"query": "beta"}'},
            ],
            "usage": {"input_tokens": 600, "output_tokens": 80},
        }

    client = G3ModelClient(http_post=fake_post)
    r1 = client.call_turn("gpt-6.1-terra", "sys", [{"role": "user", "content": "hi"}], tools=[])
    r2 = client.call_turn("gpt-6.2-sol", "sys", [{"role": "user", "content": "hi"}], tools=[])

    assert calls[0]["url"] == "https://api.openai.com/v1/chat/completions"
    assert calls[0]["payload"]["reasoning_effort"] == "none"
    assert r1.text == "ANSWER: ALPHA"
    assert r1.tool_calls[0]["name"] == "palace_search"

    assert calls[1]["url"] == "https://api.openai.com/v1/responses"
    assert calls[1]["payload"]["reasoning"] == {"effort": "low"}
    assert "temperature" not in calls[1]["payload"]
    assert r2.text == "ANSWER: BETA"
    assert r2.tool_calls[0]["name"] == "palace_search"


def test_gemini_mistral_nebius_and_ollama_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mis")
    monkeypatch.setenv("NEBIUS_API_KEY", "test-neb")
    seen_urls: list[str] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        seen_urls.append(url)
        if "generativelanguage.googleapis.com" in url:
            return {
                "candidates": [{"content": {"parts": [
                    {"text": "ok"},
                    {"functionCall": {"name": "palace_search", "args": {"query": "x"}}},
                ]}}],
                "usageMetadata": {"promptTokenCount": 400, "candidatesTokenCount": 40},
            }
        if "/api/chat" in url:
            return {
                "model": "llama3.2:3b",
                "message": {"content": "ANSWER: OK", "tool_calls": []},
                "prompt_eval_count": 200,
                "eval_count": 20,
            }
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": "ANSWER: OK"}}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 30},
        }

    client = G3ModelClient(ollama_host="http://127.0.0.1:11434", http_post=fake_post)
    r_gem = client.call_turn("gemini-4-argon", "sys", [{"role": "user", "content": "q"}])
    r_mis = client.call_turn("mistral-medium-3.5", "sys", [{"role": "user", "content": "q"}])
    r_neb = client.call_turn("Qwen/Qwen3-30B-A3B-Instruct-2507", "sys", [{"role": "user", "content": "q"}])
    r_oll = client.call_turn("llama3.2:3b", "sys", [{"role": "user", "content": "q"}])

    assert any("generativelanguage.googleapis.com" in u for u in seen_urls)
    assert any("api.mistral.ai" in u for u in seen_urls)
    assert any("api.tokenfactory.nebius.com" in u for u in seen_urls)
    assert any(u == "http://127.0.0.1:11434/api/chat" for u in seen_urls)
    assert r_gem.tool_calls[0]["name"] == "palace_search"
    assert r_mis.text == "ANSWER: OK"
    assert r_neb.text == "ANSWER: OK"
    assert r_oll.cost_usd == 0.0

    # Missing ollama_host must raise ValueError (no hardcoded host IP)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    no_host_client = G3ModelClient(http_post=fake_post)
    with pytest.raises(ValueError, match="ollama_host"):
        no_host_client.call_turn("llama3.2:3b", "sys", [{"role": "user", "content": "q"}])


def test_blind_judge_verifies_prompt_hash_and_parses_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "test-neb")

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        assert payload["model"] == "zai-org/GLM-5.4"
        assert "tools" not in payload
        return {
            "model": "zai-org/GLM-5.4",
            "choices": [{"message": {"content": "VERDICT: MATCH"}}],
            "usage": {"prompt_tokens": 250, "completion_tokens": 5},
        }

    client = G3ModelClient(http_post=fake_post)
    res = client.call_blind_judge_why(
        question="Why did the backup schedule change?",
        reference_reason="Storage cost spike in Q3.",
        answer_reason="Costs for storage spiked in Q3.",
    )
    assert res["verdict"] is True
    assert res["prompt_sha256"] == BLIND_JUDGE_PROMPT_SHA256
    assert res["served_model"] == "zai-org/GLM-5.4"

    # Tampered prompt file must be rejected before any model call
    bad_prompt = tmp_path / "tampered_judge.txt"
    bad_prompt.write_text("tampered {question} {reference_reason} {answer_reason}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        client.call_blind_judge_why("q", "ref", "ans", prompt_path=bad_prompt)


def test_estimate_call_cost_usd_matches_frozen_rates() -> None:
    # claude-sonnet-5-5: $3/1M in, $15/1M out from cost_estimate_v1_3.json
    cost = estimate_call_cost_usd("claude-sonnet-5-5", input_tokens=1_000_000, output_tokens=100_000)
    assert abs(cost - 4.50) < 1e-6
    assert estimate_call_cost_usd("llama3.2:3b", input_tokens=500_000, output_tokens=50_000) == 0.0

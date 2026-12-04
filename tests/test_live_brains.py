from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gauntlet.contracts import ProbeSpec, RetrievalResult
from gauntlet.live_brains import (
    MODEL_PRICING_PER_1M,
    AnthropicBrainClient,
    GeminiBrainClient,
    OpenAIBrainClient,
    VendorLockedNativeAdapter,
    build_probe_prompt,
    estimate_cost_usd,
    make_brain_client,
    main,
)
from gauntlet.runner import BrainClient, BrainReply


def _sample_probe() -> ProbeSpec:
    return ProbeSpec(
        probe_id="P_TEST_01",
        category="supersession",
        question="What is the active production database engine?",
        corridor="project-north",
        expected_active=("PostgreSQL 16",),
        forbidden_stale=("SQLite 3",),
        expected_lineage=(),
        require_lineage=False,
        action_to_test=None,
    )


def _sample_context() -> RetrievalResult:
    return RetrievalResult(
        items=("[2026-01-15] project-north database_engine = PostgreSQL 16",),
        latency_ms=1.2,
        estimated_tokens=18,
    )


def test_build_probe_prompt_is_neutral_and_handles_empty_context() -> None:
    probe = _sample_probe()
    sys_prompt, user_prompt = build_probe_prompt(probe, _sample_context())
    assert "aedelgard" not in sys_prompt.lower()
    assert "mempalace" not in sys_prompt.lower()
    assert "PostgreSQL 16" in user_prompt
    assert probe.question in user_prompt

    _, empty_user = build_probe_prompt(
        probe, RetrievalResult(items=(), latency_ms=0.1, estimated_tokens=0)
    )
    assert "no memory" in empty_user.lower() or "empty" in empty_user.lower()
    assert probe.question in empty_user


def test_anthropic_brain_client_payload_and_response() -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> tuple[int, dict[str, Any]]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return 200, {
            "content": [{"type": "text", "text": "PostgreSQL 16 is the active engine."}],
            "usage": {"input_tokens": 120, "output_tokens": 12},
        }

    client = AnthropicBrainClient(
        model="claude-haiku-4-5-20251001",
        api_key="test-ant-key",
        http_post=fake_post,
        sleep_fn=lambda _: None,
    )
    assert isinstance(client, BrainClient)
    assert client.provider == "anthropic"
    reply = client.answer(probe=_sample_probe(), context=_sample_context(), session_index=30)
    assert isinstance(reply, BrainReply)
    assert "PostgreSQL 16" in reply.text
    assert reply.input_tokens == 120
    assert reply.output_tokens == 12
    assert reply.cost_usd > 0.0
    assert reply.latency_ms >= 0.0
    assert captured["url"].endswith("/v1/messages")
    assert captured["headers"]["x-api-key"] == "test-ant-key"
    assert "temperature" not in captured["payload"]


def test_gemini_brain_client_payload_and_response() -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> tuple[int, dict[str, Any]]:
        captured["url"] = url
        captured["payload"] = payload
        return 200, {
            "candidates": [{"content": {"parts": [{"text": "PostgreSQL 16"}]}}],
            "usageMetadata": {"promptTokenCount": 95, "candidatesTokenCount": 6},
        }

    client = GeminiBrainClient(
        model="gemini-3.5-flash-lite",
        api_key="test-gem-key",
        http_post=fake_post,
        sleep_fn=lambda _: None,
    )
    assert isinstance(client, BrainClient)
    assert client.provider == "google"
    reply = client.answer(probe=_sample_probe(), context=_sample_context(), session_index=30)
    assert reply.text == "PostgreSQL 16"
    assert reply.input_tokens == 95
    assert reply.output_tokens == 6
    assert reply.cost_usd > 0.0
    assert "gemini-3.5-flash-lite:generateContent" in captured["url"]
    assert "systemInstruction" in captured["payload"]


def test_openai_brain_client_payload_and_response() -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> tuple[int, dict[str, Any]]:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return 200, {
            "output_text": "PostgreSQL 16",
            "usage": {"input_tokens": 110, "output_tokens": 8},
        }

    client = OpenAIBrainClient(
        model="gpt-5-mini",
        api_key="test-oai-key",
        http_post=fake_post,
        sleep_fn=lambda _: None,
    )
    assert isinstance(client, BrainClient)
    assert client.provider == "openai"
    reply = client.answer(probe=_sample_probe(), context=_sample_context(), session_index=30)
    assert reply.text == "PostgreSQL 16"
    assert reply.input_tokens == 110
    assert reply.output_tokens == 8
    assert captured["url"].endswith("/v1/responses")
    assert captured["headers"]["Authorization"] == "Bearer test-oai-key"


def test_retry_on_transient_429_and_529() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> tuple[int, dict[str, Any]]:
        calls["n"] += 1
        if calls["n"] < 3:
            return 529, {"error": "overloaded"}
        return 200, {
            "content": [{"type": "text", "text": "Recovered PostgreSQL 16"}],
            "usage": {"input_tokens": 50, "output_tokens": 5},
        }

    client = AnthropicBrainClient(
        model="claude-haiku-4-5-20251001",
        api_key="test-ant-key",
        max_retries=2,
        http_post=flaky_post,
        sleep_fn=sleeps.append,
    )
    reply = client.answer(probe=_sample_probe(), context=_sample_context(), session_index=30)
    assert calls["n"] == 3
    assert len(sleeps) == 2
    assert "PostgreSQL 16" in reply.text


def test_make_brain_client_and_pricing_table() -> None:
    assert "claude-haiku-4-5-20251001" in MODEL_PRICING_PER_1M
    assert "gemini-3.5-flash-lite" in MODEL_PRICING_PER_1M
    assert "gpt-5-mini" in MODEL_PRICING_PER_1M
    assert estimate_cost_usd("claude-haiku-4-5-20251001", 1_000_000, 0) > 0.0

    c_ant = make_brain_client("anthropic", "claude-haiku-4-5-20251001", api_key="k1")
    c_gem = make_brain_client("google", "gemini-3.5-flash-lite", api_key="k2")
    c_oai = make_brain_client("openai", "gpt-5-mini", api_key="k3")
    assert isinstance(c_ant, AnthropicBrainClient)
    assert isinstance(c_gem, GeminiBrainClient)
    assert isinstance(c_oai, OpenAIBrainClient)
    with pytest.raises(ValueError):
        make_brain_client("unknown-vendor", "x", api_key="k")


def test_vendor_locked_native_adapter_flags_non_portable() -> None:
    adapter = VendorLockedNativeAdapter()
    assert adapter.name == "vendor-locked-native"
    assert adapter.supports_cross_vendor_swap is False


def test_cli_dry_run_writes_verified_run_bundle(tmp_path: Path) -> None:
    out = tmp_path / "dry_run_out"
    rc = main(
        [
            "--output-dir",
            str(out),
            "--dry-run",
            "--schedules",
            "A_to_A,A_to_B",
            "--adapters",
            "aedelgard-overlaid,naive-rag,vendor-locked-native",
        ]
    )
    assert rc == 0
    assert (out / "RUN_OK").exists()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert "aedelgard-overlaid" in summary
    assert "naive-rag" in summary
    assert "vendor-locked-native" in summary

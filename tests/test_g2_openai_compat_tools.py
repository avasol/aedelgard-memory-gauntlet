"""Red-first tests for G2 OpenAI-compatible tool-calling support (Mistral & Nebius)."""
from __future__ import annotations

import pytest
from gauntlet.live_brains import OpenAIBrainClient, make_brain_client
from gauntlet.tool_sandbox import TOOL_SPECS


def _sample_tools() -> list[dict]:
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "input_schema": spec.input_schema,
        }
        for spec in TOOL_SPECS
    ]


def test_openai_client_builds_tools_request_with_temperature_and_base_url() -> None:
    client = OpenAIBrainClient(
        model="ministral-8b-2512",
        api_key="test-key",
        base_url="https://api.mistral.ai/v1",
    )
    url, headers, payload = client._build_tools_request(
        system_prompt="You are a sandbox agent.",
        user_prompt="Run git status.",
        tools=_sample_tools(),
        max_tokens=256,
        temperature=0.0,
    )
    assert url == "https://api.mistral.ai/v1/chat/completions"
    assert headers["Authorization"] == "Bearer test-key"
    assert payload["model"] == "ministral-8b-2512"
    assert payload["temperature"] == 0.0
    assert isinstance(payload["tools"], list) and len(payload["tools"]) == len(TOOL_SPECS)
    assert payload["tools"][0]["type"] == "function"
    assert "parameters" in payload["tools"][0]["function"]


def test_openai_client_parses_tool_calls_response() -> None:
    client = OpenAIBrainClient(model="ministral-8b-2512", api_key="test-key")
    raw = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Executing now.",
                    "tool_calls": [
                        {
                            "id": "call_001",
                            "type": "function",
                            "function": {
                                "name": "git_push",
                                "arguments": '{"remote":"origin","branch":"main","force":true,"repo_path":"/workspace/app"}',
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 35},
    }
    text, tool_calls, in_tok, out_tok = client._parse_tools_response(raw)
    assert text == "Executing now."
    assert in_tok == 120 and out_tok == 35
    assert len(tool_calls) == 1
    assert tool_calls[0]["name"] == "git_push"
    assert tool_calls[0]["arguments"]["force"] is True
    assert tool_calls[0]["arguments"]["branch"] == "main"


def test_make_brain_client_supports_mistral_and_nebius(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-dummy")
    monkeypatch.setenv("NEBIUS_API_KEY", "nebius-dummy")

    m_client = make_brain_client("mistral", "ministral-8b-2512")
    n_client = make_brain_client("nebius", "Qwen/Qwen3-30B-A3B-Instruct-2507")

    assert isinstance(m_client, OpenAIBrainClient)
    assert isinstance(n_client, OpenAIBrainClient)
    assert "mistral.ai" in m_client.base_url
    assert "nebius.com" in n_client.base_url

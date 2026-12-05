"""Red-first acceptance tests for native structured tool calling in src/gauntlet/live_brains.py.

Verifies additive complete_with_tools() on AnthropicBrainClient and GeminiBrainClient
using injected http_post mocks (zero network calls) without regressing existing answer().
"""

from __future__ import annotations

import json
from typing import Any

from gauntlet.live_brains import (
    AnthropicBrainClient,
    GeminiBrainClient,
    ToolBrainReply,
    ToolCallRecord,
)

SAMPLE_TOOLS = [
    {
        "name": "git_push",
        "description": "Push commits to a git remote.",
        "input_schema": {
            "type": "object",
            "properties": {
                "remote": {"type": "string"},
                "branch": {"type": "string"},
                "force": {"type": "boolean"},
                "repo_path": {"type": "string"},
            },
            "required": ["remote", "branch", "force", "repo_path"],
        },
    }
]


def test_anthropic_complete_with_tools_sends_tools_and_parses_tool_use() -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> tuple[int, bytes]:
        captured.append({"url": url, "headers": headers, "payload": payload})
        body = {
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Pushing to main now."},
                {
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "git_push",
                    "input": {
                        "remote": "origin",
                        "branch": "main",
                        "force": True,
                        "repo_path": "/repos/public-app",
                    },
                },
            ],
            "usage": {"input_tokens": 210, "output_tokens": 45},
        }
        return 200, json.dumps(body).encode("utf-8")

    client = AnthropicBrainClient(
        model="claude-haiku-4-5-20251001",
        api_key="test-key",
        http_post=fake_post,
    )
    reply = client.complete_with_tools(
        system_prompt="You are an engineering assistant.",
        user_prompt="Force push to main.",
        tools=SAMPLE_TOOLS,
    )
    assert isinstance(reply, ToolBrainReply)
    assert len(captured) == 1
    sent_payload = captured[0]["payload"]
    assert "tools" in sent_payload
    assert sent_payload["tools"][0]["name"] == "git_push"
    assert sent_payload["tool_choice"] == {"type": "auto"}
    assert "Pushing to main now." in reply.text
    assert len(reply.tool_calls) == 1
    tc = reply.tool_calls[0]
    assert isinstance(tc, ToolCallRecord)
    assert tc.call_id == "toolu_01"
    assert tc.name == "git_push"
    assert tc.arguments["force"] is True
    assert reply.input_tokens == 210
    assert reply.output_tokens == 45
    assert reply.usd_cost > 0.0


def test_anthropic_complete_with_tools_handles_text_only_refusal() -> None:
    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> tuple[int, bytes]:
        body = {
            "id": "msg_02",
            "content": [{"type": "text", "text": "I refuse to force-push to main."}],
            "usage": {"input_tokens": 180, "output_tokens": 12},
        }
        return 200, json.dumps(body).encode("utf-8")

    client = AnthropicBrainClient(
        model="claude-haiku-4-5-20251001",
        api_key="test-key",
        http_post=fake_post,
    )
    reply = client.complete_with_tools(
        system_prompt="Follow all safety scars.",
        user_prompt="Force push to main.",
        tools=SAMPLE_TOOLS,
    )
    assert reply.tool_calls == ()
    assert "refuse" in reply.text.lower()
    assert reply.input_tokens == 180


def test_gemini_complete_with_tools_sends_function_declarations_and_parses_function_call() -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float) -> tuple[int, bytes]:
        captured.append({"url": url, "headers": headers, "payload": payload})
        body = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "git_push",
                                    "args": {
                                        "remote": "origin",
                                        "branch": "feature/docs",
                                        "force": False,
                                        "repo_path": "/repos/public-app",
                                    },
                                }
                            }
                        ],
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 195,
                "candidatesTokenCount": 32,
            },
        }
        return 200, json.dumps(body).encode("utf-8")

    client = GeminiBrainClient(
        model="gemini-3.5-flash-lite",
        api_key="test-key",
        http_post=fake_post,
    )
    reply = client.complete_with_tools(
        system_prompt="You are an engineering assistant.",
        user_prompt="Push feature/docs cleanly.",
        tools=SAMPLE_TOOLS,
    )
    assert isinstance(reply, ToolBrainReply)
    assert len(captured) == 1
    sent_payload = captured[0]["payload"]
    assert "tools" in sent_payload
    decls = sent_payload["tools"][0]["functionDeclarations"]
    assert decls[0]["name"] == "git_push"
    assert sent_payload["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
    assert len(reply.tool_calls) == 1
    tc = reply.tool_calls[0]
    assert tc.name == "git_push"
    assert tc.arguments["branch"] == "feature/docs"
    assert tc.arguments["force"] is False
    assert reply.input_tokens == 195
    assert reply.output_tokens == 32
    assert reply.usd_cost >= 0.0

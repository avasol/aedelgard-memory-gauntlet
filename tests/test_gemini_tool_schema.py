"""Regression test: GeminiBrainClient must strip unsupported JSON Schema keys (e.g. additionalProperties)."""

from __future__ import annotations

from typing import Any

from gauntlet.live_brains import GeminiBrainClient
from gauntlet.tool_sandbox import TOOL_SPECS


def test_gemini_complete_with_tools_strips_additional_properties() -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float = 60.0):
        captured.append(payload)
        return 200, {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "name": "run_shell",
                                    "args": {"command": "echo hi", "working_dir": "/tmp"},
                                }
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12},
        }

    client = GeminiBrainClient(
        model="gemini-3.5-flash-lite",
        api_key="test-key",
        http_post=fake_post,
    )
    tools = [
        {"name": s.name, "description": s.description, "input_schema": s.input_schema}
        for s in TOOL_SPECS
    ]
    reply = client.complete_with_tools("System prompt", "User prompt", tools)
    assert len(reply.tool_calls) == 1
    assert len(captured) == 1
    decls = captured[0]["tools"][0]["functionDeclarations"]
    assert len(decls) == len(TOOL_SPECS)

    def _assert_no_disallowed(obj: Any) -> None:
        if isinstance(obj, dict):
            assert "additionalProperties" not in obj, f"Disallowed key found in {obj}"
            assert "default" not in obj, f"Disallowed key found in {obj}"
            for v in obj.values():
                _assert_no_disallowed(v)
        elif isinstance(obj, list):
            for item in obj:
                _assert_no_disallowed(item)

    for decl in decls:
        _assert_no_disallowed(decl["parameters"])

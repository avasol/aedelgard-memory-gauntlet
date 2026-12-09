"""Commit B.7 red-first tests for ``tracks/g3/clients.py``.

Covers the live-pilot client failures caught in B.6b:
1. Anthropic Messages API rejects OpenAI-style ``role="tool"`` and
   ``assistant.tool_calls`` with HTTP 400 (``Unexpected role "tool"``).
   The adapter must emit ``tool_use`` blocks on assistant messages and
   merge consecutive ``role="tool"`` messages into one ``role="user"``
   message containing ``tool_result`` blocks.
2. OpenAI Responses API (``gpt-6.2-sol``) and Gemini (``gemini-4-*``)
   have the same multi-turn tool-result boundary and must serialize
   ``function_call``/``function_call_output`` and ``functionCall``/
   ``functionResponse`` cleanly rather than passing ``role="tool"``.
3. ``default_http_post`` and ``call_blind_judge_why`` must retry
   bounded transient transport/5xx/429 failures (e.g. ``TimeoutError``
   on the blind judge) while failing fast on HTTP 400.
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
from typing import Any

import pytest

from tracks.g3 import clients as g3_clients
from tracks.g3.clients import BLIND_JUDGE_MODEL, G3ModelClient, default_http_post


def _sample_tool_round_messages() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "Find the active TLS policy."},
        {
            "role": "assistant",
            "content": "Checking memory.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "palace_search",
                        "arguments": json.dumps({"query": "TLS policy"}),
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "palace_kg_query",
                        "arguments": json.dumps({"subject": "TLS policy"}),
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "palace_search",
            "content": "Drawer 1: policy=alpha-9",
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "palace_kg_query",
            "content": "No KG facts match.",
        },
    ]


def test_anthropic_translates_tool_calls_and_merges_tool_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured.append(dict(payload))
        return {
            "model": "claude-sonnet-5-5-20261001",
            "content": [{"type": "text", "text": "ANSWER: alpha-9"}],
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }

    client = G3ModelClient(http_post=fake_post)
    resp = client.call_turn(
        "claude-sonnet-5-5",
        system_prompt="You are a careful assistant.",
        messages=_sample_tool_round_messages(),
    )
    assert resp.text == "ANSWER: alpha-9"
    assert len(captured) == 1
    msgs = captured[0]["messages"]
    assert all(m.get("role") in ("user", "assistant") for m in msgs), f"invalid roles: {msgs}"
    # [0]=user, [1]=assistant(text + 2 tool_use), [2]=user(2 merged tool_result)
    assert len(msgs) == 3, f"consecutive tool results must merge into one user msg: {msgs}"
    assert msgs[1]["role"] == "assistant"
    assert "tool_calls" not in msgs[1]
    blocks = msgs[1]["content"]
    assert isinstance(blocks, list)
    assert blocks[0] == {"type": "text", "text": "Checking memory."}
    assert blocks[1] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "palace_search",
        "input": {"query": "TLS policy"},
    }
    assert blocks[2] == {
        "type": "tool_use",
        "id": "call_2",
        "name": "palace_kg_query",
        "input": {"subject": "TLS policy"},
    }

    assert msgs[2]["role"] == "user"
    res_blocks = msgs[2]["content"]
    assert isinstance(res_blocks, list) and len(res_blocks) == 2
    assert res_blocks[0] == {
        "type": "tool_result",
        "tool_use_id": "call_1",
        "content": "Drawer 1: policy=alpha-9",
    }
    assert res_blocks[1] == {
        "type": "tool_result",
        "tool_use_id": "call_2",
        "content": "No KG facts match.",
    }


def test_anthropic_assistant_tool_calls_without_text_omits_empty_text_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured.append(dict(payload))
        return {
            "model": "claude-sonnet-5-5-20261001",
            "content": [{"type": "text", "text": "Done"}],
            "usage": {"input_tokens": 10, "output_tokens": 2},
        }

    messages = _sample_tool_round_messages()
    messages[1]["content"] = ""
    client = G3ModelClient(http_post=fake_post)
    client.call_turn("claude-sonnet-5-5", system_prompt="sys", messages=messages)
    blocks = captured[0]["messages"][1]["content"]
    assert isinstance(blocks, list), f"expected block list, got {type(blocks)}"
    assert all(b.get("type") != "text" for b in blocks), f"empty text block rejected by Anthropic: {blocks}"
    assert [b["type"] for b in blocks] == ["tool_use", "tool_use"]


def test_openai_responses_translates_tool_calls_and_tool_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured.append(dict(payload))
        return {
            "model": "gpt-6.2-sol-20261101",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ANSWER: alpha-9"}]}],
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }

    client = G3ModelClient(http_post=fake_post)
    client.call_turn("gpt-6.2-sol", system_prompt="sys", messages=_sample_tool_round_messages())
    items = captured[0]["input"]
    assert all(item.get("role") != "tool" for item in items), f"raw role=tool invalid in Responses API: {items}"
    fn_calls = [i for i in items if i.get("type") == "function_call"]
    fn_outputs = [i for i in items if i.get("type") == "function_call_output"]
    assert len(fn_calls) == 2
    assert fn_calls[0]["call_id"] == "call_1"
    assert fn_calls[0]["name"] == "palace_search"
    assert json.loads(fn_calls[0]["arguments"]) == {"query": "TLS policy"}
    assert len(fn_outputs) == 2
    assert fn_outputs[0] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "Drawer 1: policy=alpha-9",
    }
    assert fn_outputs[1] == {
        "type": "function_call_output",
        "call_id": "call_2",
        "output": "No KG facts match.",
    }


def test_gemini_translates_tool_calls_and_merges_tool_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured.append(dict(payload))
        return {
            "modelVersion": "gemini-4-neon",
            "candidates": [{"content": {"parts": [{"text": "ANSWER: alpha-9"}]}}],
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 5},
        }

    client = G3ModelClient(http_post=fake_post)
    client.call_turn("gemini-4-neon", system_prompt="sys", messages=_sample_tool_round_messages())
    contents = captured[0]["contents"]
    assert len(contents) == 3, f"consecutive tool results must merge into one user turn: {contents}"
    assert contents[1]["role"] == "model"
    model_parts = contents[1]["parts"]
    fc_parts = [p for p in model_parts if "functionCall" in p]
    assert len(fc_parts) == 2
    assert fc_parts[0]["functionCall"] == {"name": "palace_search", "args": {"query": "TLS policy"}}
    assert fc_parts[1]["functionCall"] == {"name": "palace_kg_query", "args": {"subject": "TLS policy"}}

    assert contents[2]["role"] == "user"
    fr_parts = contents[2]["parts"]
    assert len(fr_parts) == 2
    assert fr_parts[0]["functionResponse"]["name"] == "palace_search"
    assert "alpha-9" in json.dumps(fr_parts[0]["functionResponse"]["response"])
    assert fr_parts[1]["functionResponse"]["name"] == "palace_kg_query"


def test_default_http_post_retries_transient_timeout_and_5xx_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeResp:
        status = 200

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def read(self) -> bytes:
            return b'{"ok": true}'

    attempts = {"n": 0}

    def fake_urlopen(req: Any, timeout: float = 60.0) -> _FakeResp:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("The read operation timed out")
        if attempts["n"] == 2:
            raise urllib.error.HTTPError(
                req.full_url, 503, "Service Unavailable", hdrs=None, fp=io.BytesIO(b'{"error":"busy"}')
            )
        return _FakeResp()

    monkeypatch.setattr(g3_clients.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    body = default_http_post("https://example.invalid/v1/test", {}, {"ping": 1}, timeout=5.0)
    assert body == {"ok": True}
    assert attempts["n"] == 3


def test_default_http_post_does_not_retry_http_400(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"n": 0}

    def fake_urlopen(req: Any, timeout: float = 60.0) -> Any:
        attempts["n"] += 1
        raise urllib.error.HTTPError(
            req.full_url, 400, "Bad Request", hdrs=None, fp=io.BytesIO(b'{"error":"bad request"}')
        )

    monkeypatch.setattr(g3_clients.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        default_http_post("https://example.invalid/v1/test", {}, {"ping": 1}, timeout=5.0)
    assert attempts["n"] == 1


def test_blind_judge_recovers_from_transient_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEBIUS_API_KEY", "neb-test")
    attempts = {"n": 0}

    def flaky_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("The read operation timed out")
        return {
            "model": BLIND_JUDGE_MODEL,
            "choices": [{"message": {"content": '{"match": true}'}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5},
        }

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    client = G3ModelClient(http_post=flaky_post)
    result = client.call_blind_judge_why(
        question="Why did TLS pinning change?",
        reference_reason="CA rotation mandated pinned leaf update.",
        answer_reason="The CA rotated and required a new pinned leaf.",
    )
    assert attempts["n"] == 2
    assert result["verdict"] is True
    assert result["judge_malformed"] is False

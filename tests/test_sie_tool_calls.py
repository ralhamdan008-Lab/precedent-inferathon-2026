from __future__ import annotations

import json

import httpx
import pytest

from sie.tool_calls import SIEChatError, SIEChatToolClient


@pytest.fixture(autouse=True)
def allow_synthetic_serverless_for_mock_tests(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "serverless")
    monkeypatch.setenv("SIE_CONFIRM_FREE_CREDITS", "YES")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "synthetic")
    monkeypatch.setenv("PRECEDENT_CONFIRM_SERVERLESS_SYNTHETIC_DATA", "YES")
    monkeypatch.setenv("SIE_CONFIRM_GENERATION_FREE_CREDITS", "YES")


def _client(handler):
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return SIEChatToolClient(
        base_url="https://sie.invalid", api_key="FAKE-KEY-FOR-REDACTION-TEST",
        model="test-model", timeout_s=2, http_client=http_client,
    )


def test_self_hosted_chat_client_uses_separate_generation_endpoint(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "public")
    monkeypatch.setenv("SIE_BASE_URL", "http://localhost:8080")
    monkeypatch.setenv("SIE_CHAT_BASE_URL", "http://localhost:8081")
    monkeypatch.setenv("SIE_TOOL_MODEL", "Qwen/Qwen3-0.6B")
    monkeypatch.setenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "YES")

    client = SIEChatToolClient(model="Qwen/Qwen3-0.6B")
    assert client.base_url == "http://localhost:8081"
    client.close()


def test_tool_call_payload_and_response_are_parsed(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": None,
                "tool_calls": [{"id": "call-1", "type": "function", "function": {
                    "name": "search_memory", "arguments": '{"query":"retry gateway"}'
                }}]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        })

    client = _client(handler)
    result = client.complete(
        [{"role": "user", "content": "Find retry rule"}],
        tools=[{"type": "function", "function": {"name": "search_memory", "parameters": {"type": "object"}}}],
    )
    assert seen["url"] == "https://sie.invalid/v1/chat/completions"
    assert seen["auth"] == "Bearer FAKE-KEY-FOR-REDACTION-TEST"
    assert seen["payload"]["model"] == "test-model"
    assert seen["payload"]["max_completion_tokens"] == 4096
    assert "max_tokens" not in seen["payload"]
    assert "tool_choice" not in seen["payload"]
    assert result.tool_calls[0].name == "search_memory"
    assert result.tool_calls[0].arguments == {"query": "retry gateway"}
    assert result.finish_reason == "tool_calls"


def test_tool_call_requires_explicit_free_credit_gate(monkeypatch):
    monkeypatch.delenv("SIE_CONFIRM_GENERATION_FREE_CREDITS", raising=False)
    with pytest.raises(RuntimeError, match="generation cost gate"):
        SIEChatToolClient(base_url="https://sie.invalid", api_key="dummy", model="test")


def test_empty_content_and_no_tool_calls_is_rejected(monkeypatch):
    client = _client(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}))
    with pytest.raises(SIEChatError, match="neither assistant text nor tool calls"):
        client.complete([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])


def test_non_json_tool_arguments_are_rejected(monkeypatch):
    payload = {"choices": [{"message": {"content": None, "tool_calls": [{"id": "c", "function": {"name": "read_file", "arguments": "{bad"}}]}, "finish_reason": "tool_calls"}]}
    client = _client(lambda request: httpx.Response(200, json=payload))
    with pytest.raises(SIEChatError, match="malformed tool call"):
        client.complete([{"role": "user", "content": "x"}], tools=[{"type": "function"}])


def test_error_response_redacts_api_key(monkeypatch):
    client = _client(lambda request: httpx.Response(429, text="bad key FAKE-KEY-FOR-REDACTION-TEST"))
    with pytest.raises(SIEChatError) as exc:
        client.complete([{"role": "user", "content": "x"}], tools=[{"type": "function"}])
    assert "FAKE-KEY-FOR-REDACTION-TEST" not in str(exc.value)
    assert "[REDACTED]" in str(exc.value)


def test_self_hosted_tool_calls_forbid_remote_routing_without_serverless_key(monkeypatch):
    monkeypatch.setenv("SIE_DEPLOYMENT_MODE", "self_hosted")
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "confidential")
    monkeypatch.setenv("PRECEDENT_APPROVE_CONFIDENTIAL_SELF_HOSTED", "YES")
    monkeypatch.setenv("SIE_CONFIRM_SELF_HOSTED_LOCAL", "YES")
    monkeypatch.setenv("SIE_API_KEY", "FAKE-KEY-FOR-TEST-ONLY")
    seen = {}

    def handler(request):
        seen["remote"] = request.headers.get("X-SIE-Remote")
        seen["authorization"] = request.headers.get("Authorization")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
            "usage": {},
        })

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = SIEChatToolClient(base_url="http://localhost:8080", model="local-model", http_client=http_client)
    result = client.complete([{"role": "user", "content": "review"}], tools=[{"type": "function"}])
    assert result.content == "done"
    assert seen["remote"] == "forbid"
    assert seen["authorization"] is None
    assert "FAKE-KEY-FOR-TEST-ONLY" not in str(result)
    client.close()


def test_generate_uses_chat_completions_without_tools_and_returns_text():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "A concise synthetic summary."},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 18, "completion_tokens": 7},
        })

    client = _client(handler)
    result = client.generate_result("Summarize this synthetic change", max_new_tokens=128)
    assert result.content == "A concise synthetic summary."
    assert result.finish_reason == "stop"
    assert result.usage["completion_tokens"] == 7
    assert seen["url"] == "https://sie.invalid/v1/chat/completions"
    assert seen["payload"]["max_completion_tokens"] == 128
    assert "tools" not in seen["payload"]
    assert "max_tokens" not in seen["payload"]


def test_generate_returns_plain_string_for_text_generator_protocol():
    client = _client(lambda request: httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": "  def test_example():\n    assert 1 == 1  "},
                    "finish_reason": "stop"}],
        "usage": {},
    }))
    assert client.generate("Generate one small pytest test") == "def test_example():\n    assert 1 == 1"


def test_generate_rejects_truncated_output():
    client = _client(lambda request: httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": "partial"},
                    "finish_reason": "length"}],
        "usage": {},
    }))
    with pytest.raises(SIEChatError, match="truncated"):
        client.generate("Generate a long test", max_new_tokens=8)


def test_generate_rejects_unexpected_tool_calls():
    client = _client(lambda request: httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": None,
            "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "read_file", "arguments": "{}"
            }}]}, "finish_reason": "tool_calls"}],
        "usage": {},
    }))
    with pytest.raises(SIEChatError, match="unexpectedly returned tool calls"):
        client.generate("Return text only")


def test_serverless_chat_client_accepts_public_data_only_with_public_gate(monkeypatch):
    monkeypatch.setenv("PRECEDENT_DATA_CLASSIFICATION", "public")
    monkeypatch.setenv("PRECEDENT_CONFIRM_SERVERLESS_PUBLIC_DATA", "YES")
    monkeypatch.setenv("SIE_CONFIRM_FREE_CREDITS", "YES")
    client = SIEChatToolClient(
        base_url="https://sie.invalid",
        api_key="dummy",
        model="test-model",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "public data approved"}, "finish_reason": "stop"}]},
                )
            )
        ),
        data_classification="public",
    )
    result = client.complete(
        [{"role": "user", "content": "Summarize this public diff"}],
        tools=None,
    )
    assert result.content == "public data approved"
    client.close()

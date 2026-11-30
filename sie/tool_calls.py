from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Sequence

import httpx

from sie.policy import assert_data_policy, deployment_mode


@dataclass(frozen=True)
class SIEChatToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class SIEChatResult:
    content: str | None
    tool_calls: tuple[SIEChatToolCall, ...]
    finish_reason: str
    usage: dict[str, Any]


class SIEChatError(RuntimeError):
    pass


class SIEChatToolClient:
    """OpenAI-compatible SIE chat client. It returns tool requests; it never executes tools."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
        data_classification: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.deployment_mode = deployment_mode()
        configured_base_url = base_url
        if configured_base_url is None and self.deployment_mode == "self_hosted":
            configured_base_url = os.getenv("SIE_CHAT_BASE_URL")
        self.base_url = (configured_base_url or os.getenv("SIE_BASE_URL", "https://api.superlinked.com")).rstrip("/")
        self.data_classification = (data_classification or os.getenv("PRECEDENT_DATA_CLASSIFICATION", "confidential")).strip().lower()
        self.api_key = None if self.deployment_mode == "self_hosted" else (api_key or os.getenv("SIE_API_KEY", "").strip() or None)
        self.model = model or os.getenv("SIE_TOOL_MODEL", "").strip() or None
        self.timeout_s = timeout_s or float(os.getenv("SIE_TIMEOUT_S", "120"))
        if not self.model:
            raise RuntimeError(
                "SIE_TOOL_MODEL is not configured. Tool-calling model selection remains unlocked."
            )
        if not self.api_key and self.deployment_mode == "serverless" and http_client is None:
            raise RuntimeError("SIE_API_KEY is required for the SIE Serverless chat-completions API")
        assert_data_policy(classification=self.data_classification, require_free_credits=True)
        if self.deployment_mode == "serverless" and os.getenv("SIE_CONFIRM_GENERATION_FREE_CREDITS", "").strip().upper() != "YES":
            raise RuntimeError("generation cost gate: verify free SIE credits and no paid billing before enabling tool-calling")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=httpx.Timeout(self.timeout_s))

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_completion_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> SIEChatResult:
        if not messages:
            raise ValueError("messages cannot be empty")
        if not 1 <= max_completion_tokens <= 8192:
            raise ValueError("max_completion_tokens must be between 1 and 8192")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

        payload = {
            "model": self.model,
            "messages": list(messages),
            "max_completion_tokens": max_completion_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        # SIE Serverless GLM relay uses max_completion_tokens as documented.
        # Omit tools for ordinary text generation; include them only for agent turns.
        if tools:
            payload["tools"] = list(tools)

        headers = {"Content-Type": "application/json"}
        if self.deployment_mode == "self_hosted":
            # Match the SDK's remote="forbid" behavior for confidential local processing.
            headers["X-SIE-Remote"] = "forbid"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = self._http.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise SIEChatError("SIE chat-completions request timed out") from exc
        except httpx.HTTPError as exc:
            raise SIEChatError(f"SIE chat-completions transport error: {type(exc).__name__}") from exc

        if response.status_code >= 400:
            body = response.text[:1200]
            if self.api_key:
                body = body.replace(self.api_key, "[REDACTED]")
            body = re.sub(r"(?i)sk-sie-[A-Za-z0-9_\-]+", "[REDACTED_SIE_KEY]", body)
            raise SIEChatError(f"SIE chat-completions returned HTTP {response.status_code}: {body}")

        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise SIEChatError("SIE chat-completions returned an invalid response shape") from exc

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise SIEChatError("SIE assistant content must be a string or null")
        parsed_calls: list[SIEChatToolCall] = []
        seen_call_ids: set[str] = set()
        for call in message.get("tool_calls") or []:
            try:
                function = call["function"]
                raw_args = function.get("arguments") or "{}"
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                name = function["name"]
                call_id = call["id"]
            except (ValueError, KeyError, TypeError) as exc:
                raise SIEChatError("SIE returned a malformed tool call") from exc
            if not isinstance(arguments, dict) or not isinstance(name, str) or not isinstance(call_id, str):
                raise SIEChatError("SIE tool call must contain a function name and object arguments")
            if call_id in seen_call_ids:
                raise SIEChatError("SIE returned duplicate tool-call IDs")
            seen_call_ids.add(call_id)
            if len(json.dumps(arguments, ensure_ascii=False)) > 20000:
                raise SIEChatError("SIE tool arguments exceed the 20 KB safety limit")
            parsed_calls.append(SIEChatToolCall(call_id, name, arguments))
        if len(parsed_calls) > 4:
            raise SIEChatError("SIE returned more than four tool calls in one response")

        finish_reason = str(choice.get("finish_reason") or "unknown")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        if not (content and content.strip()) and not parsed_calls:
            # Do not log reasoning_content itself; expose only safe diagnostics.
            reasoning_present = bool(message.get("reasoning_content"))
            raise SIEChatError(
                "SIE returned neither assistant text nor tool calls "
                f"(finish_reason={finish_reason}, usage={json.dumps(usage, sort_keys=True)}, "
                f"reasoning_content_present={reasoning_present})"
            )
        return SIEChatResult(content, tuple(parsed_calls), finish_reason, usage)


    def generate_result(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
    ) -> SIEChatResult:
        """Generate plain text through the same SIE chat endpoint used for tools."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt cannot be empty")
        result = self.complete(
            [{"role": "user", "content": prompt}],
            tools=None,
            max_completion_tokens=max_new_tokens,
            temperature=temperature,
        )
        if result.tool_calls:
            raise SIEChatError("SIE text generation unexpectedly returned tool calls")
        if result.finish_reason == "length":
            raise SIEChatError("SIE text generation was truncated at max_completion_tokens")
        if not result.content or not result.content.strip():
            raise SIEChatError("SIE text generation returned no content")
        return result

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
    ) -> str:
        """TextGenerator/TestGenerator-compatible adapter for PRECEDENT."""
        result = self.generate_result(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        return result.content.strip()

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

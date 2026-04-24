"""Provider adapters.

Each provider implements `BaseProvider.complete()`. All network I/O happens here —
the router never touches raw HTTP. Providers raise `ProviderError` on failure, which
the router catches to drive fallback.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from llm_router.models import LLMRequest


class ProviderError(Exception):
    """Raised when a provider fails (transient or permanent).

    The `retryable` flag tells the router whether it's worth retrying this provider
    with backoff, or whether to skip straight to the next fallback.
    """

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class RawCompletion:
    """What a provider returns. Prices are resolved by the router via the policy."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


class BaseProvider(ABC):
    """Abstract base. Extend this to add a new provider."""

    name: str

    @abstractmethod
    async def complete(self, req: LLMRequest, model: str) -> RawCompletion:
        """Issue a completion call. Must raise ProviderError on failure."""
        ...


# ---------------------------------------------------------------------------
# Mock provider — used by tests and examples. Zero network, zero API keys.
# ---------------------------------------------------------------------------


class MockProvider(BaseProvider):
    """Deterministic mock for tests. Echoes a transformation of the prompt."""

    name = "mock"

    def __init__(self, fail_models: set[str] | None = None, latency_ms: int = 5):
        self.fail_models = fail_models or set()
        self.latency_ms = latency_ms

    async def complete(self, req: LLMRequest, model: str) -> RawCompletion:
        if model in self.fail_models:
            raise ProviderError(f"mock: model {model} configured to fail", retryable=False)
        text = f"[mock:{model}] {req.prompt[:80]}"
        # Crude token counting: ~4 chars per token, fine for tests
        input_tokens = max(1, len(req.prompt) // 4)
        output_tokens = max(1, len(text) // 4)
        return RawCompletion(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=self.latency_ms,
        )


# ---------------------------------------------------------------------------
# OpenAI-compatible provider (also works with OpenRouter, Groq, Together, etc.)
# ---------------------------------------------------------------------------


class OpenAIProvider(BaseProvider):
    """Calls any OpenAI-compatible /v1/chat/completions endpoint.

    By setting `base_url` you can also point this at OpenRouter, Groq, Together,
    or a self-hosted vLLM / Ollama gateway.
    """

    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
    ):
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY not set")
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
        )

    async def complete(self, req: LLMRequest, model: str) -> RawCompletion:
        messages: list[dict[str, str]] = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": req.prompt})

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        }

        t0 = time.perf_counter()
        try:
            r = await self._client.post("/chat/completions", json=payload)
        except httpx.RequestError as e:
            raise ProviderError(f"openai transport error: {e}", retryable=True) from e

        latency_ms = int((time.perf_counter() - t0) * 1000)

        if r.status_code == 429 or r.status_code >= 500:
            raise ProviderError(f"openai {r.status_code}: {r.text[:200]}", retryable=True)
        if r.status_code >= 400:
            raise ProviderError(f"openai {r.status_code}: {r.text[:200]}", retryable=False)

        body = r.json()
        usage = body.get("usage", {})
        return RawCompletion(
            text=body["choices"][0]["message"]["content"],
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------------------
# Anthropic provider
# ---------------------------------------------------------------------------


class AnthropicProvider(BaseProvider):
    """Calls Anthropic's /v1/messages endpoint."""

    name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 30.0,
    ):
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY not set")
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            },
            timeout=timeout,
        )

    async def complete(self, req: LLMRequest, model: str) -> RawCompletion:
        payload: dict[str, object] = {
            "model": model,
            "messages": [{"role": "user", "content": req.prompt}],
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        }
        if req.system:
            payload["system"] = req.system

        t0 = time.perf_counter()
        try:
            r = await self._client.post("/v1/messages", json=payload)
        except httpx.RequestError as e:
            raise ProviderError(f"anthropic transport error: {e}", retryable=True) from e

        latency_ms = int((time.perf_counter() - t0) * 1000)

        if r.status_code == 429 or r.status_code >= 500:
            raise ProviderError(f"anthropic {r.status_code}: {r.text[:200]}", retryable=True)
        if r.status_code >= 400:
            raise ProviderError(f"anthropic {r.status_code}: {r.text[:200]}", retryable=False)

        body = r.json()
        text = "".join(block.get("text", "") for block in body.get("content", []))
        usage = body.get("usage", {})
        return RawCompletion(
            text=text,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            latency_ms=latency_ms,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

"""Router — the heart of the library.

Responsibilities:
  1. Apply the routing policy to pick primary + fallback chain
  2. Call providers with retry (exponential backoff) for retryable errors
  3. On failure, walk the fallback chain
  4. Return a typed response with cost + latency + fallback count
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable

from llm_router.models import CostRecord, LLMRequest, LLMResponse
from llm_router.policies import RoutingPolicy, default_policy
from llm_router.providers import BaseProvider, MockProvider, ProviderError

log = logging.getLogger(__name__)


class Router:
    """Routes `LLMRequest` → `LLMResponse` via policy + fallback chain."""

    def __init__(
        self,
        providers: Iterable[BaseProvider],
        policy: RoutingPolicy,
        max_retries: int = 2,
    ):
        self._providers: dict[str, BaseProvider] = {p.name: p for p in providers}
        self._policy = policy
        self._max_retries = max_retries
        self._cost_log: list[CostRecord] = []

    # ------------------------------------------------------------------ factory

    @classmethod
    def from_default_policy(cls, include_real_providers: bool = False) -> Router:
        """Mock-only router by default (safe for tests, demos, docs).

        Pass `include_real_providers=True` to add OpenAI/Anthropic using env keys.
        Missing keys are tolerated — the router will just skip those providers.
        """
        providers: list[BaseProvider] = [MockProvider()]
        if include_real_providers:
            providers.extend(_load_real_providers())
        return cls(providers=providers, policy=default_policy())

    # ---------------------------------------------------------------- main API

    async def complete(self, req: LLMRequest) -> LLMResponse:
        decision = self._policy.decide(req)
        chain: list[tuple[str, str]] = [
            (decision.primary_provider, decision.primary_model),
            *decision.fallbacks,
        ]

        last_error: Exception | None = None
        for idx, (provider_name, model) in enumerate(chain):
            provider = self._providers.get(provider_name)
            if provider is None:
                log.info("router: skipping %s — provider not registered", provider_name)
                continue

            try:
                raw = await self._call_with_retry(provider, req, model)
            except ProviderError as e:
                log.warning("router: %s/%s failed: %s — trying next", provider_name, model, e)
                last_error = e
                continue

            tier = self._policy.price(provider_name, model)
            cost_usd = tier.cost_usd(raw.input_tokens, raw.output_tokens) if tier else 0.0
            record = CostRecord(
                provider=provider_name,
                model=model,
                input_tokens=raw.input_tokens,
                output_tokens=raw.output_tokens,
                cost_usd=cost_usd,
                latency_ms=raw.latency_ms,
            )
            self._cost_log.append(record)

            return LLMResponse(
                text=raw.text,
                provider=provider_name,
                model=model,
                input_tokens=raw.input_tokens,
                output_tokens=raw.output_tokens,
                cost_usd=cost_usd,
                latency_ms=raw.latency_ms,
                fallbacks_used=idx,
            )

        raise RuntimeError(f"All {len(chain)} providers failed; last error: {last_error}")

    # -------------------------------------------------------------- utilities

    def cost_summary(self) -> dict[str, float]:
        """Total cost per provider across the session."""
        totals: dict[str, float] = {}
        for r in self._cost_log:
            totals[r.provider] = totals.get(r.provider, 0.0) + r.cost_usd
        return totals

    def cost_records(self) -> list[CostRecord]:
        return list(self._cost_log)

    # ----------------------------------------------------------------- internals

    async def _call_with_retry(
        self, provider: BaseProvider, req: LLMRequest, model: str
    ):
        """Retry retryable errors with exponential backoff (capped). Non-retryable
        errors bubble up to the fallback loop."""
        delay = 0.5
        for attempt in range(self._max_retries + 1):
            try:
                return await provider.complete(req, model)
            except ProviderError as e:
                if not e.retryable or attempt == self._max_retries:
                    raise
                log.info("router: retrying %s/%s after %.2fs (attempt %d)",
                         provider.name, model, delay, attempt + 1)
                await asyncio.sleep(delay)
                delay *= 2


# ---------------------------------------------------------------------------


def _load_real_providers() -> list[BaseProvider]:
    """Best-effort: load any provider whose env key is set."""
    out: list[BaseProvider] = []
    try:
        from llm_router.providers import OpenAIProvider
        out.append(OpenAIProvider())
    except ValueError:
        pass
    try:
        from llm_router.providers import AnthropicProvider
        out.append(AnthropicProvider())
    except ValueError:
        pass
    return out

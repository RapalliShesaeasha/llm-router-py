"""Demonstrates the fallback chain.

We configure a policy where the primary model fails, and observe the router
transparently fall back to the next provider in the chain.

Run:
    python examples/02_fallback.py
"""

from __future__ import annotations

import asyncio

from llm_router import (
    Complexity,
    LLMRequest,
    MockProvider,
    ModelTier,
    Router,
    RoutingPolicy,
    TaskType,
)


async def main() -> None:
    policy = RoutingPolicy(
        tiers={
            Complexity.LOW: [
                ModelTier("mock", "always-breaks", 0.0, 0.0),
                ModelTier("mock", "works-fine", 0.0, 0.0),
            ],
            Complexity.MEDIUM: [ModelTier("mock", "works-fine", 0.0, 0.0)],
            Complexity.HIGH: [ModelTier("mock", "works-fine", 0.0, 0.0)],
        }
    )
    router = Router(
        providers=[MockProvider(fail_models={"always-breaks"})],
        policy=policy,
    )

    resp = await router.complete(
        LLMRequest(task=TaskType.SIMPLE_QA, prompt="any prompt")
    )

    print(f"Served by: {resp.model}")
    print(f"Fallbacks used: {resp.fallbacks_used}")
    print(f"Text: {resp.text}")


if __name__ == "__main__":
    asyncio.run(main())

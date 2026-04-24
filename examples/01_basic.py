"""Basic usage — routes a simple QA task through MockProvider.

Run:
    python examples/01_basic.py
"""

from __future__ import annotations

import asyncio

from llm_router import LLMRequest, Router, TaskType


async def main() -> None:
    router = Router.from_default_policy()

    resp = await router.complete(
        LLMRequest(
            task=TaskType.SIMPLE_QA,
            prompt="What is the capital of France?",
            max_tokens=50,
        )
    )

    print("Answer:", resp.text)
    print(f"→ {resp.provider}/{resp.model}")
    print(f"→ tokens: {resp.input_tokens} in / {resp.output_tokens} out")
    print(f"→ cost: ${resp.cost_usd:.5f}")
    print(f"→ latency: {resp.latency_ms}ms")
    print(f"→ fallbacks used: {resp.fallbacks_used}")


if __name__ == "__main__":
    asyncio.run(main())

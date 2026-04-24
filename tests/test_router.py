"""Core router behaviour — routing, fallback, cost tracking."""

from __future__ import annotations

import pytest

from llm_router.models import Complexity, LLMRequest, TaskType
from llm_router.policies import (
    ComplexityClassifier,
    ModelTier,
    RoutingPolicy,
    mock_only_policy,
)
from llm_router.providers import MockProvider
from llm_router.router import Router


@pytest.mark.asyncio
async def test_basic_completion(mock_router: Router) -> None:
    resp = await mock_router.complete(
        LLMRequest(task=TaskType.SIMPLE_QA, prompt="hello world")
    )
    assert resp.provider == "mock"
    assert resp.model == "mock-small"
    assert "hello world" in resp.text
    assert resp.fallbacks_used == 0
    assert resp.latency_ms >= 0


@pytest.mark.asyncio
async def test_complexity_classification() -> None:
    c = ComplexityClassifier()
    assert c.classify(LLMRequest(task=TaskType.SIMPLE_QA, prompt="hi")) == Complexity.LOW
    assert c.classify(LLMRequest(task=TaskType.CODE_GEN, prompt="x")) == Complexity.MEDIUM
    assert c.classify(LLMRequest(task=TaskType.REASONING, prompt="x")) == Complexity.HIGH


@pytest.mark.asyncio
async def test_long_prompt_upgrades_bucket() -> None:
    c = ComplexityClassifier()
    long_prompt = "a" * 10_000
    # SIMPLE_QA would normally be LOW; long prompt promotes to MEDIUM
    assert c.classify(LLMRequest(task=TaskType.SIMPLE_QA, prompt=long_prompt)) == Complexity.MEDIUM


@pytest.mark.asyncio
async def test_fallback_chain_kicks_in_on_failure() -> None:
    """Primary model fails → router walks to next fallback and succeeds."""
    policy = RoutingPolicy(
        tiers={
            Complexity.LOW: [
                ModelTier("mock", "broken-model", 0.0, 0.0),  # will fail
                ModelTier("mock", "backup-model", 0.0, 0.0),  # will succeed
            ],
            Complexity.MEDIUM: [ModelTier("mock", "backup-model", 0.0, 0.0)],
            Complexity.HIGH: [ModelTier("mock", "backup-model", 0.0, 0.0)],
        }
    )
    router = Router(
        providers=[MockProvider(fail_models={"broken-model"})],
        policy=policy,
    )

    resp = await router.complete(
        LLMRequest(task=TaskType.SIMPLE_QA, prompt="test fallback")
    )
    assert resp.model == "backup-model"
    assert resp.fallbacks_used == 1


@pytest.mark.asyncio
async def test_all_providers_failing_raises() -> None:
    policy = RoutingPolicy(
        tiers={
            Complexity.LOW: [ModelTier("mock", "broken-model", 0.0, 0.0)],
            Complexity.MEDIUM: [ModelTier("mock", "broken-model", 0.0, 0.0)],
            Complexity.HIGH: [ModelTier("mock", "broken-model", 0.0, 0.0)],
        }
    )
    router = Router(
        providers=[MockProvider(fail_models={"broken-model"})],
        policy=policy,
    )
    with pytest.raises(RuntimeError, match="All .* providers failed"):
        await router.complete(LLMRequest(task=TaskType.SIMPLE_QA, prompt="x"))


@pytest.mark.asyncio
async def test_cost_tracking_accumulates() -> None:
    policy = RoutingPolicy(
        tiers={
            Complexity.LOW: [ModelTier("mock", "mock-small", 1.0, 2.0)],
            Complexity.MEDIUM: [ModelTier("mock", "mock-medium", 10.0, 20.0)],
            Complexity.HIGH: [ModelTier("mock", "mock-large", 100.0, 200.0)],
        }
    )
    router = Router(providers=[MockProvider()], policy=policy)

    await router.complete(LLMRequest(task=TaskType.SIMPLE_QA, prompt="a"))
    await router.complete(LLMRequest(task=TaskType.CODE_GEN, prompt="b"))

    summary = router.cost_summary()
    assert "mock" in summary
    assert summary["mock"] > 0.0
    assert len(router.cost_records()) == 2


@pytest.mark.asyncio
async def test_routing_decision_metadata(mock_router: Router) -> None:
    resp = await mock_router.complete(
        LLMRequest(task=TaskType.REASONING, prompt="x")
    )
    # REASONING maps to HIGH → mock-large in mock_only_policy
    assert resp.model == "mock-large"

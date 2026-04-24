"""Routing policy — turn a (task, prompt) into (provider, model, fallbacks)."""

from __future__ import annotations

from dataclasses import dataclass, field

from llm_router.models import Complexity, LLMRequest, RoutingDecision, TaskType


@dataclass(frozen=True)
class ModelTier:
    """A (provider, model) pair with pricing (USD per 1M tokens)."""

    provider: str
    model: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_usd_per_mtok / 1_000_000
            + output_tokens * self.output_usd_per_mtok / 1_000_000
        )


class ComplexityClassifier:
    """Heuristic classifier. Swap for an LLM-based one if you want.

    The heuristic is intentionally simple: task type is the strongest signal,
    prompt length is a weak tie-breaker.
    """

    TASK_COMPLEXITY: dict[TaskType, Complexity] = {
        TaskType.SIMPLE_QA: Complexity.LOW,
        TaskType.CLASSIFY: Complexity.LOW,
        TaskType.SUMMARIZE: Complexity.LOW,
        TaskType.EXTRACT_JSON: Complexity.MEDIUM,
        TaskType.CODE_GEN: Complexity.MEDIUM,
        TaskType.CODE_REVIEW: Complexity.MEDIUM,
        TaskType.REASONING: Complexity.HIGH,
        TaskType.LONG_CONTEXT: Complexity.HIGH,
    }

    def classify(self, req: LLMRequest) -> Complexity:
        base = self.TASK_COMPLEXITY.get(req.task, Complexity.MEDIUM)
        # Upgrade one bucket if prompt is very long — proxy for context size.
        if len(req.prompt) > 8_000 and base == Complexity.LOW:
            return Complexity.MEDIUM
        if len(req.prompt) > 20_000 and base == Complexity.MEDIUM:
            return Complexity.HIGH
        return base


@dataclass
class RoutingPolicy:
    """Maps complexity buckets to ordered lists of ModelTier (primary + fallbacks)."""

    tiers: dict[Complexity, list[ModelTier]] = field(default_factory=dict)
    classifier: ComplexityClassifier = field(default_factory=ComplexityClassifier)

    def decide(self, req: LLMRequest) -> RoutingDecision:
        complexity = self.classifier.classify(req)
        chain = self.tiers.get(complexity, [])
        if not chain:
            raise ValueError(f"No models configured for complexity={complexity}")
        primary = chain[0]
        fallbacks = [(t.provider, t.model) for t in chain[1:]]
        return RoutingDecision(
            primary_provider=primary.provider,
            primary_model=primary.model,
            fallbacks=fallbacks,
            complexity=complexity,
        )

    def price(self, provider: str, model: str) -> ModelTier | None:
        for chain in self.tiers.values():
            for tier in chain:
                if tier.provider == provider and tier.model == model:
                    return tier
        return None


def default_policy() -> RoutingPolicy:
    """A sensible default for 2026 pricing. Edit freely."""
    return RoutingPolicy(
        tiers={
            Complexity.LOW: [
                ModelTier("openai", "gpt-4o-mini", 0.15, 0.60),
                ModelTier("anthropic", "claude-haiku-4-5-20251001", 1.00, 5.00),
                ModelTier("mock", "mock-small", 0.0, 0.0),
            ],
            Complexity.MEDIUM: [
                ModelTier("openai", "gpt-4o", 2.50, 10.00),
                ModelTier("anthropic", "claude-sonnet-4-6", 3.00, 15.00),
                ModelTier("mock", "mock-medium", 0.0, 0.0),
            ],
            Complexity.HIGH: [
                ModelTier("anthropic", "claude-opus-4-7", 15.00, 75.00),
                ModelTier("openai", "gpt-4o", 2.50, 10.00),
                ModelTier("mock", "mock-large", 0.0, 0.0),
            ],
        }
    )


def mock_only_policy() -> RoutingPolicy:
    """Policy used by tests — everything routes to MockProvider."""
    return RoutingPolicy(
        tiers={
            Complexity.LOW: [ModelTier("mock", "mock-small", 0.0, 0.0)],
            Complexity.MEDIUM: [ModelTier("mock", "mock-medium", 0.0, 0.0)],
            Complexity.HIGH: [ModelTier("mock", "mock-large", 0.0, 0.0)],
        }
    )

"""Pydantic models shared across the router."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """Coarse-grained task categories used for routing.

    Add new task types here; the default policy will treat unknown tasks as MEDIUM.
    """

    SIMPLE_QA = "simple_qa"
    SUMMARIZE = "summarize"
    CLASSIFY = "classify"
    EXTRACT_JSON = "extract_json"
    CODE_GEN = "code_gen"
    CODE_REVIEW = "code_review"
    REASONING = "reasoning"
    LONG_CONTEXT = "long_context"


class Complexity(str, Enum):
    """Routing bucket. Maps to model tiers via the policy."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class LLMRequest(BaseModel):
    """A single request the caller hands to the Router."""

    task: TaskType
    prompt: str
    system: str | None = None
    max_tokens: int = Field(default=512, ge=1, le=32_000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class CostRecord(BaseModel):
    """Attribution for a single completed call."""

    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


class LLMResponse(BaseModel):
    """What the Router returns to the caller."""

    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    fallbacks_used: int = 0


class RoutingDecision(BaseModel):
    """Internal: the provider+model selected for a given request, plus fallbacks."""

    primary_provider: str
    primary_model: str
    fallbacks: list[tuple[str, str]] = Field(default_factory=list)
    complexity: Complexity

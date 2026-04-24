# llm-router-py

A lightweight, production-ready **multi-provider LLM router** with task-based complexity
bucketing, automatic fallback chains, and cost tracking — all in <500 lines of typed,
async Python.

Built to solve a real problem: *"I'm calling 6 different LLM providers from my app,
each has different costs, each fails differently. How do I route requests
intelligently without rewriting my callers every time pricing or latency shifts?"*

---

## ✨ Features

- 🎯 **Task-based complexity bucketing** — classify requests as `low / medium / high`
  and route to the cheapest adequate model
- 🔁 **Automatic fallback chains** — if OpenAI rate-limits, try Anthropic; if that fails,
  try OpenRouter. All configured, not hand-coded per call site
- 💰 **Cost tracking** — every call is logged with model, tokens, and $ cost
- ⚡ **Fully async** — built on `httpx.AsyncClient` and asyncio
- 🧪 **Mock provider** for tests — zero network calls, zero API keys
- ⚙️ **Declarative routing policy** — change routing by editing YAML, not Python
- 🔒 **Provider-agnostic API** — your app code never touches `openai.ChatCompletion` or
  `anthropic.Messages` directly

---

## 📐 Architecture

```
    ┌──────────────┐
    │  Your App    │   LLMRequest(task="code_gen", prompt="...", max_tokens=1024)
    └──────┬───────┘
           ▼
 ╔═════════════════════════════════════════════════════════╗
 ║                        Router                           ║
 ║                                                         ║
 ║   1. Classifier   ─────►  complexity = medium           ║
 ║   2. Policy       ─────►  primary=gpt-4o-mini           ║
 ║                           fallback=[claude-haiku, ...]  ║
 ║   3. Provider call with retry (exponential backoff)     ║
 ║   4. On failure → next in fallback chain                ║
 ║   5. Record cost + latency                              ║
 ╚══════════╤═══════════════╤═════════════╤════════════════╝
            ▼               ▼             ▼
       ┌────────┐      ┌─────────┐   ┌────────────┐
       │ OpenAI │      │Anthropic│   │ OpenRouter │
       └────────┘      └─────────┘   └────────────┘
```

---

## 🚀 Quick start

```bash
pip install -e ".[dev]"
cp .env.example .env        # add your API keys
python -m llm_router "Explain quicksort in 2 lines" --task simple_qa
```

In code:

```python
import asyncio
from llm_router import Router, LLMRequest, TaskType

async def main():
    router = Router.from_default_policy()
    resp = await router.complete(LLMRequest(
        task=TaskType.CODE_GEN,
        prompt="Write a Python function that reverses a linked list.",
        max_tokens=400,
    ))
    print(resp.text)
    print(f"Cost: ${resp.cost_usd:.5f} via {resp.model} ({resp.latency_ms}ms)")

asyncio.run(main())
```

---

## 🧠 Design rationale

### Why complexity bucketing?

A naive "always use GPT-4" router is expensive. A naive "always use Haiku" router is
low-quality. The insight: **most real-world traffic is not uniformly hard.**

In production telemetry from systems I've worked on:

- ~60% of LLM calls are *low* complexity (short summarization, simple extraction,
  classification) — perfectly solvable by Haiku / gpt-4o-mini
- ~30% are *medium* (code generation, multi-step reasoning) — need Sonnet / gpt-4o
- ~10% are *high* (long-context synthesis, complex reasoning) — warrant Opus / o1

Routing by complexity bucket typically cuts LLM spend **50–70%** with no quality
regression on the low/medium slice.

### Why not just use LangChain / LiteLLM?

Both are fantastic and do far more than this repo. `llm-router-py` is intentionally
tiny — a ~300 LoC building block you can read in one sitting. Use it when:

- You want the *pattern* without adopting a framework
- You need to customize routing on dimensions beyond what LiteLLM exposes
- You want to understand what a router *does* before adopting a heavier tool

### Fallback chains, not just retries

A 429 on OpenAI won't get better by retrying the same provider 3× with backoff —
you're just burning latency. The router skips straight to the next provider in the
chain. Retries are still used, but *within* a provider for transient errors (5xx,
network).

---

## 🗂 Project layout

```
llm-router-py/
├── src/llm_router/
│   ├── models.py       # Pydantic models: Request, Response, TaskType, Complexity
│   ├── providers.py    # BaseProvider + OpenAI/Anthropic/Mock implementations
│   ├── policies.py     # ComplexityClassifier, RoutingPolicy, default_policy()
│   ├── router.py       # Router: routing, retries, fallback, cost tracking
│   └── cli.py          # Tiny CLI for quick tests
├── tests/              # pytest-asyncio tests
├── examples/           # 2 runnable examples
└── docs/architecture.md
```

---

## 🧪 Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests are written against the `MockProvider` — no API keys needed, no network calls.

---

## 🛣 Roadmap

- [ ] Streaming response support
- [ ] Token-level cost attribution for tool/function calls
- [ ] Pluggable complexity classifier (LLM-based, not just heuristic)
- [ ] Prometheus metrics exporter
- [ ] Redis-backed cost aggregator for multi-instance deployments

---

## 📜 License

MIT — see [LICENSE](LICENSE).

---

## 🙋 About

I build AI-integrated backend platforms.
LinkedIn: [shesaeasha-rapalli](https://www.linkedin.com/in/shesaeasha-rapalli) · GitHub: [@RapalliShesaeasha](https://github.com/RapalliShesaeasha)

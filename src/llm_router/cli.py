"""Small CLI: `python -m llm_router "prompt" --task simple_qa`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from dotenv import load_dotenv

from llm_router.models import LLMRequest, TaskType
from llm_router.router import Router


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="llm-router quick CLI")
    parser.add_argument("prompt", help="The prompt to send")
    parser.add_argument(
        "--task",
        default="simple_qa",
        choices=[t.value for t in TaskType],
        help="Task type (drives routing)",
    )
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use real providers (OpenAI, Anthropic) instead of mock",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    args = parser.parse_args()

    router = Router.from_default_policy(include_real_providers=args.real)
    req = LLMRequest(
        task=TaskType(args.task),
        prompt=args.prompt,
        max_tokens=args.max_tokens,
    )

    resp = asyncio.run(router.complete(req))

    if args.json:
        print(json.dumps(resp.model_dump(), indent=2))
    else:
        print(resp.text)
        print(
            f"\n─ {resp.provider}/{resp.model} · ${resp.cost_usd:.5f} · "
            f"{resp.latency_ms}ms · fallbacks={resp.fallbacks_used}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()

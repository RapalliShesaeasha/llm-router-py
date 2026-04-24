# Architecture

## Design principles

1. **Thin, readable, auditable.** The whole library fits in <500 lines of hand-written
   Python. You should be able to read the source in an hour and reason about every
   failure mode.
2. **Declarative routing.** Changing which model handles which task type should be a
   data edit (YAML / Python dict), not a code edit.
3. **Provider-agnostic.** Your business code sees `LLMRequest` / `LLMResponse`. It
   never imports `openai` or `anthropic` SDKs directly.
4. **Fail loudly; recover gracefully.** Retries are for transient errors. Fallbacks
   are for provider-level failures. Total failure raises — never silently returns
   a bad result.

## Request lifecycle

```
LLMRequest
    │
    ▼
┌────────────────────────┐
│ ComplexityClassifier   │  (swap for LLM-based classifier if you want)
└────────┬───────────────┘
         │ complexity = LOW | MEDIUM | HIGH
         ▼
┌────────────────────────┐
│ RoutingPolicy.decide() │
└────────┬───────────────┘
         │ primary + ordered fallback list
         ▼
    ┌────────────────────┐
    │  For each tier:    │
    │    retry k times   │
    │    on failure →    │
    │    next fallback   │
    └────────┬───────────┘
             ▼
    LLMResponse + CostRecord
```

## Extending

### Adding a new provider

Subclass `BaseProvider`, implement `complete(req, model) -> RawCompletion`. Raise
`ProviderError(retryable=True)` for transient failures (5xx, rate limits, timeouts)
and `retryable=False` for permanent ones (auth failures, bad request).

### Adding a new routing dimension

Today we route on `complexity` alone. To route on e.g. `region` or `tenant_tier`,
extend `RoutingPolicy.decide()` to accept extra context and key the `tiers` dict on
a richer type than `Complexity`.

### Using an LLM-based classifier

Replace `ComplexityClassifier.classify` with a call to a cheap/fast model
(gpt-4o-mini, claude-haiku) that returns `low|medium|high`. Cache results by
prompt hash to avoid double-billing.

## Why this design scales

- **Zero hot-path Python work.** All serious work is I/O-bound on provider HTTP.
- **Stateless router.** You can run N instances behind a load balancer; cost records
  can be flushed to Redis / Prometheus as needed.
- **Pluggable policy.** Policies can be hot-reloaded from a config store without
  redeploying — useful when prices change or a new model lands.

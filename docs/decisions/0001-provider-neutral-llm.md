# ADR 0001: Provider-neutral, allowlisted chat model selection

- Status: accepted
- Date: 2026-07-26

## Context

The API contained OpenAI and Anthropic classes, but model choice was global and
the query path reused `LLM_PROVIDER` to select the embedding backend. Selecting
Anthropic therefore attempted to construct an unsupported Anthropic embedder.
The offline mode returned a canned response and did not prove that a real LLM
could complete the pipeline.

Regulated workflows also require the exact provider and model to be traceable,
while user-controlled endpoints would introduce credential and SSRF risks.

## Decision

Introduce a shared `packages/llm` package with:

- one asynchronous completion contract;
- provider-specific clients for OpenAI, Anthropic, Ollama, and one trusted
  OpenAI-compatible endpoint;
- Pydantic-validated structured output for every provider;
- a server-controlled model allowlist used by both discovery and query APIs;
- normalized provider/model/token/latency metadata;
- independent chat and embedding configuration.

Persist the provider separately from the model and include both in answer audit
events. Reject a model selection that is not enabled by the deployment.

Use Ollama with Qwen as the real no-paid-API reference path. Keep mock mode for
unit tests and lightweight UI inspection only.

## Consequences

Positive:

- users can select configured models without seeing credentials;
- adding a provider does not change answer-generation orchestration;
- Claude no longer affects embedding selection;
- local Qwen can exercise the real structured generation path;
- responses and audit events identify the provider and model used.

Trade-offs:

- provider capabilities differ, so each adapter owns its structured-output
  mechanism;
- an embedding profile remains deployment-wide because one pgvector index
  cannot safely mix vector spaces;
- the OpenAI-compatible option represents one trusted configured endpoint, not
  arbitrary request-time endpoints;
- local model quality and latency depend on host hardware.

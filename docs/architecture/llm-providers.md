# Provider-neutral LLM architecture

## Goal

Allow an API or web user to choose among models enabled by the deployment
without coupling retrieval to the chat provider, accepting arbitrary endpoints,
or exposing provider credentials to the browser.

## Request flow

```text
Web model selector
        |
        | GET /api/v1/llm/models
        v
Server-controlled model allowlist
        |
        | POST /api/v1/query with llm.provider + llm.model
        v
ModelCatalog.resolve()
        |
        v
create_llm_client()
        |
        +-- OpenAIClient
        +-- AnthropicClient
        +-- OllamaClient (local Qwen)
        +-- OpenAICompatibleClient
        +-- MockLLMClient (tests only)
        |
        v
Pydantic StructuredAnswerOutput
        |
        v
Citation grounding check -> confidence -> persistence -> audit event
```

## Boundaries

- `packages/llm/` owns provider contracts, provider implementations, normalized
  response metadata, model allowlisting, and client construction.
- `apps/api/app/config.py` owns deployment credentials and trusted endpoints.
- `apps/api/app/routers/llm.py` exposes safe model discovery.
- `apps/api/app/routers/query.py` resolves a user selection and orchestrates
  retrieval, generation, persistence, and audit.
- `packages/retrieval/` owns embeddings. `EMBEDDING_PROVIDER` is deliberately
  independent from `LLM_PROVIDER`.

The browser receives model identifiers and availability only. API keys and
base URLs remain server-side.

## Provider behavior

| Provider | Transport | Structured output |
| --- | --- | --- |
| OpenAI | Official async SDK | SDK-native Pydantic parsing |
| Anthropic | Official async SDK | Forced tool use with a Pydantic-derived input schema |
| Ollama | Native `/api/chat` | Pydantic JSON Schema passed as `format` |
| OpenAI-compatible | Trusted server-configured base URL | JSON mode plus Pydantic validation |
| Mock | In-process | Deterministic grounded refusal |

Provider failures are normalized into safe application errors. Raw model
output and secrets are not placed in client-visible error messages.

## Model selection and safety

`LLM_ALLOWED_MODELS` is a comma-separated list of `provider::model` entries.
Both the default and every per-request selection must appear in that list.
The delimiter permits model names containing `/` and `:`.

Example:

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:1.5b-instruct
LLM_ALLOWED_MODELS=ollama::qwen2.5:1.5b-instruct,openai::gpt-4o-mini,anthropic::claude-sonnet-4-6
```

Do not accept a base URL or API key in a query request. Adding a hosted
OpenAI-compatible provider is a deployment configuration change.

## Free/local pipeline

`make qwen-up` starts an optional Ollama service, pulls
`qwen2.5:1.5b-instruct`, selects the local Qwen model, uses the fixed
1536-dimensional hashing embedder, builds the app, and applies migrations.

The hashing backend is content-aware and repeatable, but lexical. It is suitable
for pipeline verification and small demonstrations because hybrid retrieval
also includes BM25. A production semantic embedding model should replace it,
and every document must be reindexed when that embedding profile changes.

Run `make qwen-smoke` to verify:

1. API and database readiness.
2. PDF upload.
3. Celery parsing, chunking, embedding, pgvector persistence, and BM25 indexing.
4. Hybrid retrieval.
5. Qwen structured answer or grounded refusal.
6. A verified literal source quotation for every non-refusal answer.
7. Query and response persistence with provider/model metadata and query
   read-back through the API.

# RegIntel AI

Audit-ready clinical document intelligence with evidence-grounded answers and a
real, no-API-key local Qwen test path.

[![CI](https://github.com/prkhunti/regintel-ai/actions/workflows/ci.yaml/badge.svg)](https://github.com/prkhunti/regintel-ai/actions/workflows/ci.yaml)
[![Local Qwen retrieval](https://github.com/prkhunti/regintel-ai/actions/workflows/qwen.yaml/badge.svg)](https://github.com/prkhunti/regintel-ai/actions/workflows/qwen.yaml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](infra/docker-compose.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

RegIntel AI is a portfolio/reference implementation of a document intelligence
system for clinical and regulatory evidence. It ingests PDFs, creates searchable
evidence chunks, combines dense and sparse retrieval, produces structured answers,
verifies source quotations, scores confidence and risk, and records audit events.

Users choose their preferred provider and model in the web application or API.
OpenAI, Anthropic, local Ollama, and one trusted OpenAI-compatible endpoint share
the same answer-generation contract. The repository also includes:

- `qwen2.5:1.5b-instruct` through Ollama for a real, local, full-application test
  without a paid API key
- deterministic mock generation and feature-hashing embeddings for offline
  development and zero-secret quality checks

> RegIntel AI is published as a portfolio and reference implementation. It is not
> a certified medical, clinical, or regulatory system and should not be treated as
> a production deployment.

## Why RegIntel AI

Clinical and regulatory teams need more than plausible answers. Reviewers need to
know which source evidence supports a claim, whether the available evidence was
insufficient, how confidence was derived, and what happened during ingestion,
retrieval, generation, and evaluation.

RegIntel AI makes those concerns inspectable:

- parse PDFs with OCR fallback, section-aware chunking, and table handling
- combine pgvector dense retrieval with BM25 and reciprocal rank fusion
- select an allowlisted provider and model per query or evaluation run
- validate structured model output and verify quoted evidence literally
- calculate confidence and risk signals from retrieval, citation, and coverage
- persist queries, retrieval runs, answers, citations, and audit events
- evaluate retrieval and answer behavior with reusable metrics
- explore document, query, audit, and evaluation flows in a Next.js application

## Key Features

- **Provider-neutral generation**: one typed client contract for OpenAI, Anthropic,
  Ollama, OpenAI-compatible APIs, and the deterministic mock backend.
- **Safe model selection**: users select only server-allowlisted
  `provider::model` pairs; credentials and provider base URLs remain server-side.
- **Real free-model smoke path**: `make qwen-smoke` checks the complete application
  with local Qwen rather than replacing the model with a mock.
- **Asynchronous ingestion**: Celery and Redis coordinate PDF parsing, chunking,
  embedding, indexing, and processing-state updates.
- **Hybrid evidence retrieval**: pgvector, BM25, reciprocal rank fusion, and
  optional rerankers provide inspectable retrieval stages.
- **Grounded answer controls**: structured outputs, literal quotation checks,
  citations, warnings, refusal support, and confidence/risk scoring.
- **Operational traceability**: persisted audit events cover uploads, processing,
  generation or refusal, and evaluation runs.
- **Evaluation-aware engineering**: recall, precision, MRR, citation recall,
  faithfulness, hallucination, refusal accuracy, and latency utilities.

## Architecture

```mermaid
flowchart LR
    U["Web application or API client"] -->|"REST"| A["FastAPI API"]
    A --> C["Allowlisted model catalog"]
    C --> F["LLM client factory"]
    F --> O["OpenAI"]
    F --> N["Anthropic"]
    F --> Q["Ollama / local Qwen"]
    F --> X["Trusted OpenAI-compatible API"]
    F --> M["Deterministic mock"]
    A --> R["Hybrid retrieval"]
    R --> V[("PostgreSQL + pgvector")]
    R --> B["BM25 indexes"]
    A --> W["Celery ingestion worker"]
    W --> P["Parse / OCR / chunk / embed"]
    P --> V
    P --> B
    W <--> E[("Redis")]
    A --> V
```

The browser receives model availability from `GET /api/v1/llm/models`. It never
receives API keys or arbitrary endpoint configuration. Query selection is resolved
through the server-owned catalog before a provider client is constructed. Chat
models and embedding backends are configured independently.

## Supported Providers

| Provider | Example model | Credential | Intended use |
| --- | --- | --- | --- |
| Ollama | `qwen2.5:1.5b-instruct` | None | Real local development and full-app smoke testing |
| OpenAI | `gpt-4o-mini` | `OPENAI_API_KEY` | Hosted OpenAI generation |
| Anthropic | `claude-sonnet-4-6` | `ANTHROPIC_API_KEY` | Hosted Anthropic generation |
| OpenAI-compatible | Server-configured model ID | Optional provider key | One trusted compatible endpoint |
| Mock | `mock` | None | Deterministic offline development and tests |

Model availability is configuration-driven. A model may be visible but marked
unavailable until its provider credential or trusted endpoint is configured.

## Quick Start: Offline Mock

Use Docker Compose v2 with `--wait` support and Make. [Download the ZIP](https://github.com/prkhunti/regintel-ai/archive/refs/heads/main.zip)
and open `regintel-ai-main`, or clone the repository.

```bash
git clone https://github.com/prkhunti/regintel-ai.git
cd regintel-ai
```

Run the application without a model download or provider key.

```bash
make env
make up-build
make migrate
make smoke
```

Compose waits for the ingestion worker to answer a queue ping.
The smoke test creates an isolated project, uploads the sample PDF and waits for
the worker to index it. It queries the mock provider and reads the saved query
back. Look for `"status": "ok"` and the project ID. Open [Projects](http://localhost:3000/projects)
to inspect the workspace. Use `make down` to stop services while keeping your data.

Compose now uses the `regintel-ai` project name. If upgrading, set
`COMPOSE_PROJECT_NAME` to your previous project name to reuse its volumes.

## Quick Start: Real Local Qwen

To test without installing anything locally, open [Local Qwen retrieval](https://github.com/prkhunti/regintel-ai/actions/workflows/qwen.yaml)
in GitHub Actions and select **Run workflow** on `main`. You need write access
to run it, or you can use your own fork with Actions enabled. The workflow runs
`qwen2.5:1.5b-instruct` through Ollama on the runner with cloud inference
disabled. It uses no hosted API keys. Regular push CI stays offline for inference.

The run uploads the bundled sample PDF, waits for ingestion and queries the
document with local hashing embeddings and Qwen. It checks for a cited answer
or a refusal, reads back the saved query and checks the web proxy and projects page.

### Prerequisites

- Docker Desktop or Docker Engine
- Docker Compose v2 (`docker compose`)
- `make`
- enough local disk and memory for the Qwen/Ollama model

RegIntel AI runs entirely through Docker Compose; Python and Node do not need to
be installed on the host.

```bash
make env
make qwen-up
make qwen-smoke
```

`make qwen-up` starts Ollama, downloads the local Qwen model on first use, builds
the complete stack, and applies database migrations. The model is retained in a
named Docker volume for later runs.

Open:

| Service | URL |
| --- | --- |
| Web application | <http://localhost:3000> |
| API documentation | <http://localhost:8000/docs> |
| API health | <http://localhost:8000/api/v1/health> |

The smoke test uploads the bundled sample PDF, waits for asynchronous ingestion,
retrieves source evidence, calls Qwen, validates the response contract, and checks
query/response persistence. After it passes, go directly to the query page rather
than uploading the same sample again.

Stop the stack while keeping the database and downloaded model:

```bash
make qwen-down
```

Use `make down-v` only when you also want to delete local database, Redis, upload,
index, and model volumes.

## Select A Provider And Model

The web application reads `GET /api/v1/llm/models` and sends the chosen
provider/model pair with query and evaluation requests. The same selection is
available through the API:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "project_id": "{project_id}",
    "user_query": "What is the intended use of the device?",
    "top_k": 10,
    "llm": {
      "provider": "ollama",
      "model": "qwen2.5:1.5b-instruct"
    }
  }'
```

For hosted providers, put server credentials in `.env` and retain the desired
pairs in `LLM_ALLOWED_MODELS`:

```dotenv
OPENAI_API_KEY=replace-with-your-key
ANTHROPIC_API_KEY=replace-with-your-key
LLM_ALLOWED_MODELS=openai::gpt-4o-mini,anthropic::claude-sonnet-4-6,mock::mock
```

To use one trusted OpenAI-compatible service:

```dotenv
OPENAI_COMPATIBLE_BASE_URL=https://provider.example/v1
OPENAI_COMPATIBLE_API_KEY=replace-with-your-key
LLM_ALLOWED_MODELS=openai_compatible::provider-model,mock::mock
```

Requests cannot submit credentials or arbitrary base URLs.

## Upload And Query A Document

From the web application, open **Projects**, create or select an isolated
assessment workspace, then open **Documents**, upload a PDF, and wait until its
status is **Complete**. Return to the home page, select a configured model, and
ask a question. Retrieval is constrained to the selected project.

The repository includes [`data/sample_docs/test_pdf.pdf`](data/sample_docs/test_pdf.pdf)
for local testing. If `make qwen-smoke` has already passed, that sample is already
indexed and does not need to be uploaded again.

Create a project through the API and retain the returned `id`:

```bash
curl -X POST http://localhost:8000/api/v1/projects \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Example submission",
    "manufacturer": "Example Medical",
    "device_name": "Example Device",
    "selected_assessment_modules": ["software_lifecycle"]
  }'
```

Upload through the API using that project ID:

```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@data/sample_docs/test_pdf.pdf" \
  -F "title=Sample clinical document" \
  -F "document_type=other" \
  -F "version=1.0" \
  -F "project_id={project_id}"
```

Poll the returned document ID until processing completes:

```bash
curl "http://localhost:8000/api/v1/documents/{document_id}?project_id={project_id}"
```

Local inference speed depends on the host. The API allows up to 120 seconds for
a provider response, and the web proxy is configured to wait longer than that.

## Environment Variables

Copy `.env.example` to `.env` with `make env`. Compose injects internal database,
Redis, upload, and index paths for the supported Docker workflow.

| Variable | Required | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | Yes | Default provider when a request omits a selection |
| `LLM_MODEL` | Yes | Default provider-specific model ID |
| `LLM_ALLOWED_MODELS` | Yes | Comma-separated `provider::model` allowlist |
| `LLM_REQUEST_TIMEOUT_S` | No | Provider request timeout |
| `OPENAI_API_KEY` | For OpenAI | Server-side OpenAI credential |
| `ANTHROPIC_API_KEY` | For Anthropic | Server-side Anthropic credential |
| `OLLAMA_BASE_URL` | For Ollama | Trusted Ollama endpoint |
| `OPENAI_COMPATIBLE_BASE_URL` | For compatible API | Trusted compatible endpoint |
| `OPENAI_COMPATIBLE_API_KEY` | Provider-dependent | Compatible endpoint credential |
| `EMBEDDING_PROVIDER` | Yes | Independent embedding backend |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | Yes | Embedding profile; reindex after changes |
| `RERANKER_BACKEND` | No | `none`, `cross-encoder`, or `cohere` |
| `COHERE_API_KEY` | For Cohere | Server-side reranker credential |
| `DATABASE_URL` | Yes | SQLAlchemy async database URL |
| `REDIS_URL` | Yes | Redis health and runtime URL |
| `UPLOAD_DIR`, `INDEX_DIR` | Yes | PDF and BM25 index storage paths |

Never commit `.env`, API keys, credentials, private endpoints, protected health
information, private datasets, or generated outputs containing sensitive data.

## Development And Quality Checks

Use the development overlay for FastAPI reloads and Next.js hot module
replacement:

```bash
make dev
make migrate
make dev-logs
```

Worker code changes require an explicit restart:

```bash
make dev-restart-worker
```

Quality commands run in disposable API containers. Start the stack and run
`make migrate` before `make test` or `make test-integration`. The integration
test checks project pagination and document counts in a rolled-back transaction.

```bash
make test
make test-unit
make test-integration
make test-eval
make lint
make typecheck
```

The unit and evaluation paths are offline and require no hosted-provider
credentials. `make qwen-smoke` is the real-model system check. `make build`
also validates the production API, worker, and Next.js images.

Run `make help` for the complete command list.

## Repository Structure

```text
regintel-ai/
├── apps/
│   ├── api/                    # FastAPI routes, services, models, migrations
│   ├── web/                    # Next.js application
│   └── worker/                 # Celery ingestion tasks
├── data/
│   ├── gold_queries/           # small offline evaluation fixtures
│   └── sample_docs/            # bundled local test PDF
├── docs/
│   ├── architecture/           # system review and provider architecture
│   └── decisions/              # architecture decision records
├── infra/
│   ├── docker/                 # API, worker, and web images
│   ├── docker-compose.yaml     # base stack and local-LLM profile
│   └── docker-compose.dev.yaml # hot-reload overlay
├── packages/
│   ├── evals/                  # evaluation runner and metrics
│   ├── llm/                    # model catalog, factory, provider clients
│   ├── prompts/                # versioned answer templates
│   ├── retrieval/              # parsing, chunking, indexing, retrieval
│   └── schemas/                # shared typed contracts
├── scripts/                    # end-to-end smoke checks
├── tests/                      # unit, integration, and evaluation tests
├── Makefile                    # Docker-only developer commands
└── pyproject.toml              # Python dependencies and tool configuration
```

## Optional document ingestion experiments

The optional vector database starts with
`docker compose --env-file .env -f infra/docker-compose.yaml --profile ingestion up -d vector-db`.
It uses host port `5434`, separate from the application database on `5433`.
Stop it with `docker compose -f infra/docker-compose.yaml --profile ingestion stop vector-db`.

The Docker application runs independently of the research tools under
`src/document_ingestion/`. For those experiments, use an isolated Python 3.13
environment and install `python -m pip install -e ".[ingestion]"`. This extra
includes Docling, transformer models and evaluation libraries. The first run may
download model weights. Supply your own authorized inputs and replace placeholder
chunk IDs in `evals/` with IDs from your own index before scoring a dataset.
Use synthetic documents for shared examples. Keep original documents and
`data/parsed/` out of Git.

To check the optional tools with synthetic inputs, install `pytest` and
`pytest-asyncio` in that same Python 3.13 environment and run
`HF_HUB_OFFLINE=1 python -m pytest tests/document_ingestion -q`.

## Architecture Notes

- [Project structure and improvement review](docs/architecture/project-review.md)
- [Provider-neutral LLM architecture](docs/architecture/llm-providers.md)
- [Provider-neutral LLM decision](docs/decisions/0001-provider-neutral-llm.md)

## Status And Limitations

- RegIntel AI is a reference implementation, not a production deployment or a
  certified medical, clinical, or regulatory system.
- The Qwen profile validates integration with a real model; its answer quality
  and local performance are not representative of every deployment.
- The mock backend and feature-hashing embedder are deterministic test tools, not
  model-quality or semantic-retrieval baselines.
- Literal citation verification can reject unsupported model quotations and
  surface a warning rather than silently accepting them.
- Duplicate-content uploads are not yet idempotent; reuse an already indexed
  document instead of uploading the same PDF twice into one local data volume.
- Hosted-provider behavior depends on model versions, quotas, rate limits,
  endpoint location, and network conditions.
- Authentication, authorization, role-based access control, multi-tenancy,
  production hardening, and private-dataset governance are outside the current
  scope.
- Evaluation fixtures are intentionally small and must not be interpreted as
  benchmark evidence.

## Project Policies

This repository is published primarily as a portfolio and reference
implementation. External issues and pull requests are not currently accepted.

- [Contributing policy](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [MIT License](LICENSE)

## Maintainer

Maintained by [Prakash Khunti](https://github.com/prkhunti).

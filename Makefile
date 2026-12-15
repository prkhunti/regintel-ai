.PHONY: help \
        env \
        up up-build down down-v build logs logs-api logs-worker \
        qwen-up qwen-pull qwen-down qwen-logs qwen-smoke smoke \
        dev dev-build dev-down dev-logs dev-logs-api dev-logs-worker dev-restart-worker \
        migrate migrate-new db-shell redis-cli shell-api \
        test test-unit test-integration test-eval \
        lint format typecheck eval clean

ENV_FILE    := $(if $(wildcard .env),.env,.env.example)
COMPOSE     := docker compose --env-file $(ENV_FILE) -f infra/docker-compose.yaml
COMPOSE_DEV := $(COMPOSE) \
                              -f infra/docker-compose.dev.yaml
COMPOSE_QWEN := $(COMPOSE) --profile local-llm
RUN_API      := $(COMPOSE) run --no-deps --rm -T \
                            -v "$(CURDIR):/workspace" -w /workspace api
QWEN_MODEL  ?= qwen2.5:1.5b-instruct

# ── Help ─────────────────────────────────────────────────────────────────────
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-26s\033[0m %s\n", $$1, $$2}' | sort

# ── First-time setup ──────────────────────────────────────────────────────────
env: ## Copy .env.example → .env (run once, then fill in API keys)
	@if [ -f .env ]; then \
	  echo ".env already exists — skipping. Delete it first to reset."; \
	else \
	  cp .env.example .env && echo "Created .env from .env.example. Edit it before running make up-build."; \
	fi

# ── Production (baked images, no bind mounts) ─────────────────────────────────
up: ## Start all services detached (uses pre-built images)
	$(COMPOSE) up -d

up-build: ## Rebuild images then start all services
	$(COMPOSE) up -d --build --wait

down: ## Stop all services
	$(COMPOSE) down

down-v: ## Stop all services and remove volumes (destructive — wipes DB data)
	$(COMPOSE_QWEN) down -v

build: ## Build all Docker images
	$(COMPOSE) build

logs: ## Tail logs for all services
	$(COMPOSE) logs -f

logs-api: ## Tail API logs
	$(COMPOSE) logs -f api

logs-worker: ## Tail worker logs
	$(COMPOSE) logs -f worker

# ── Real local Qwen pipeline ─────────────────────────────────────────────────
qwen-pull: ## Pull the configured free/local Qwen model into Ollama
	QWEN_MODEL=$(QWEN_MODEL) $(COMPOSE_QWEN) up -d ollama
	QWEN_MODEL=$(QWEN_MODEL) $(COMPOSE_QWEN) run --rm ollama-pull

qwen-up: qwen-pull ## Build and start the complete stack with local Qwen
	LLM_PROVIDER=ollama LLM_MODEL=$(QWEN_MODEL) \
	EMBEDDING_PROVIDER=hashing EMBEDDING_MODEL=feature-hashing-v1 \
	$(COMPOSE_QWEN) up -d --build --wait db redis api worker web
	$(COMPOSE_QWEN) exec -T api alembic upgrade head

qwen-smoke: ## Upload, ingest, retrieve, and answer with the running Qwen stack
	$(COMPOSE_QWEN) exec -T -w /app api python scripts/smoke_pipeline.py --provider ollama --model $(QWEN_MODEL)

smoke: ## Exercise upload, ingestion, retrieval and persistence with the offline mock
	$(COMPOSE) exec -T -w /app api python scripts/smoke_pipeline.py --provider mock --model mock

qwen-logs: ## Tail API, worker, and Ollama logs
	$(COMPOSE_QWEN) logs -f api worker ollama

qwen-down: ## Stop the Qwen stack without deleting data or model volumes
	$(COMPOSE_QWEN) down

# ── Dev mode (bind-mounted source + hot reload) ───────────────────────────────
dev: ## Start dev stack (bind-mounted source, uvicorn --reload, next dev)
	$(COMPOSE_DEV) up -d --build

dev-build: ## Rebuild development images
	$(COMPOSE_DEV) build

dev-down: ## Stop dev stack
	$(COMPOSE_DEV) down

dev-logs: ## Tail logs for all dev services
	$(COMPOSE_DEV) logs -f

dev-logs-api: ## Tail dev API logs
	$(COMPOSE_DEV) logs -f api

dev-logs-worker: ## Tail dev worker logs
	$(COMPOSE_DEV) logs -f worker

dev-restart-worker: ## Restart worker after code changes (no hot reload in worker)
	$(COMPOSE_DEV) restart worker

# ── Database ─────────────────────────────────────────────────────────────────
migrate: ## Run database migrations (works against prod or dev stack)
	$(COMPOSE) exec -T api alembic upgrade head

migrate-new: ## Create a new migration (usage: make migrate-new MSG="add table")
	$(COMPOSE) exec api alembic revision --autogenerate -m "$(MSG)"

db-shell: ## Open a psql shell
	$(COMPOSE) exec db psql -U regintel -d regintel

redis-cli: ## Open a Redis CLI
	$(COMPOSE) exec redis redis-cli

shell-api: ## Open a shell inside the API container
	$(COMPOSE) exec api /bin/bash

# ── Testing ───────────────────────────────────────────────────────────────────
test: ## Run all tests inside the API container
	$(RUN_API) python -m pytest tests/unit/ tests/integration/ tests/eval/ -v -p no:cacheprovider

test-unit: ## Run unit tests (chunker, retrieval, confidence — no DB or API key)
	$(RUN_API) python -m pytest tests/unit/ -v -p no:cacheprovider

test-integration: ## Run integration tests
	$(RUN_API) python -m pytest tests/integration/ -v -p no:cacheprovider

test-eval: ## Run evaluation harness (BM25 quality, hybrid fusion, metrics)
	$(RUN_API) python -m pytest tests/eval/ -v --tb=short -p no:cacheprovider

# ── Code quality ─────────────────────────────────────────────────────────────
lint: ## Lint Python code with ruff
	$(RUN_API) ruff check --no-cache apps/api/app apps/api/migrations packages scripts tests

format: ## Format Python code with ruff
	$(RUN_API) ruff format --no-cache apps/api/app apps/api/migrations packages scripts tests

typecheck: ## Type-check Python code with mypy
	$(RUN_API) mypy --no-incremental --explicit-package-bases apps/api/app packages

# ── Eval ─────────────────────────────────────────────────────────────────────
eval: ## Run full evaluation suite and write results
	$(RUN_API) python -m packages.evals.runner --output docs/eval-results/latest.json

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean: ## Remove Python cache files
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete

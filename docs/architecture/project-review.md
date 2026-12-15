# Architecture review and agentic assessment roadmap

## Current architecture map (2026-09-08)

### Reusable evidence engine

- The asynchronous ingestion path persists uploads, parses PDFs with OCR
  fallback, creates section-aware chunks, embeds them, stores them in
  PostgreSQL/pgvector, and writes per-document BM25 indexes.
- Retrieval already supports dense and lexical candidates, reciprocal-rank
  fusion, optional cross-encoder reranking, grounded structured generation,
  literal quotation verification, confidence/risk scoring, and audit records.
- A second Docling-based evidence path provides canonical conversion,
  provenance-preserving token-bounded chunking, lifecycle/version handling,
  pgvector indexing, retrieval/reranking CLIs, and retrieval/RAG evaluation.
- Provider-neutral LLM adapters and version-controlled grounded-answer prompts
  can remain shared infrastructure for chat and future workflows.

### Refactoring required

- The two ingestion implementations should converge behind one Evidence Engine
  contract after project scoping is proven; replacing either one immediately
  would create unnecessary regression risk.
- Project evidence and common regulatory knowledge need explicit source scopes
  and independently controlled lifecycle/indexing policies.
- The current request handler assembles retrieval and answer generation
  directly. Assessment workflows should consume application services rather
  than reuse HTTP handlers.

### Missing platform capabilities

- Reusable assessment definitions, runs, sections, responses, evidence
  references, findings, and reviewer decisions.
- Persisted controlled workflows, starting with Software Lifecycle, plus an
  orchestrator for dependencies, retries, cancellation, and progress.
- Structural report-template mappings and deterministic DOCX rendering from
  approved responses.
- Human review screens and a three-pane project workspace.

### Implemented first step

Project workspaces now own documents and queries. Project predicates are
applied to both dense and sparse retrieval, document filters are membership
checked, and project-scoped checksum uniqueness allows the same reference file
in different submissions. See ADR 0004.

### Target shape

RegIntel remains a modular monolith: `apps/api`, `apps/worker`, and `apps/web`
host delivery concerns, while shared evidence, knowledge, assessment,
orchestration, template, findings, chat, audit, and evaluation modules hold the
domain logic. Specialist workflows share typed infrastructure but retain their
own controlled graphs and prompts.

## Assessment

The repository has a credible service split and a strong portfolio premise:
FastAPI orchestration, asynchronous ingestion, PostgreSQL/pgvector, hybrid
retrieval, structured grounded answers, audit records, and an evaluation
package. The main weakness was not the component list; it was the absence of a
repeatable real-model proof that those components work together.

The provider-neutral refactor and Qwen smoke path address that immediate gap.
The following roadmap keeps future work focused on evidence, controls, and
operational credibility rather than adding more surface area.

## Addressed in the provider refactor

- Decoupled chat and embedding providers.
- Moved reusable LLM integrations from the API service into `packages/llm`.
- Added OpenAI, Anthropic, Ollama/Qwen, trusted OpenAI-compatible, and mock
  adapters behind one contract.
- Added a server allowlist and web/API model discovery.
- Added user model selection without request-time credentials or endpoints.
- Added provider persistence and provider/model audit details.
- Added local deterministic embeddings for a completely no-paid-API smoke path.
- Added citation quotation verification before citations affect confidence.
- Added upload byte limits and safe filename normalization.
- Added a repeatable upload-to-answer smoke script.

## Priority 0: prove and protect the core pipeline

1. Run the Qwen smoke check in a clean Docker environment and retain only the
   command and pass/fail evidence, not invented performance claims.
2. Add integration tests for upload size limits, Celery failure states,
   duplicate documents, migrations, and query transaction rollback.
3. Store an embedding profile identifier with each indexed document. Reject
   queries against documents built with a different vector space and provide a
   controlled reindex operation.
4. Add MIME/PDF signature checks and malware scanning guidance to the existing
   extension, byte-limit, and filename-normalization controls.
5. Define timeouts and bounded retries separately for parsing, embeddings, and
   generation. Do not retry deterministic schema or validation failures.

## Priority 1: regulated-AI credibility

1. Complete a threat model covering prompt injection in source documents,
   cross-document data leakage, PHI handling, audit integrity, unsafe file
   parsing, provider retention, and model supply-chain risks.
2. Add authentication and role-based authorization for upload, query, audit,
   and evaluation endpoints. Record actor identity in every audit event.
3. Make provider/model/prompt/embedding/retrieval configuration immutable per
   response record so an answer can be reproduced or explained later.
4. Add document deletion and retention workflows that cover uploads, chunks,
   indexes, citations, and audit-policy requirements.
5. Add explicit prompt-injection detection and ensure retrieved instructions
   cannot override the system policy.

## Priority 2: evaluation and operations

1. Expand the gold set with versioned, license-safe fixtures covering answerable
   questions, insufficient evidence, conflicting evidence, tables, OCR, and
   adversarial document content.
2. Evaluate by provider/model and prompt version. Report uncertainty and sample
   size; do not present the small fixture set as a benchmark.
3. Add CI for unit/eval tests, lint, type checking, web builds, migration checks,
   and Compose validation. Keep the local-Qwen smoke as a manual or scheduled
   hardware-capable job.
4. Add structured traces spanning API request, Celery task, retrieval, model
   call, persistence, and audit event using a shared correlation ID.
5. Add operational dashboards for queue depth, ingestion failures, provider
   errors, invalid structured outputs, refusals, and citation rejection rates.

## Priority 3: portfolio presentation

1. Add a short recorded demo only after the smoke path is repeatable.
2. Include one architecture diagram showing trust boundaries and data flow.
3. Add an evaluation report generated from real fixtures with its commands,
   configuration, and limitations.
4. Document one incident-style failure scenario and how the audit trail supports
   investigation.
5. Keep the README concise and link to evidence-bearing documents rather than
   adding unsupported claims or synthetic metrics.

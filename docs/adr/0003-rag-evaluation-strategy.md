# ADR 0003: RegIntel RAG evaluation strategy

## Status

Accepted

## Context

RegIntel produces evidence extractions, assessor analyses and
gap-detection responses from tenant-scoped technical documentation.

Retrieval quality alone does not establish whether generated answers
are grounded, properly cited or correctly refused.

## Decision

The release gate combines:

- deterministic citation validity
- citation completeness
- expected citation recall
- response-mode compliance
- expected and forbidden phrase checks
- refusal accuracy
- tenant-isolation tests
- Ragas faithfulness
- end-to-end latency

## Judge model

The current local evaluation uses qwen3:8b through Ollama.

Using the same model family for generation and evaluation can introduce
correlated bias. Results must not be treated as a substitute for expert
human review.

## Human review

A technical-documentation assessor must review representative samples,
all low-faithfulness cases, all conflicting-evidence cases and all
proposed deficiencies.

## Re-evaluation triggers

Re-run the evaluation when changing:

- parsing
- chunking
- embeddings
- retrieval SQL
- reranking
- prompts
- answer schema
- generation model
- evaluator model
- authorization behaviouruv run pytest \
  tests/document_ingestion/test_rag_evaluation.py \
  -q
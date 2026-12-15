"""
Query + answer endpoints.

POST /query          — full pipeline: retrieve → rerank → generate answer
GET  /query/{id}     — fetch a stored query + response by ID
"""

from __future__ import annotations

import logging
import os
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from packages.llm import (
    LLMConfigurationError,
    LLMInvalidResponseError,
    LLMProviderError,
    create_llm_client,
)
from packages.retrieval.dense import DenseRetriever
from packages.retrieval.embedder import get_embedder
from packages.retrieval.hybrid import HybridConfig, HybridRetriever
from packages.retrieval.reranker import get_reranker
from packages.retrieval.sparse import BM25IndexRegistry, SparseRetriever
from packages.schemas import AnswerPayload, LLMSelection, QueryCreate, QueryRead
from packages.schemas.common import QueryType

from ..config import get_settings
from ..database import get_db
from ..models import AuditEvent, Citation, Query, Response, RetrievalRun, RetrievedChunk
from ..services.answer_service import AnswerGenerator
from ..services.confidence import ConfidenceScorer
from ..services.project_service import validate_project_documents

settings = get_settings()
router = APIRouter(prefix="/query", tags=["query"])
logger = logging.getLogger(__name__)


@router.post("", response_model=AnswerPayload, status_code=status.HTTP_200_OK)
async def ask(
    payload: QueryCreate,
    db: AsyncSession = Depends(get_db),
):
    """
    Full retrieval + answer pipeline.

    1. Embed query → hybrid retrieve → rerank
    2. Generate grounded answer with inline citations
    3. Persist query, retrieval run, response, citations, audit event
    4. Return AnswerPayload
    """
    t_start = time.perf_counter()
    await validate_project_documents(db, payload.project_id, payload.document_ids)

    # ── Resolve a safe, allowlisted model selection ───────────────────────────
    try:
        selection = settings.model_catalog.resolve(
            payload.llm.provider if payload.llm else None,
            payload.llm.model if payload.llm else None,
        )
        llm_client = create_llm_client(selection, settings.provider_settings)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ── Build retriever stack ─────────────────────────────────────────────────
    embedder = get_embedder(
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        api_key=settings.openai_api_key or None,
        batch_size=settings.embedding_batch_size,
        embedding_dim=settings.embedding_dim,
    )
    dense = DenseRetriever(embedder=embedder, embedding_dim=settings.embedding_dim)

    # BM25 index loaded from disk (best-effort; falls back to dense-only if unavailable)
    index_dir = os.getenv("INDEX_DIR", "/tmp/regintel/indexes")
    registry = BM25IndexRegistry(index_dir)
    registry.load_all()
    sparse = SparseRetriever(index=registry.index)

    hybrid = HybridRetriever(dense=dense, sparse=sparse, config=HybridConfig())
    reranker = get_reranker(backend=os.getenv("RERANKER_BACKEND", "none"))

    # ── Retrieve ──────────────────────────────────────────────────────────────
    t_ret = time.perf_counter()
    hybrid_hits = await hybrid.search(
        query=payload.user_query,
        db=db,
        top_k=40,
        document_ids=payload.document_ids,
        document_type_filter=[str(t) for t in payload.document_type_filter]
        if payload.document_type_filter
        else None,
        project_id=payload.project_id,
    )
    reranked_hits = reranker.rerank(payload.user_query, hybrid_hits, top_n=payload.top_k)
    retrieval_ms = int((time.perf_counter() - t_ret) * 1000)

    # ── Generate answer ───────────────────────────────────────────────────────
    generator = AnswerGenerator(llm_client=llm_client)
    try:
        answer = await generator.generate(query=payload.user_query, hits=reranked_hits)
    except LLMInvalidResponseError as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                f"{selection.label} returned an invalid structured response. "
                "Try another enabled model."
            ),
        ) from exc
    except LLMProviderError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"{selection.label} is currently unavailable. "
                "Check the provider configuration or choose another model."
            ),
        ) from exc
    finally:
        await llm_client.aclose()

    # ── Score confidence ──────────────────────────────────────────────────────
    confidence = ConfidenceScorer().score(answer, reranked_hits)
    logger.info(
        "Confidence: overall=%.3f top_chunk=%.3f citation=%.3f coverage=%.3f risk=%s",
        confidence.overall,
        confidence.top_chunk_score,
        confidence.citation_density,
        confidence.coverage_ratio,
        confidence.risk_level,
    )

    total_ms = int((time.perf_counter() - t_start) * 1000)

    # ── Persist ───────────────────────────────────────────────────────────────
    query_record = Query(
        id=uuid.uuid4(),
        project_id=payload.project_id,
        user_query=payload.user_query,
        query_type=str(payload.query_type),
    )
    db.add(query_record)
    await db.flush()

    retrieval_run = RetrievalRun(
        id=uuid.uuid4(),
        query_id=query_record.id,
        retriever_config={"fusion": "rrf", "reranker": os.getenv("RERANKER_BACKEND", "none")},
        top_k=payload.top_k,
        dense_hits=len([h for h in hybrid_hits if h.source == "dense"]),
        sparse_hits=len([h for h in hybrid_hits if h.source == "sparse"]),
        reranked_hits=len(reranked_hits),
        latency_ms=retrieval_ms,
    )
    db.add(retrieval_run)
    await db.flush()

    for rank, hit in enumerate(reranked_hits):
        db.add(
            RetrievedChunk(
                id=uuid.uuid4(),
                retrieval_run_id=retrieval_run.id,
                chunk_id=hit.chunk_id,
                rank=rank,
                final_score=hit.score,
            )
        )

    response_record = Response(
        id=uuid.uuid4(),
        query_id=query_record.id,
        llm_provider=answer.provider,
        model_name=answer.model_name,
        prompt_version=answer.prompt_version,
        answer_text=answer.answer_text,
        confidence_score=confidence.overall,
        refusal_reason=answer.refusal_reason,
        risk_level=str(confidence.risk_level),
        latency_ms=answer.latency_ms,
    )
    db.add(response_record)
    await db.flush()

    for cit in answer.citations:
        db.add(
            Citation(
                id=uuid.uuid4(),
                response_id=response_record.id,
                chunk_id=cit.chunk_id,
                quote=cit.quote,
                relevance_score=cit.relevance_score,
            )
        )

    db.add(
        AuditEvent(
            id=uuid.uuid4(),
            project_id=payload.project_id,
            event_type="answer_generated" if not answer.refused else "answer_refused",
            resource_type="response",
            resource_id=response_record.id,
            detail={
                "total_ms": total_ms,
                "chunks_retrieved": len(reranked_hits),
                "llm_provider": answer.provider,
                "llm_model": answer.model_name,
                "prompt_version": answer.prompt_version,
            },
        )
    )

    await db.commit()

    # ── Build response payload ────────────────────────────────────────────────
    from packages.schemas import CitationRead

    citation_reads = [
        CitationRead(
            id=uuid.uuid4(),
            chunk_id=c.chunk_id,
            document_title=c.document_title or "",
            section_title=c.section_title,
            page_start=c.page_start,
            page_end=c.page_end,
            quote=c.quote,
            relevance_score=c.relevance_score,
        )
        for c in answer.citations
    ]

    return AnswerPayload(
        query_id=query_record.id,
        response_id=response_record.id,
        query_text=payload.user_query,
        answer=answer.answer_text,
        llm=LLMSelection(provider=answer.provider, model=answer.model_name),
        confidence=confidence.overall,
        risk_level=confidence.risk_level,
        citations=citation_reads,
        evidence_snippets=[h.text[:200] for h in reranked_hits[:3]],
        warnings=(
            ["The model answer did not contain any verifiable source quotation."]
            if answer.answer_text and not answer.citations
            else []
        ),
        refused=answer.refused,
        refusal_reason=answer.refusal_reason,
        latency_ms=total_ms,
    )


@router.get("/{query_id}", response_model=QueryRead)
async def get_query(
    query_id: uuid.UUID,
    project_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    from sqlalchemy import select

    result = await db.execute(
        select(Query).where(Query.id == query_id, Query.project_id == project_id)
    )
    record = result.scalar_one_or_none()
    if not record:
        raise HTTPException(status_code=404, detail="Query not found")
    return QueryRead(
        id=record.id,
        project_id=record.project_id,
        user_query=record.user_query,
        query_type=QueryType(record.query_type),
        rewritten_query=record.rewritten_query,
        created_at=record.created_at,
    )

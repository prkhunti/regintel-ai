from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class IngestionDisposition(StrEnum):
    PROCESSED = "processed"
    CACHED = "cached"


class ArtifactPaths(BaseModel):
    docling_json: str
    markdown: str


class DocumentStatistics(BaseModel):
    page_count: int = 0
    text_item_count: int = 0
    table_count: int = 0
    picture_count: int = 0


class IngestionManifest(BaseModel):
    schema_version: Literal["1.0"] = "1.0"

    tenant_id: str
    project_id: str
    document_version: str

    document_id: str
    source_name: str
    source_suffix: str
    source_size_bytes: int
    source_sha256: str

    parser_name: Literal["docling"] = "docling"
    parser_version: str
    conversion_status: str
    conversion_duration_ms: int

    created_at: datetime
    artifacts: ArtifactPaths
    statistics: DocumentStatistics

    warnings: list[str] = Field(default_factory=list)


class IngestionResult(BaseModel):
    disposition: IngestionDisposition
    manifest: IngestionManifest


class BoundingBoxRecord(BaseModel):
    left: float
    top: float
    right: float
    bottom: float
    coordinate_origin: str | None = None


class ChunkProvenance(BaseModel):
    page_number: int
    bounding_box: BoundingBoxRecord | None = None


class DocumentChunkRecord(BaseModel):
    schema_version: Literal["1.0"] = "1.0"

    chunk_id: str
    document_id: str
    chunk_index: int

    source_name: str
    document_version: str

    text: str
    contextualized_text: str
    token_count: int

    headings: list[str] = Field(default_factory=list)
    captions: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)
    content_types: list[str] = Field(default_factory=list)
    provenance: list[ChunkProvenance] = Field(default_factory=list)


class ChunkingSummary(BaseModel):
    document_id: str
    chunk_count: int
    tokenizer_model: str
    maximum_tokens: int

    minimum_chunk_tokens: int
    maximum_chunk_tokens: int
    average_chunk_tokens: float

    output_path: str


class IndexingSummary(BaseModel):
    tenant_id: str
    project_id: str
    document_id: str

    indexed_chunk_count: int
    embedding_model: str
    embedding_dimensions: int


class RetrievalResult(BaseModel):
    chunk_id: str
    document_id: str
    document_version: str
    chunk_index: int
    source_name: str

    text: str
    contextualized_text: str

    headings: list[str] = Field(default_factory=list)
    captions: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)
    content_types: list[str] = Field(default_factory=list)
    provenance: list[ChunkProvenance] = Field(default_factory=list)

    semantic_rank: int | None = None
    lexical_rank: int | None = None
    semantic_similarity: float | None = None
    lexical_score: float | None = None
    rrf_score: float

    reranker_score: float | None = None
    original_rank: int | None = None


class RetrievalResponse(BaseModel):
    query: str
    tenant_id: str
    project_id: str

    result_count: int
    top_k: int
    candidate_limit: int

    results: list[RetrievalResult]


class RetrievalEvaluationCase(BaseModel):
    case_id: str
    query: str

    tenant_id: str
    project_id: str

    relevant_chunk_ids: list[str] = Field(default_factory=list)
    expect_no_results: bool = False

    top_k: int = 5
    candidate_limit: int = 20
    minimum_recall: float = 1.0

    tags: list[str] = Field(default_factory=list)


class RetrievalCaseResult(BaseModel):
    case_id: str
    query: str
    tags: list[str]

    retrieved_chunk_ids: list[str]
    relevant_retrieved_ids: list[str]

    hit_at_k: float | None = None
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    first_relevant_rank: int | None = None

    latency_ms: float
    passed: bool
    failure_reason: str | None = None


class RetrievalEvaluationSummary(BaseModel):
    dataset_path: str

    case_count: int
    quality_case_count: int
    security_case_count: int

    hit_rate_at_k: float
    mean_recall_at_k: float
    mean_reciprocal_rank: float
    security_pass_rate: float

    median_latency_ms: float
    p95_latency_ms: float

    passed: bool
    failed_case_ids: list[str]

    results: list[RetrievalCaseResult]

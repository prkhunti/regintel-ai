from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from .common import RiskLevel
from .llm import LLMSelection


class CitationRead(BaseModel):
    id: UUID
    chunk_id: UUID
    document_title: str
    section_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    quote: str
    relevance_score: float

    model_config = {"from_attributes": True}


class ResponseCreate(BaseModel):
    model_config = {"protected_namespaces": ()}

    query_id: UUID
    llm_provider: str
    model_name: str
    prompt_version: str
    answer_text: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    refusal_reason: str | None = None
    uncited_claim_count: int = 0
    pii_detected: bool = False
    risk_level: RiskLevel = RiskLevel.LOW
    latency_ms: int | None = None


class ResponseRead(ResponseCreate):
    model_config = {"from_attributes": True, "protected_namespaces": ()}

    id: UUID
    citations: list[CitationRead] = Field(default_factory=list)
    created_at: datetime


class AnswerPayload(BaseModel):
    """Full response returned to the client — the primary API output shape."""

    query_id: UUID
    response_id: UUID
    query_text: str
    answer: str
    llm: LLMSelection
    confidence: float
    risk_level: RiskLevel
    citations: list[CitationRead]
    evidence_snippets: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    latency_ms: int | None = None

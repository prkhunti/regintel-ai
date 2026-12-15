from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AnswerMode(StrEnum):
    EVIDENCE_EXTRACTION = "evidence_extraction"
    ASSESSMENT = "assessment"
    GAP_DETECTION = "gap_detection"


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"


class ClaimKind(StrEnum):
    EVIDENCE = "evidence"
    ASSESSMENT = "assessment"
    GAP = "gap"


class ModelAnswerClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        description="One factual statement, assessment or identified gap.",
    )
    kind: ClaimKind
    source_ids: list[str] = Field(
        default_factory=list,
        description="Source identifiers supporting this claim.",
    )


class ModelAnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: AnswerStatus
    claims: list[ModelAnswerClaim] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflict_explanation: str | None = None


class EvidenceSource(BaseModel):
    source_id: str
    chunk_id: str
    document_id: str | None = None
    document_name: str | None = None
    headings: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    text: str
    truncated: bool = False


class GroundedContext(BaseModel):
    sources: list[EvidenceSource]
    rendered_context: str
    character_count: int


class AnswerCitation(BaseModel):
    source_id: str
    chunk_id: str
    document_id: str | None = None
    document_name: str | None = None
    headings: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)


class GroundedAnswer(BaseModel):
    question: str
    mode: AnswerMode
    status: AnswerStatus
    claims: list[ModelAnswerClaim]
    citations: list[AnswerCitation]
    missing_information: list[str] = Field(default_factory=list)
    conflict_explanation: str | None = None
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

from document_ingestion.answer_generator import (
    GroundedAnswerGenerator,
)
from document_ingestion.answer_model import (
    OllamaStructuredAnswerModel,
)
from document_ingestion.answer_models import AnswerMode
from document_ingestion.converter import (
    DocumentIngestionError,
)
from document_ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingError,
    LocalEmbeddingService,
)
from document_ingestion.rag_service import RegIntelRagService
from document_ingestion.retrieval_store import (
    HybridSearchStoreError,
    PgVectorHybridSearchStore,
)
from document_ingestion.retriever import (
    DEFAULT_TOP_K,
    HybridRetriever,
    RetrievalError,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Answer questions about indexed regulatory documents "
            "using grounded retrieval-augmented generation."
        )
    )

    parser.add_argument(
        "--question",
        required=True,
    )
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in AnswerMode],
        default=AnswerMode.ASSESSMENT.value,
    )
    parser.add_argument(
        "--tenant-id",
        required=True,
    )
    parser.add_argument(
        "--project-id",
        required=True,
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )
    parser.add_argument(
        "--model",
        default="qwen3:8b",
    )
    parser.add_argument(
        "--database-url",
        default=os.getenv("DATABASE_URL"),
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv(
            "EMBEDDING_MODEL",
            DEFAULT_EMBEDDING_MODEL,
        ),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)

    if not arguments.database_url:
        parser.error(
            "DATABASE_URL or --database-url is required."
        )

    try:
        embedding_service = LocalEmbeddingService(
            model_name=arguments.embedding_model
        )

        search_store = PgVectorHybridSearchStore(
            arguments.database_url
        )

        retriever = HybridRetriever(
            embedding_service=embedding_service,
            search_store=search_store,
        )

        answer_model = OllamaStructuredAnswerModel(
            model_name=arguments.model,
        )

        answer_generator = GroundedAnswerGenerator(
            model=answer_model,
        )

        service = RegIntelRagService(
            retriever=retriever,
            answer_generator=answer_generator,
        )

        answer = service.ask(
            question=arguments.question,
            mode=AnswerMode(arguments.mode),
            tenant_id=arguments.tenant_id,
            project_id=arguments.project_id,
            top_k=arguments.top_k,
        )
    except (
        DocumentIngestionError,
        EmbeddingError,
        HybridSearchStoreError,
        RetrievalError,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        parser.exit(1, f"RAG failed: {error}\n")

    print(answer.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

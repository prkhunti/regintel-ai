import argparse
import os
from typing import Sequence

from document_ingestion.converter import (
    DocumentIngestionError,
)
from document_ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingError,
    LocalEmbeddingService,
)
from document_ingestion.retrieval_store import (
    HybridSearchStoreError,
    PgVectorHybridSearchStore,
)
from document_ingestion.retriever import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_TOP_K,
    HybridRetriever,
    RetrievalError,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Search indexed regulatory documents "
            "using hybrid retrieval."
        )
    )

    parser.add_argument(
        "--query",
        required=True,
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
        "--candidate-limit",
        type=int,
        default=DEFAULT_CANDIDATE_LIMIT,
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
            "DATABASE_URL or --database-url "
            "is required."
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

        response = retriever.retrieve(
            arguments.query,
            tenant_id=arguments.tenant_id,
            project_id=arguments.project_id,
            top_k=arguments.top_k,
            candidate_limit=(
                arguments.candidate_limit
            ),
        )
    except (
        DocumentIngestionError,
        EmbeddingError,
        HybridSearchStoreError,
        RetrievalError,
        OSError,
        ValueError,
    ) as error:
        parser.exit(1, f"Retrieval failed: {error}\n")

    print(response.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
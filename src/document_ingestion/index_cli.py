from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from document_ingestion.chunk_loader import ChunkLoadingError
from document_ingestion.converter import DocumentIngestionError
from document_ingestion.embeddings import EmbeddingError
from document_ingestion.indexer import create_default_indexer
from document_ingestion.vector_store import VectorStoreError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Embed and index Docling chunks in PostgreSQL/pgvector.")
    )

    parser.add_argument(
        "chunks",
        type=Path,
        help="Path to chunks.jsonl.",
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
        "--database-url",
        default=os.getenv("DATABASE_URL"),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)

    if not arguments.database_url:
        parser.error("DATABASE_URL or --database-url is required.")

    try:
        indexer = create_default_indexer(arguments.database_url)

        summary = indexer.index_file(
            arguments.chunks,
            tenant_id=arguments.tenant_id,
            project_id=arguments.project_id,
        )
    except (
        ChunkLoadingError,
        DocumentIngestionError,
        EmbeddingError,
        VectorStoreError,
        OSError,
        ValueError,
    ) as error:
        parser.exit(1, f"Indexing failed: {error}\n")

    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

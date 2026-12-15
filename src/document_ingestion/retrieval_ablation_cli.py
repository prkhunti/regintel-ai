import argparse
import os
from pathlib import Path
from typing import Sequence

from document_ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingError,
    LocalEmbeddingService,
)
from document_ingestion.retrieval_ablation import (
    run_retrieval_ablation,
)
from document_ingestion.retrieval_dataset import (
    RetrievalDatasetError,
)
from document_ingestion.retrieval_modes_store import (
    PgVectorMultiModeSearchStore,
)
from document_ingestion.retrieval_store import (
    HybridSearchStoreError,
)
from document_ingestion.retriever import (
    HybridRetriever,
    RetrievalError,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare semantic, lexical and "
            "hybrid retrieval."
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "evals/retrieval/golden.jsonl"
        ),
    )
    parser.add_argument(
        "--report-directory",
        type=Path,
        default=Path(
            "reports/retrieval-ablation"
        ),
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

        search_store = (
            PgVectorMultiModeSearchStore(
                arguments.database_url
            )
        )

        retriever = HybridRetriever(
            embedding_service=embedding_service,
            search_store=search_store,
        )

        report = run_retrieval_ablation(
            dataset_path=arguments.dataset,
            retriever=retriever,
            report_directory=(
                arguments.report_directory
            ),
        )
    except (
        RetrievalDatasetError,
        RetrievalError,
        EmbeddingError,
        HybridSearchStoreError,
        RuntimeError,
        OSError,
        ValueError,
    ) as error:
        parser.exit(
            1,
            f"Ablation failed: {error}\n",
        )

    print(report.model_dump_json(indent=2))

    return (
        0
        if report.all_security_checks_passed
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
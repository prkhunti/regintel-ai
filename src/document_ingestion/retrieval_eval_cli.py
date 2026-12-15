import argparse
import os
from pathlib import Path
from typing import Sequence

from document_ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingError,
    LocalEmbeddingService,
)
from document_ingestion.retrieval_dataset import (
    RetrievalDatasetError,
)
from document_ingestion.retrieval_evaluation import (
    run_retrieval_evaluation,
)
from document_ingestion.retrieval_store import (
    HybridSearchStoreError,
    PgVectorHybridSearchStore,
)
from document_ingestion.retriever import (
    HybridRetriever,
    RetrievalError,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate hybrid retrieval quality "
            "and tenant isolation."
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
        "--report",
        type=Path,
        default=Path(
            "reports/retrieval-evaluation.json"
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
    parser.add_argument(
        "--minimum-hit-rate",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--minimum-mean-recall",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--minimum-mrr",
        type=float,
        default=0.70,
    )
    parser.add_argument(
        "--minimum-security-pass-rate",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--maximum-p95-latency-ms",
        type=float,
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

        summary = run_retrieval_evaluation(
            dataset_path=arguments.dataset,
            retriever=retriever,
            report_path=arguments.report,
            minimum_hit_rate=(
                arguments.minimum_hit_rate
            ),
            minimum_mean_recall=(
                arguments.minimum_mean_recall
            ),
            minimum_mrr=arguments.minimum_mrr,
            minimum_security_pass_rate=(
                arguments
                .minimum_security_pass_rate
            ),
            maximum_p95_latency_ms=(
                arguments
                .maximum_p95_latency_ms
            ),
        )
    except (
        RetrievalDatasetError,
        RetrievalError,
        EmbeddingError,
        HybridSearchStoreError,
        OSError,
        ValueError,
    ) as error:
        parser.exit(
            1,
            f"Evaluation failed: {error}\n",
        )

    print(summary.model_dump_json(indent=2))

    return 0 if summary.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
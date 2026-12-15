from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from document_ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingError,
    LocalEmbeddingService,
)
from document_ingestion.reranked_retriever import (
    RerankedHybridRetriever,
)
from document_ingestion.reranker import (
    DEFAULT_RERANKER_MODEL,
    LocalCrossEncoderReranker,
    SentenceTransformerCrossEncoderScorer,
)
from document_ingestion.reranking_ablation import (
    AblationConfiguration,
    RerankingAblationRunner,
    TimedPairScorer,
    load_ablation_cases,
    write_ablation_report,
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
            "Compare hybrid retrieval with cross-encoder reranking."
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/retrieval/golden.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/retrieval-ablation/reranking.json"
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
        "--reranker-model",
        default=os.getenv(
            "RERANKER_MODEL",
            DEFAULT_RERANKER_MODEL,
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--rerank-candidate-count",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=80,
    )
    parser.add_argument(
        "--minimum-mrr-gain",
        type=float,
        default=0.03,
    )
    parser.add_argument(
        "--maximum-p95-latency-increase-ms",
        type=float,
        default=500.0,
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
        search_store = PgVectorMultiModeSearchStore(
            arguments.database_url
        )
        hybrid_retriever = HybridRetriever(
            embedding_service=embedding_service,
            search_store=search_store,
        )

        cross_encoder = SentenceTransformerCrossEncoderScorer(
            model_name=arguments.reranker_model,
            batch_size=16,
            max_length=512,
        )
        timed_scorer = TimedPairScorer(cross_encoder)
        reranker = LocalCrossEncoderReranker(
            scorer=timed_scorer
        )
        reranked_retriever = RerankedHybridRetriever(
            base_retriever=hybrid_retriever,
            reranker=reranker,
        )

        cases = load_ablation_cases(arguments.dataset)
        configuration = AblationConfiguration(
            top_k=arguments.top_k,
            rerank_candidate_count=(
                arguments.rerank_candidate_count
            ),
            retrieval_candidate_limit=(
                arguments.candidate_limit
            ),
            minimum_mrr_gain=arguments.minimum_mrr_gain,
            maximum_p95_latency_increase_ms=(
                arguments.maximum_p95_latency_increase_ms
            ),
        )
        runner = RerankingAblationRunner(
            hybrid_retriever=hybrid_retriever,
            reranked_retriever=reranked_retriever,
            timed_reranker_scorer=timed_scorer,
            configuration=configuration,
        )

        report = runner.run(cases)
        write_ablation_report(report, arguments.output)
    except (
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

    return 0 if report.decision.accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())

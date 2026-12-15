from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from openai import OpenAIError

from document_ingestion.answer_generator import (
    GroundedAnswerGenerator,
)
from document_ingestion.answer_model import (
    OllamaStructuredAnswerModel,
)
from document_ingestion.converter import (
    DocumentIngestionError,
)
from document_ingestion.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingError,
    LocalEmbeddingService,
)
from document_ingestion.rag_evaluation import (
    RagEvaluationRunner,
    RagEvaluationThresholds,
    load_rag_evaluation_cases,
    write_rag_evaluation_report,
)
from document_ingestion.ragas_faithfulness import (
    RagasFaithfulnessScorer,
)
from document_ingestion.retrieval_store import (
    HybridSearchStoreError,
    PgVectorHybridSearchStore,
)
from document_ingestion.retriever import (
    DEFAULT_TOP_K,
    HybridRetriever,
    RetrievalError,
)

DEFAULT_ANSWER_MODEL = "qwen3:8b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate grounded RAG quality, safety and latency."
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/rag/golden.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/rag/evaluation.json"),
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
        "--answer-model",
        default=os.getenv(
            "ANSWER_MODEL",
            DEFAULT_ANSWER_MODEL,
        ),
    )
    parser.add_argument(
        "--evaluator-model",
        default=os.getenv(
            "EVALUATOR_MODEL",
            DEFAULT_ANSWER_MODEL,
        ),
    )
    parser.add_argument(
        "--ollama-base-url",
        default=os.getenv(
            "OLLAMA_BASE_URL",
            DEFAULT_OLLAMA_BASE_URL,
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )
    parser.add_argument(
        "--minimum-faithfulness",
        type=float,
        default=0.85,
    )
    parser.add_argument(
        "--maximum-p95-latency-ms",
        type=float,
        default=30_000.0,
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
            model_name=arguments.answer_model,
        )
        answer_generator = GroundedAnswerGenerator(
            model=answer_model,
        )
        faithfulness_scorer = RagasFaithfulnessScorer(
            model_name=arguments.evaluator_model,
            base_url=arguments.ollama_base_url,
        )
        thresholds = RagEvaluationThresholds(
            minimum_faithfulness=(
                arguments.minimum_faithfulness
            ),
            maximum_p95_latency_ms=(
                arguments.maximum_p95_latency_ms
            ),
        )

        cases = load_rag_evaluation_cases(
            arguments.dataset
        )
        runner = RagEvaluationRunner(
            retriever=retriever,
            answer_generator=answer_generator,
            faithfulness_scorer=faithfulness_scorer,
            thresholds=thresholds,
            top_k=arguments.top_k,
        )
        report = runner.run(cases)
        write_rag_evaluation_report(
            report,
            arguments.output,
        )
    except (
        DocumentIngestionError,
        EmbeddingError,
        HybridSearchStoreError,
        RetrievalError,
        OpenAIError,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        parser.exit(
            1,
            f"RAG evaluation failed: {error}\n",
        )

    print(report.model_dump_json(indent=2))
    return 0 if report.accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())

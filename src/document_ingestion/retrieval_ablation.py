from pathlib import Path
from typing import Any

from pydantic import BaseModel

from document_ingestion.manifest import (
    atomic_write_text,
)
from document_ingestion.models import (
    RetrievalEvaluationSummary,
)
from document_ingestion.retrieval_evaluation import (
    run_retrieval_evaluation,
)
from document_ingestion.retriever import (
    RetrievalMode,
)


class ModeComparison(BaseModel):
    mode: RetrievalMode
    hit_rate_at_k: float
    mean_recall_at_k: float
    mean_reciprocal_rank: float
    security_pass_rate: float
    median_latency_ms: float
    p95_latency_ms: float


class RetrievalAblationReport(BaseModel):
    dataset_path: str
    recommended_mode: RetrievalMode

    hybrid_recall_delta_vs_semantic: float
    hybrid_recall_delta_vs_lexical: float
    hybrid_mrr_delta_vs_semantic: float
    hybrid_mrr_delta_vs_lexical: float

    all_security_checks_passed: bool

    comparisons: list[ModeComparison]
    summaries: dict[
        str,
        RetrievalEvaluationSummary,
    ]


class ModeBoundRetriever:
    def __init__(
        self,
        *,
        retriever: Any,
        mode: RetrievalMode,
    ) -> None:
        self.retriever = retriever
        self.mode = mode

    def retrieve(
        self,
        query: str,
        **arguments: Any,
    ):
        return self.retriever.retrieve(
            query,
            mode=self.mode,
            **arguments,
        )


def quality_order(
    comparison: ModeComparison,
) -> tuple[float, float, float]:
    return (
        comparison.mean_recall_at_k,
        comparison.mean_reciprocal_rank,
        comparison.hit_rate_at_k,
    )


def run_retrieval_ablation(
    *,
    dataset_path: Path,
    retriever: Any,
    report_directory: Path,
) -> RetrievalAblationReport:
    report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    summaries: dict[
        str,
        RetrievalEvaluationSummary,
    ] = {}

    comparisons: list[ModeComparison] = []

    for mode in RetrievalMode:
        bound_retriever = ModeBoundRetriever(
            retriever=retriever,
            mode=mode,
        )

        mode_report_path = (
            report_directory
            / f"{mode.value}.json"
        )

        summary = run_retrieval_evaluation(
            dataset_path=dataset_path,
            retriever=bound_retriever,
            report_path=mode_report_path,
            minimum_hit_rate=0.0,
            minimum_mean_recall=0.0,
            minimum_mrr=0.0,
            minimum_security_pass_rate=1.0,
        )

        summaries[mode.value] = summary

        comparisons.append(
            ModeComparison(
                mode=mode,
                hit_rate_at_k=(
                    summary.hit_rate_at_k
                ),
                mean_recall_at_k=(
                    summary.mean_recall_at_k
                ),
                mean_reciprocal_rank=(
                    summary
                    .mean_reciprocal_rank
                ),
                security_pass_rate=(
                    summary.security_pass_rate
                ),
                median_latency_ms=(
                    summary.median_latency_ms
                ),
                p95_latency_ms=(
                    summary.p95_latency_ms
                ),
            )
        )

    comparison_by_mode = {
        comparison.mode: comparison
        for comparison in comparisons
    }

    semantic = comparison_by_mode[
        RetrievalMode.SEMANTIC
    ]
    lexical = comparison_by_mode[
        RetrievalMode.LEXICAL
    ]
    hybrid = comparison_by_mode[
        RetrievalMode.HYBRID
    ]

    recommended = max(
        comparisons,
        key=quality_order,
    ).mode

    all_security_checks_passed = all(
        comparison.security_pass_rate == 1.0
        for comparison in comparisons
    )

    report = RetrievalAblationReport(
        dataset_path=str(dataset_path),
        recommended_mode=recommended,
        hybrid_recall_delta_vs_semantic=round(
            hybrid.mean_recall_at_k
            - semantic.mean_recall_at_k,
            4,
        ),
        hybrid_recall_delta_vs_lexical=round(
            hybrid.mean_recall_at_k
            - lexical.mean_recall_at_k,
            4,
        ),
        hybrid_mrr_delta_vs_semantic=round(
            hybrid.mean_reciprocal_rank
            - semantic.mean_reciprocal_rank,
            4,
        ),
        hybrid_mrr_delta_vs_lexical=round(
            hybrid.mean_reciprocal_rank
            - lexical.mean_reciprocal_rank,
            4,
        ),
        all_security_checks_passed=(
            all_security_checks_passed
        ),
        comparisons=comparisons,
        summaries=summaries,
    )

    atomic_write_text(
        report_directory / "ablation.json",
        report.model_dump_json(indent=2),
    )

    return report
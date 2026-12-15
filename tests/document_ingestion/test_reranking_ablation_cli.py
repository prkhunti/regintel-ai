from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import document_ingestion.reranking_ablation_cli as ablation_cli


class FakeReport:
    decision = SimpleNamespace(accepted=True)

    def model_dump_json(self, *, indent: int) -> str:
        assert indent == 2
        return '{"accepted": true}'


class FakeRunner:
    def __init__(self, **arguments: Any) -> None:
        self.arguments = arguments

    def run(self, cases: list[str]) -> FakeReport:
        assert cases == ["case"]
        return FakeReport()


def test_runs_reranking_ablation_from_cli_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database_urls: list[str] = []
    configurations: list[dict[str, Any]] = []
    outputs: list[Path] = []

    monkeypatch.setattr(
        ablation_cli,
        "LocalEmbeddingService",
        lambda **_: "embedding-service",
    )
    monkeypatch.setattr(
        ablation_cli,
        "PgVectorMultiModeSearchStore",
        lambda database_url: database_urls.append(database_url) or "search-store",
    )
    monkeypatch.setattr(
        ablation_cli,
        "HybridRetriever",
        lambda **_: "hybrid-retriever",
    )
    monkeypatch.setattr(
        ablation_cli,
        "SentenceTransformerCrossEncoderScorer",
        lambda **_: "cross-encoder",
    )
    monkeypatch.setattr(
        ablation_cli,
        "TimedPairScorer",
        lambda _: "timed-scorer",
    )
    monkeypatch.setattr(
        ablation_cli,
        "LocalCrossEncoderReranker",
        lambda **_: "reranker",
    )
    monkeypatch.setattr(
        ablation_cli,
        "RerankedHybridRetriever",
        lambda **_: "reranked-retriever",
    )
    monkeypatch.setattr(
        ablation_cli,
        "load_ablation_cases",
        lambda _: ["case"],
    )
    monkeypatch.setattr(
        ablation_cli,
        "AblationConfiguration",
        lambda **arguments: configurations.append(arguments) or arguments,
    )
    monkeypatch.setattr(
        ablation_cli,
        "RerankingAblationRunner",
        FakeRunner,
    )
    monkeypatch.setattr(
        ablation_cli,
        "write_ablation_report",
        lambda _report, output: outputs.append(output),
    )

    exit_code = ablation_cli.main(
        [
            "--dataset",
            "evals/retrieval/golden.jsonl",
            "--output",
            "reports/retrieval-ablation/reranking.json",
            "--top-k",
            "5",
            "--rerank-candidate-count",
            "20",
            "--candidate-limit",
            "80",
            "--minimum-mrr-gain",
            "0.03",
            "--maximum-p95-latency-increase-ms",
            "500",
            "--database-url",
            "postgresql://regintel:password@localhost:5433/regintel",
        ]
    )

    assert exit_code == 0
    assert database_urls == [
        "postgresql://regintel:password@localhost:5433/regintel"
    ]
    assert configurations == [
        {
            "top_k": 5,
            "rerank_candidate_count": 20,
            "retrieval_candidate_limit": 80,
            "minimum_mrr_gain": 0.03,
            "maximum_p95_latency_increase_ms": 500.0,
        }
    ]
    assert outputs == [
        Path("reports/retrieval-ablation/reranking.json")
    ]
    assert capsys.readouterr().out == '{"accepted": true}\n'

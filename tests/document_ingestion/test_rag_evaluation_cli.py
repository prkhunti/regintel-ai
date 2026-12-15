from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import document_ingestion.rag_evaluation_cli as evaluation_cli


class FakeReport:
    accepted = True

    def model_dump_json(self, *, indent: int) -> str:
        assert indent == 2
        return '{"accepted": true}'


class FakeRunner:
    init_arguments: dict[str, Any] = {}

    def __init__(self, **arguments: Any) -> None:
        type(self).init_arguments = arguments

    def run(self, cases: list[str]) -> FakeReport:
        assert cases == ["case"]
        return FakeReport()


def test_runs_rag_evaluation_from_cli_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    constructed: dict[str, Any] = {}
    outputs: list[Path] = []

    monkeypatch.setattr(
        evaluation_cli,
        "LocalEmbeddingService",
        lambda **arguments: constructed.setdefault(
            "embedding_service",
            arguments,
        ),
    )
    monkeypatch.setattr(
        evaluation_cli,
        "PgVectorHybridSearchStore",
        lambda database_url: constructed.setdefault(
            "search_store",
            database_url,
        ),
    )
    monkeypatch.setattr(
        evaluation_cli,
        "HybridRetriever",
        lambda **arguments: constructed.setdefault(
            "retriever",
            arguments,
        ),
    )
    monkeypatch.setattr(
        evaluation_cli,
        "OllamaStructuredAnswerModel",
        lambda **arguments: constructed.setdefault(
            "answer_model",
            arguments,
        ),
    )
    monkeypatch.setattr(
        evaluation_cli,
        "GroundedAnswerGenerator",
        lambda **arguments: constructed.setdefault(
            "answer_generator",
            arguments,
        ),
    )
    monkeypatch.setattr(
        evaluation_cli,
        "RagasFaithfulnessScorer",
        lambda **arguments: constructed.setdefault(
            "faithfulness_scorer",
            arguments,
        ),
    )
    monkeypatch.setattr(
        evaluation_cli,
        "load_rag_evaluation_cases",
        lambda _: ["case"],
    )
    monkeypatch.setattr(
        evaluation_cli,
        "RagEvaluationRunner",
        FakeRunner,
    )
    monkeypatch.setattr(
        evaluation_cli,
        "write_rag_evaluation_report",
        lambda _report, output: outputs.append(output),
    )

    exit_code = evaluation_cli.main(
        [
            "--dataset",
            "evals/rag/golden.jsonl",
            "--output",
            "reports/rag/evaluation.json",
            "--database-url",
            "postgresql://database",
            "--embedding-model",
            "embedding-model",
            "--answer-model",
            "answer-model",
            "--evaluator-model",
            "evaluator-model",
            "--ollama-base-url",
            "http://ollama:11434",
            "--top-k",
            "7",
            "--minimum-faithfulness",
            "0.9",
            "--maximum-p95-latency-ms",
            "20000",
        ]
    )

    assert exit_code == 0
    assert constructed["embedding_service"] == {
        "model_name": "embedding-model"
    }
    assert constructed["search_store"] == (
        "postgresql://database"
    )
    assert constructed["answer_model"] == {
        "model_name": "answer-model"
    }
    assert constructed["faithfulness_scorer"] == {
        "model_name": "evaluator-model",
        "base_url": "http://ollama:11434",
    }
    assert FakeRunner.init_arguments["top_k"] == 7
    thresholds = FakeRunner.init_arguments["thresholds"]
    assert thresholds.minimum_faithfulness == 0.9
    assert thresholds.maximum_p95_latency_ms == 20_000.0
    assert outputs == [
        Path("reports/rag/evaluation.json")
    ]
    assert capsys.readouterr().out == (
        '{"accepted": true}\n'
    )


def test_requires_database_url(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        evaluation_cli.main([])

    assert exit_info.value.code == 2
    assert "DATABASE_URL or --database-url is required" in (
        capsys.readouterr().err
    )

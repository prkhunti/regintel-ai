from __future__ import annotations

from typing import Any

import pytest

import document_ingestion.rag_cli as rag_cli
from document_ingestion.answer_models import AnswerMode


class FakeAnswer:
    def model_dump_json(self, *, indent: int) -> str:
        assert indent == 2
        return '{"status": "answered"}'


class FakeRagService:
    init_arguments: dict[str, Any] = {}
    ask_arguments: dict[str, Any] = {}

    def __init__(self, **arguments: Any) -> None:
        type(self).init_arguments = arguments

    def ask(self, **arguments: Any) -> FakeAnswer:
        type(self).ask_arguments = arguments
        return FakeAnswer()


def test_runs_grounded_rag_from_cli_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    constructed: dict[str, Any] = {}

    monkeypatch.setattr(
        rag_cli,
        "LocalEmbeddingService",
        lambda **arguments: constructed.setdefault(
            "embedding_service",
            arguments,
        ),
    )
    monkeypatch.setattr(
        rag_cli,
        "PgVectorHybridSearchStore",
        lambda database_url: constructed.setdefault(
            "search_store",
            database_url,
        ),
    )
    monkeypatch.setattr(
        rag_cli,
        "HybridRetriever",
        lambda **arguments: constructed.setdefault(
            "retriever",
            arguments,
        ),
    )
    monkeypatch.setattr(
        rag_cli,
        "OllamaStructuredAnswerModel",
        lambda **arguments: constructed.setdefault(
            "answer_model",
            arguments,
        ),
    )
    monkeypatch.setattr(
        rag_cli,
        "GroundedAnswerGenerator",
        lambda **arguments: constructed.setdefault(
            "answer_generator",
            arguments,
        ),
    )
    monkeypatch.setattr(
        rag_cli,
        "RegIntelRagService",
        FakeRagService,
    )

    exit_code = rag_cli.main(
        [
            "--question",
            "How are residual risks communicated?",
            "--mode",
            "evidence_extraction",
            "--tenant-id",
            "tenant-a",
            "--project-id",
            "project-a",
            "--top-k",
            "7",
            "--model",
            "qwen3:8b",
            "--database-url",
            "postgresql://database",
            "--embedding-model",
            "embedding-model",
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
        "model_name": "qwen3:8b"
    }
    assert FakeRagService.ask_arguments == {
        "question": "How are residual risks communicated?",
        "mode": AnswerMode.EVIDENCE_EXTRACTION,
        "tenant_id": "tenant-a",
        "project_id": "project-a",
        "top_k": 7,
    }
    assert capsys.readouterr().out == (
        '{"status": "answered"}\n'
    )


def test_requires_database_url(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        rag_cli.main(
            [
                "--question",
                "What evidence is available?",
                "--tenant-id",
                "tenant-a",
                "--project-id",
                "project-a",
            ]
        )

    assert exit_info.value.code == 2
    assert "DATABASE_URL or --database-url is required" in (
        capsys.readouterr().err
    )

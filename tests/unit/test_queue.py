"""Queue dispatch failures must reach the upload client."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException

from apps.api.app.routers import documents


def test_enqueue_failure_reports_saved_id_without_broker_details() -> None:
    document_id = str(uuid4())
    with (
        patch.object(documents._queue, "send_task", side_effect=ConnectionError("internal detail")),
        pytest.raises(HTTPException) as error,
    ):
        documents._enqueue_ingestion(document_id)
    assert error.value.status_code == 503
    assert document_id in error.value.detail
    assert "internal detail" not in error.value.detail


def test_duplicate_delivery_preserves_completed_document(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "apps/worker"))
    from tasks.ingestion import ingest_document

    document_id = uuid4()
    session = Mock()
    session.get.return_value = SimpleNamespace(status="complete")
    database = SimpleNamespace(get_db=lambda: nullcontext(session))
    with patch.dict("sys.modules", {"database": database}):
        result = ingest_document.run(str(document_id))
    assert result == {"document_id": str(document_id), "skipped": True}
    assert session.get.call_args.kwargs["with_for_update"] is True
    session.flush.assert_not_called()

#!/usr/bin/env python3
"""Exercise upload, asynchronous ingestion, retrieval, and answer generation."""

from __future__ import annotations

import argparse
import json
import mimetypes
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


def _request_json(
    method: str,
    url: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> Any:
    request = urllib.request.Request(
        url,
        data=body,
        headers=headers or {},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {url} failed with HTTP {exc.code}: {detail}") from exc


def _post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> Any:
    return _request_json(
        "POST",
        url,
        body=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )


def _upload_pdf(url: str, pdf_path: Path, project_id: str) -> dict[str, Any]:
    boundary = f"----regintel-{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode(),
                b"\r\n",
            ]
        )

    add_field("title", "RegIntel pipeline smoke document")
    add_field("document_type", "other")
    add_field("version", "1.0")
    add_field("project_id", project_id)
    content_type = mimetypes.guess_type(pdf_path.name)[0] or "application/pdf"
    parts.extend(
        [
            f"--{boundary}\r\n".encode(),
            (
                f'Content-Disposition: form-data; name="file"; filename="{pdf_path.name}"\r\n'
            ).encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            pdf_path.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    payload = _request_json(
        "POST",
        url,
        body=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=60.0,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("Upload response was not a JSON object")
    return payload


def _wait_for_api(api_url: str, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    last_error = "not started"
    while time.monotonic() < deadline:
        try:
            health = _request_json("GET", f"{api_url}/health", timeout=5.0)
            if health.get("components", {}).get("database", {}).get("status") == "ok":
                return
            last_error = json.dumps(health)
        except Exception as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"API did not become ready: {last_error}")


def _get_or_ingest_document(
    api_url: str,
    pdf_path: Path,
    timeout_s: int,
    project_id: str,
) -> str:
    documents = _request_json("GET", f"{api_url}/documents?project_id={project_id}&limit=100")
    complete = [document for document in documents if document.get("status") == "complete"]
    if complete:
        return str(complete[0]["id"])

    uploaded = _upload_pdf(f"{api_url}/documents/upload", pdf_path, project_id)
    document_id = str(uploaded["id"])
    deadline = time.monotonic() + timeout_s
    status = "pending"
    while time.monotonic() < deadline:
        document = _request_json(
            "GET", f"{api_url}/documents/{document_id}?project_id={project_id}"
        )
        status = document.get("status")
        if status == "complete":
            if int(document.get("chunk_count", 0)) < 1:
                raise RuntimeError("Ingestion completed without producing chunks")
            return document_id
        if status == "failed":
            raise RuntimeError(f"Document {document_id} failed ingestion. Check the worker logs.")
        time.sleep(2)
    raise TimeoutError(f"Document {document_id} timed out in state {status}. Check the worker logs.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://localhost:8000/api/v1")
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model", default="qwen2.5:1.5b-instruct")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("data/sample_docs/test_pdf.pdf"),
    )
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    if not args.pdf.is_file():
        raise FileNotFoundError(args.pdf)

    api_url = args.api_url.rstrip("/")
    _wait_for_api(api_url, args.timeout)
    project = _post_json(
        f"{api_url}/projects",
        {
            "name": f"Pipeline smoke {uuid.uuid4().hex[:8]}",
            "manufacturer": "Synthetic test manufacturer",
            "device_name": "Synthetic test device",
            "selected_assessment_modules": ["software_lifecycle"],
        },
    )
    project_id = str(project["id"])
    document_id = _get_or_ingest_document(api_url, args.pdf, args.timeout, project_id)
    result = _post_json(
        f"{api_url}/query",
        {
            "project_id": project_id,
            "user_query": "What information is stated in this document?",
            "document_ids": [document_id],
            "top_k": 5,
            "llm": {"provider": args.provider, "model": args.model},
        },
        timeout=float(args.timeout),
    )

    selected = result.get("llm", {})
    if (selected.get("provider"), selected.get("model")) != (args.provider, args.model):
        raise RuntimeError(f"Unexpected provider or model in response: {selected}")
    if not result.get("query_id") or not result.get("response_id"):
        raise RuntimeError("Pipeline did not persist query and response identifiers")
    if not result.get("answer") and not result.get("refused"):
        raise RuntimeError("Model returned neither an answer nor a grounded refusal")
    if not result.get("refused") and not result.get("citations"):
        raise RuntimeError("Non-refusal answer did not include a verified source quotation")

    persisted_query = _request_json(
        "GET", f"{api_url}/query/{result['query_id']}?project_id={project_id}"
    )
    if persisted_query.get("id") != result["query_id"]:
        raise RuntimeError("Persisted query could not be read back from the API")

    summary = {
        "status": "ok",
        "project_id": project_id,
        "document_id": document_id,
        "query_id": result["query_id"],
        "response_id": result["response_id"],
        "provider": selected.get("provider"),
        "model": selected.get("model"),
        "refused": result.get("refused"),
        "citation_count": len(result.get("citations", [])),
        "latency_ms": result.get("latency_ms"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

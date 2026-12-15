from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from docling_core.types.doc.document import (
    DoclingDocument,
)

from document_ingestion.chunker import (
    DEFAULT_MAXIMUM_TOKENS,
    DEFAULT_TOKENIZER_MODEL,
    DocumentChunkingError,
    DocumentChunkingService,
)
from document_ingestion.manifest import load_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Create provenance-preserving chunks from a canonical Docling document.")
    )

    parser.add_argument(
        "manifest",
        type=Path,
        help="Path to the ingestion manifest.json.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("data/parsed"),
        help="Root used when the document was ingested.",
    )
    parser.add_argument(
        "--tokenizer-model",
        default=DEFAULT_TOKENIZER_MODEL,
    )
    parser.add_argument(
        "--maximum-tokens",
        type=int,
        default=DEFAULT_MAXIMUM_TOKENS,
    )

    return parser


def resolve_within_root(
    root: Path,
    relative_path: str,
) -> Path:
    root = root.expanduser().resolve()
    resolved = (root / relative_path).resolve()

    if resolved != root and root not in resolved.parents:
        raise DocumentChunkingError("Artifact path escapes the output directory.")

    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)

    try:
        manifest = load_manifest(arguments.manifest.expanduser().resolve(strict=True))

        document_path = resolve_within_root(
            arguments.output_directory,
            manifest.artifacts.docling_json,
        )

        if not document_path.is_file():
            raise DocumentChunkingError(f"Docling JSON does not exist: {document_path}")

        document = DoclingDocument.load_from_json(document_path)

        destination = arguments.manifest.parent / "chunks.jsonl"

        service = DocumentChunkingService(
            tokenizer_model=arguments.tokenizer_model,
            maximum_tokens=arguments.maximum_tokens,
        )

        summary = service.write_document_chunks(
            document,
            document_id=manifest.document_id,
            source_name=manifest.source_name,
            document_version=(manifest.document_version),
            destination=destination,
        )
    except (
        DocumentChunkingError,
        OSError,
        ValueError,
    ) as error:
        parser.exit(1, f"Chunking failed: {error}\n")

    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

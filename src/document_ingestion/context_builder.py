from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from document_ingestion.answer_models import (
    EvidenceSource,
    GroundedContext,
)


class GroundedContextBuilder:
    def __init__(
        self,
        *,
        maximum_context_characters: int = 24_000,
        maximum_source_characters: int = 6_000,
    ) -> None:
        if maximum_context_characters < 1:
            raise ValueError(
                "maximum_context_characters must be at least 1"
            )

        if maximum_source_characters < 1:
            raise ValueError(
                "maximum_source_characters must be at least 1"
            )

        self._maximum_context_characters = (
            maximum_context_characters
        )
        self._maximum_source_characters = (
            maximum_source_characters
        )

    def build(
        self,
        results: Sequence[Any],
    ) -> GroundedContext:
        sources: list[EvidenceSource] = []
        rendered_blocks: list[str] = []
        consumed_characters = 0

        for result in results:
            source_id = f"S{len(sources) + 1}"
            original_text = self._extract_text(result)

            if not original_text:
                continue

            truncated = (
                len(original_text)
                > self._maximum_source_characters
            )
            text = original_text[
                : self._maximum_source_characters
            ]

            source = EvidenceSource(
                source_id=source_id,
                chunk_id=str(
                    self._required_attribute(result, "chunk_id")
                ),
                document_id=self._optional_string(
                    result,
                    "document_id",
                ),
                document_name=self._document_name(result),
                headings=self._string_list(
                    result,
                    "headings",
                ),
                page_numbers=self._page_numbers(result),
                text=text,
                truncated=truncated,
            )

            block = self._render_source(source)

            if (
                consumed_characters + len(block)
                > self._maximum_context_characters
            ):
                continue

            sources.append(source)
            rendered_blocks.append(block)
            consumed_characters += len(block)

        return GroundedContext(
            sources=sources,
            rendered_context="\n\n".join(rendered_blocks),
            character_count=consumed_characters,
        )

    @staticmethod
    def _render_source(source: EvidenceSource) -> str:
        metadata = [
            f"source_id={source.source_id}",
            f"chunk_id={source.chunk_id}",
        ]

        if source.document_id:
            metadata.append(
                f"document_id={source.document_id}"
            )

        if source.document_name:
            metadata.append(
                f"document_name={source.document_name}"
            )

        if source.headings:
            metadata.append(
                f"headings={' > '.join(source.headings)}"
            )

        if source.page_numbers:
            pages = ",".join(
                str(page) for page in source.page_numbers
            )
            metadata.append(f"pages={pages}")

        metadata.append(
            f"truncated={str(source.truncated).lower()}"
        )

        return (
            f"<source {' '.join(metadata)}>\n"
            f"{source.text}\n"
            "</source>"
        )

    @staticmethod
    def _extract_text(result: Any) -> str:
        for attribute in (
            "contextualized_text",
            "text",
            "content",
        ):
            value = getattr(result, attribute, None)

            if value:
                return str(value).strip()

        return ""

    @staticmethod
    def _required_attribute(
        result: Any,
        name: str,
    ) -> Any:
        value = getattr(result, name, None)

        if value is None:
            raise ValueError(
                f"Retrieval result does not contain {name}"
            )

        return value

    @staticmethod
    def _optional_string(
        result: Any,
        name: str,
    ) -> str | None:
        value = getattr(result, name, None)

        if value is None:
            return None

        return str(value)

    @classmethod
    def _document_name(
        cls,
        result: Any,
    ) -> str | None:
        for attribute in (
            "document_name",
            "source_name",
            "source_path",
        ):
            value = getattr(result, attribute, None)

            if value:
                return str(value)

        return None

    @staticmethod
    def _string_list(
        result: Any,
        name: str,
    ) -> list[str]:
        value = getattr(result, name, None)

        if not value:
            return []

        if isinstance(value, str):
            return [value]

        return [str(item) for item in value]

    @staticmethod
    def _page_numbers(result: Any) -> list[int]:
        direct_pages = getattr(
            result,
            "page_numbers",
            None,
        )

        if direct_pages:
            return sorted(
                {int(page) for page in direct_pages}
            )

        provenance = getattr(result, "provenance", None)

        if provenance is None:
            return []

        provenance_pages = getattr(
            provenance,
            "page_numbers",
            None,
        )

        if not provenance_pages:
            return []

        return sorted(
            {int(page) for page in provenance_pages}
        )
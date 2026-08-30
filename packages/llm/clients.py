"""Concrete OpenAI, Anthropic, Ollama, compatible-API, and mock clients."""

from __future__ import annotations

import json
import time
from typing import Any, cast

from pydantic import ValidationError

from .base import BaseLLMClient, ChatMessage, LLMResponse, StructuredT
from .exceptions import LLMInvalidResponseError, LLMProviderError


def _usage_value(usage: Any, field: str) -> int:
    value = getattr(usage, field, 0) if usage is not None else 0
    return int(value or 0)


def _validated_json(
    schema: type[StructuredT],
    raw_text: str,
    provider: str,
    model: str,
) -> StructuredT:
    try:
        return schema.model_validate_json(raw_text)
    except (ValidationError, ValueError) as exc:
        raise LLMInvalidResponseError(
            f"{provider} model {model!r} returned an invalid structured response"
        ) from exc


class OpenAIClient(BaseLLMClient):
    """Official OpenAI client using SDK-native Pydantic structured outputs."""

    def __init__(self, model: str, api_key: str) -> None:
        super().__init__(provider="openai", model=model)
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is required") from exc
        self._client = AsyncOpenAI(api_key=api_key)

    async def aclose(self) -> None:
        """Close the OpenAI HTTP connection pool."""
        await self._client.close()

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=cast(Any, messages),
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            raise LLMProviderError(
                f"OpenAI model {self.model!r} could not complete the request"
            ) from exc
        choice = response.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            provider=self.provider,
            model=response.model,
            prompt_tokens=_usage_value(response.usage, "prompt_tokens"),
            completion_tokens=_usage_value(response.usage, "completion_tokens"),
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[StructuredT],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> tuple[StructuredT, LLMResponse]:
        t0 = time.perf_counter()
        try:
            response = await self._client.beta.chat.completions.parse(
                model=self.model,
                messages=cast(Any, messages),
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=schema,
            )
        except Exception as exc:
            raise LLMProviderError(
                f"OpenAI model {self.model!r} could not complete the structured request"
            ) from exc
        choice = response.choices[0]
        parsed = choice.message.parsed
        if parsed is None:
            raise LLMInvalidResponseError(
                f"OpenAI model {self.model!r} did not return the required structure"
            )
        raw_text = choice.message.content or parsed.model_dump_json()
        llm_response = LLMResponse(
            text=raw_text,
            provider=self.provider,
            model=response.model,
            prompt_tokens=_usage_value(response.usage, "prompt_tokens"),
            completion_tokens=_usage_value(response.usage, "completion_tokens"),
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )
        return parsed, llm_response


class AnthropicClient(BaseLLMClient):
    """Native Anthropic client using forced tool use for structured output."""

    def __init__(self, model: str, api_key: str) -> None:
        super().__init__(provider="anthropic", model=model)
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("anthropic package is required") from exc
        self._client = anthropic.AsyncAnthropic(api_key=api_key)

    async def aclose(self) -> None:
        """Close the Anthropic HTTP connection pool."""
        await self._client.close()

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        response, latency_ms = await self._call(messages, temperature, max_tokens)
        text_blocks = [block.text for block in response.content if block.type == "text"]
        return LLMResponse(
            text="\n".join(text_blocks),
            provider=self.provider,
            model=response.model,
            prompt_tokens=int(response.usage.input_tokens),
            completion_tokens=int(response.usage.output_tokens),
            latency_ms=latency_ms,
        )

    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[StructuredT],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> tuple[StructuredT, LLMResponse]:
        system, user_messages = _split_anthropic_messages(messages)
        tool = {
            "name": "structured_answer",
            "description": "Return the answer using the required response contract.",
            "input_schema": schema.model_json_schema(),
        }
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": user_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tools": [tool],
            "tool_choice": {"type": "tool", "name": "structured_answer"},
        }
        if system:
            kwargs["system"] = system

        t0 = time.perf_counter()
        try:
            response = await self._client.messages.create(**kwargs)
        except Exception as exc:
            raise LLMProviderError(
                f"Anthropic model {self.model!r} could not complete the structured request"
            ) from exc
        latency_ms = int((time.perf_counter() - t0) * 1000)
        tool_block = next(
            (block for block in response.content if block.type == "tool_use"),
            None,
        )
        if tool_block is None:
            raise LLMInvalidResponseError(
                f"Anthropic model {self.model!r} did not return structured tool output"
            )
        try:
            parsed = schema.model_validate(tool_block.input)
        except ValidationError as exc:
            raise LLMInvalidResponseError(
                f"Anthropic model {self.model!r} returned an invalid structured response"
            ) from exc
        llm_response = LLMResponse(
            text=json.dumps(tool_block.input),
            provider=self.provider,
            model=response.model,
            prompt_tokens=int(response.usage.input_tokens),
            completion_tokens=int(response.usage.output_tokens),
            latency_ms=latency_ms,
        )
        return parsed, llm_response

    async def _call(
        self,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
    ) -> tuple[Any, int]:
        system, user_messages = _split_anthropic_messages(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": user_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system:
            kwargs["system"] = system
        t0 = time.perf_counter()
        try:
            response = await self._client.messages.create(**kwargs)
        except Exception as exc:
            raise LLMProviderError(
                f"Anthropic model {self.model!r} could not complete the request"
            ) from exc
        return response, int((time.perf_counter() - t0) * 1000)


class OllamaClient(BaseLLMClient):
    """Local Ollama client using its native chat and JSON-schema API."""

    def __init__(self, model: str, base_url: str, timeout_s: float = 120.0) -> None:
        super().__init__(provider="ollama", model=model)
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("httpx package is required") from exc
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_s,
        )

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        payload = await self._chat(messages, temperature, max_tokens)
        return _ollama_response(payload, self.provider, self.model)

    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[StructuredT],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> tuple[StructuredT, LLMResponse]:
        schema_json = schema.model_json_schema()
        schema_instruction = {
            "role": "user",
            "content": (
                "Return only JSON matching this schema exactly:\n"
                f"{json.dumps(schema_json, separators=(',', ':'))}"
            ),
        }
        payload = await self._chat(
            [*messages, schema_instruction],
            temperature,
            max_tokens,
            response_format=schema_json,
        )
        llm_response = _ollama_response(payload, self.provider, self.model)
        parsed = _validated_json(
            schema,
            llm_response.text,
            self.provider,
            self.model,
        )
        return parsed, llm_response

    async def list_models(self) -> set[str]:
        """Return model identifiers currently installed in Ollama.

        Returns
        -------
        set[str]
            Installed Ollama model names.
        """
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise LLMProviderError("The local Ollama service is not reachable") from exc
        return {str(model.get("name")) for model in payload.get("models", []) if model.get("name")}

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()

    async def _chat(
        self,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": cast(Any, messages),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if response_format is not None:
            body["format"] = response_format
        t0 = time.perf_counter()
        try:
            response = await self._client.post("/api/chat", json=body)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise LLMProviderError(
                f"Local Ollama model {self.model!r} could not complete the request"
            ) from exc
        payload["_client_latency_ms"] = int((time.perf_counter() - t0) * 1000)
        return payload


class OpenAICompatibleClient(BaseLLMClient):
    """Client for a server-configured OpenAI-compatible remote endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        timeout_s: float = 120.0,
    ) -> None:
        super().__init__(provider="openai_compatible", model=model)
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is required") from exc
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout_s,
        )

    async def aclose(self) -> None:
        """Close the compatible API HTTP connection pool."""
        await self._client.close()

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        return await self._create(messages, temperature, max_tokens)

    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[StructuredT],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> tuple[StructuredT, LLMResponse]:
        schema_instruction = {
            "role": "user",
            "content": (
                "Return only a JSON object matching this schema:\n"
                f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
            ),
        }
        llm_response = await self._create(
            [*messages, schema_instruction],
            temperature,
            max_tokens,
            response_format={"type": "json_object"},
        )
        parsed = _validated_json(
            schema,
            llm_response.text,
            self.provider,
            self.model,
        )
        return parsed, llm_response

    async def _create(
        self,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, str] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            kwargs["response_format"] = response_format
        t0 = time.perf_counter()
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise LLMProviderError(
                f"Compatible API model {self.model!r} could not complete the request"
            ) from exc
        choice = response.choices[0]
        return LLMResponse(
            text=choice.message.content or "",
            provider=self.provider,
            model=response.model,
            prompt_tokens=_usage_value(response.usage, "prompt_tokens"),
            completion_tokens=_usage_value(response.usage, "completion_tokens"),
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )


class MockLLMClient(BaseLLMClient):
    """Deterministic no-network client used only for tests and offline inspection."""

    def __init__(self, model: str = "mock") -> None:
        super().__init__(provider="mock", model=model)

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        return LLMResponse(
            text="[STUB] No real LLM provider was called.",
            provider=self.provider,
            model=self.model,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0,
        )

    async def complete_structured(
        self,
        messages: list[ChatMessage],
        schema: type[StructuredT],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> tuple[StructuredT, LLMResponse]:
        fields = schema.model_fields
        if {"answer", "citations", "insufficient_context", "refusal_reason"} <= fields.keys():
            payload: dict[str, Any] = {
                "answer": "",
                "citations": [],
                "insufficient_context": True,
                "refusal_reason": "Offline test mode does not generate a real answer.",
            }
        else:
            payload = {
                name: field.default for name, field in fields.items() if not field.is_required()
            }
        try:
            parsed = schema.model_validate(payload)
        except ValidationError as exc:
            raise LLMInvalidResponseError(
                f"Mock payload cannot satisfy schema {schema.__name__!r}"
            ) from exc
        response = LLMResponse(
            text=parsed.model_dump_json(),
            provider=self.provider,
            model=self.model,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0,
        )
        return parsed, response


def _split_anthropic_messages(
    messages: list[ChatMessage],
) -> tuple[str | None, list[ChatMessage]]:
    system_parts = [message["content"] for message in messages if message["role"] == "system"]
    user_messages = [message for message in messages if message["role"] != "system"]
    return "\n\n".join(system_parts) or None, user_messages


def _ollama_response(payload: dict[str, Any], provider: str, model: str) -> LLMResponse:
    message = payload.get("message") or {}
    return LLMResponse(
        text=str(message.get("content") or ""),
        provider=provider,
        model=str(payload.get("model") or model),
        prompt_tokens=int(payload.get("prompt_eval_count") or 0),
        completion_tokens=int(payload.get("eval_count") or 0),
        latency_ms=int(payload.get("_client_latency_ms") or 0),
    )

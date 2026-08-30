"""
GET /api/v1/health — liveness + dependency probe.

Checks:
  - database  : SELECT 1 via the async session pool
  - redis     : PING via redis-py
  - llm       : validate or probe the configured default chat provider

Returns HTTP 200 with status "ok" or "degraded" so the frontend can
always parse the body even when a dependency is down.
"""

from __future__ import annotations

import logging
import os
import time

from fastapi import APIRouter
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from packages.llm import LLMProviderError
from packages.llm.clients import OllamaClient

from ..config import get_settings

router = APIRouter(prefix="/health", tags=["meta"])
logger = logging.getLogger(__name__)
settings = get_settings()


@router.get("", summary="Liveness + dependency probe")
async def health_check() -> dict[str, object]:
    results: dict[str, dict] = {}

    results["database"] = await _check_database()
    results["redis"] = await _check_redis()
    results["llm"] = await _check_llm()

    # quota_exceeded = key is valid, just needs billing — treat as "ok" for routing
    def _is_healthy(s: str) -> bool:
        return s in ("ok", "quota_exceeded")

    overall = "ok" if all(_is_healthy(c["status"]) for c in results.values()) else "degraded"
    return {"status": overall, "components": results}


# ── Individual probes ─────────────────────────────────────────────────────────


async def _check_database() -> dict:
    url = os.getenv("DATABASE_URL", "")
    if not url:
        return {"status": "error", "detail": "DATABASE_URL not set"}
    try:
        t0 = time.perf_counter()
        engine = create_async_engine(url, pool_pre_ping=True)
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        await engine.dispose()
        return {"status": "ok", "latency_ms": int((time.perf_counter() - t0) * 1000)}
    except Exception as exc:
        logger.warning("DB health check failed: %s", exc)
        return {"status": "error", "detail": str(exc)}


async def _check_redis() -> dict:
    url = os.getenv("REDIS_URL", "redis://redis:6379/0")
    try:
        import redis.asyncio as aioredis  # type: ignore[import-untyped]

        t0 = time.perf_counter()
        client = aioredis.from_url(url, socket_connect_timeout=3)
        await client.ping()
        await client.aclose()
        return {"status": "ok", "latency_ms": int((time.perf_counter() - t0) * 1000)}
    except Exception as exc:
        logger.warning("Redis health check failed: %s", exc)
        return {"status": "error", "detail": str(exc)}


async def _check_llm() -> dict:
    selection = settings.model_catalog.default
    provider = selection.provider

    if provider == "mock":
        return {
            "status": "ok",
            "provider": provider,
            "detail": "Offline test mode; no real model is called.",
        }

    if provider == "openai":
        api_key = settings.openai_api_key
        if not api_key or api_key.startswith("sk-...") or len(api_key) < 20:
            return {
                "status": "unconfigured",
                "provider": "openai",
                "detail": "OPENAI_API_KEY is missing or still a placeholder. "
                "Set it in your shell before running docker compose.",
            }
        try:
            from openai import AsyncOpenAI, AuthenticationError, RateLimitError

            t0 = time.perf_counter()
            openai_client = AsyncOpenAI(api_key=api_key)
            try:
                await openai_client.models.retrieve(selection.model)
            finally:
                await openai_client.close()
            return {
                "status": "ok",
                "provider": "openai",
                "model": selection.model,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except RateLimitError as exc:
            # 429 quota_exceeded — key is valid, account just needs credits.
            # openai SDK 1.x exposes the error code as exc.code directly.
            err_code = getattr(exc, "code", None) or ""
            err_type = getattr(exc, "type", None) or ""
            if "insufficient_quota" in (err_code, err_type) or "insufficient_quota" in str(exc):
                return {
                    "status": "quota_exceeded",
                    "provider": "openai",
                    "detail": "API key is valid but the account has no remaining quota.",
                }
            return {"status": "error", "provider": "openai", "detail": "OpenAI rate limit"}
        except AuthenticationError:
            return {
                "status": "error",
                "provider": "openai",
                "detail": "API key rejected by OpenAI — check the key is correct.",
            }
        except Exception as exc:
            logger.warning("OpenAI health check failed: %s", exc)
            return {"status": "error", "provider": "openai", "detail": "OpenAI probe failed"}

    if provider == "anthropic":
        api_key = settings.anthropic_api_key
        if not api_key or api_key.startswith("sk-ant-...") or len(api_key) < 20:
            return {
                "status": "unconfigured",
                "provider": "anthropic",
                "detail": "ANTHROPIC_API_KEY is missing or still a placeholder.",
            }
        # Anthropic has no free ping; just confirm the key is present and non-placeholder
        return {
            "status": "ok",
            "provider": "anthropic",
            "model": selection.model,
            "detail": "key present (not probed)",
        }

    if provider == "ollama":
        ollama_client = OllamaClient(
            model=selection.model,
            base_url=settings.ollama_base_url,
            timeout_s=3.0,
        )
        t0 = time.perf_counter()
        try:
            installed = await ollama_client.list_models()
        except LLMProviderError:
            return {
                "status": "error",
                "provider": provider,
                "model": selection.model,
                "detail": "Ollama is not reachable",
            }
        finally:
            await ollama_client.aclose()
        if selection.model not in installed:
            return {
                "status": "unconfigured",
                "provider": provider,
                "model": selection.model,
                "detail": "The configured local model has not been pulled",
            }
        return {
            "status": "ok",
            "provider": provider,
            "model": selection.model,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }

    if provider == "openai_compatible":
        configured = bool(
            settings.openai_compatible_base_url and settings.openai_compatible_api_key
        )
        return {
            "status": "ok" if configured else "unconfigured",
            "provider": provider,
            "model": selection.model,
            "detail": "endpoint configured (not probed)"
            if configured
            else "endpoint not configured",
        }

    return {"status": "error", "detail": f"Unknown LLM provider: {provider!r}"}

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass, field
from typing import Any

import aiohttp


RETRYABLE_HTTP_STATUSES = {429, 500, 502, 503, 504}
RETRYABLE_CLIENT_EXCEPTIONS = (
    aiohttp.ServerDisconnectedError,
    aiohttp.ClientConnectionError,
    aiohttp.ClientOSError,
    aiohttp.ClientPayloadError,
    asyncio.TimeoutError,
)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


@dataclass
class ChatCompletionConfig:
    model: str
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 1024
    stop: list[str] | str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)


class OpenAICompatibleBackend:
    """Async client for OpenAI-compatible chat completion endpoints."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 86400,
        max_retries: int | None = None,
        retry_base_seconds: float | None = None,
        retry_max_seconds: float | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        base_url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("URL")
        if base_url is None:
            host = os.getenv("SERVE_HOST", "127.0.0.1")
            port = os.getenv("SERVE_PORT", "8000")
            base_url = f"http://{host}:{port}/v1"
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "123-abc")
        self.timeout = timeout
        self.max_retries = max(0, max_retries if max_retries is not None else _env_int("EVAL_BACKEND_MAX_RETRIES", 3))
        self.retry_base_seconds = max(
            0.0,
            retry_base_seconds
            if retry_base_seconds is not None
            else _env_float("EVAL_BACKEND_RETRY_BASE_SECONDS", 1.0),
        )
        self.retry_max_seconds = max(
            self.retry_base_seconds,
            retry_max_seconds
            if retry_max_seconds is not None
            else _env_float("EVAL_BACKEND_RETRY_MAX_SECONDS", 30.0),
        )
        self._external_session = session
        self._session: aiohttp.ClientSession | None = session

    async def __aenter__(self) -> "OpenAICompatibleBackend":
        await self._get_session()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
        return self._session

    async def close(self) -> None:
        if self._external_session is None and self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = self._external_session

    async def complete(
        self,
        *,
        messages: list[dict[str, str]],
        config: ChatCompletionConfig,
    ) -> str:
        session = await self._get_session()
        payload: dict[str, Any] = {
            "model": config.model,
            "messages": messages,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "max_tokens": config.max_tokens,
        }
        if config.stop is not None:
            payload["stop"] = config.stop
        payload.update(config.extra_body)

        headers = {"Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.max_retries + 1):
            try:
                async with session.post(f"{self.base_url}/chat/completions", headers=headers, json=payload) as resp:
                    text = await resp.text()
                    if resp.status in RETRYABLE_HTTP_STATUSES and attempt < self.max_retries:
                        await self._sleep_before_retry(attempt, f"status={resp.status}, body={text[:300]}")
                        continue
                    if resp.status != 200:
                        raise RuntimeError(f"chat completion failed: status={resp.status}, body={text[:1000]}")
                    data = json.loads(text)
                content = data["choices"][0]["message"].get("content")
                if not isinstance(content, str):
                    raise RuntimeError(f"chat completion returned non-text content: {str(data)[:1000]}")
                return content
            except RETRYABLE_CLIENT_EXCEPTIONS as exc:
                if attempt >= self.max_retries:
                    raise
                await self._sleep_before_retry(attempt, f"{type(exc).__name__}: {exc}")
        raise RuntimeError("chat completion failed after retry loop")

    async def _sleep_before_retry(self, attempt: int, reason: str) -> None:
        delay = min(self.retry_max_seconds, self.retry_base_seconds * (2**attempt))
        if delay > 0:
            delay *= 0.8 + random.random() * 0.4
        print(f"chat completion retry {attempt + 1}/{self.max_retries}: {reason}", flush=True)
        await asyncio.sleep(delay)


async def run_concurrently(awaitables: Iterable[Awaitable[Any]], max_concurrency: int) -> list[Any]:
    """Run awaitables with bounded concurrency, preserving input order."""

    start = time.time()
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _run(awaitable: Awaitable[Any]) -> Any:
        async with semaphore:
            return await awaitable

    results = await asyncio.gather(*[_run(item) for item in awaitables])
    print(f"Time taken: {time.time() - start} seconds")
    return results

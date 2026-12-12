import os
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any, Self

import httpx2

from upstageai.extract.service import AsyncExtractService, ExtractService
from upstageai.generate import AsyncGenerateService, GenerateService
from upstageai.generate.models import (
    ResponseObject,
    ResponsesRequest,
    StreamEvent,
)
from upstageai.parse.service import AsyncParseService, ParseService

BASE_URL = "https://api.upstage.ai/v1"


def _resolve_api_key(api_key: str | None) -> str:
    resolved = api_key or os.getenv("UPSTAGE_API_KEY")
    if not resolved:
        msg = (
            "API key is required. Pass api_key or set the "
            "UPSTAGE_API_KEY environment variable."
        )
        raise ValueError(msg)
    return resolved


class Upstage:
    """Synchronous Upstage client."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = BASE_URL,
        timeout: float | httpx2.Timeout = 60.0,
        http_client: httpx2.Client | None = None,
    ) -> None:
        """Create a client using an API key or ``UPSTAGE_API_KEY``."""
        self._api_key = _resolve_api_key(api_key)
        self._base_url = base_url.rstrip("/")
        self._owns_http_client = http_client is None
        self._http_client = http_client or httpx2.Client(
            base_url=self._base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        self.generate = GenerateService(
            self._http_client,
            api_key=self._api_key,
            base_url=self._base_url,
        )
        self.extract = ExtractService(
            self._http_client,
            api_key=self._api_key,
            base_url=self._base_url,
        )
        self.parse = ParseService(
            self._http_client,
            api_key=self._api_key,
            base_url=self._base_url,
        )

    def close(self) -> None:
        """Close the HTTP client when this instance owns it."""
        if self._owns_http_client:
            self._http_client.close()

    def __enter__(self) -> Self:
        """Return this client for use in a ``with`` statement."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the owned HTTP client after a ``with`` block."""
        self.close()

    def create_response(
        self,
        request: ResponsesRequest | Mapping[str, Any],
    ) -> ResponseObject:
        """Create a Responses API response."""
        return self.generate.create_response(request)

    def stream_response(
        self,
        request: ResponsesRequest | Mapping[str, Any],
    ) -> Iterator[StreamEvent]:
        """Yield events from a streamed Responses API call."""
        return self.generate.stream_response(request)


class AsyncUpstage:
    """Asynchronous Upstage client."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = BASE_URL,
        timeout: float | httpx2.Timeout = 60.0,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        """Create an async client using an API key or ``UPSTAGE_API_KEY``."""
        self._api_key = _resolve_api_key(api_key)
        self._base_url = base_url.rstrip("/")
        self._owns_http_client = http_client is None
        self._http_client = http_client or httpx2.AsyncClient(
            base_url=self._base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        self.generate = AsyncGenerateService(
            self._http_client,
            api_key=self._api_key,
            base_url=self._base_url,
        )
        self.extract = AsyncExtractService(
            self._http_client,
            api_key=self._api_key,
            base_url=self._base_url,
        )
        self.parse = AsyncParseService(
            self._http_client,
            api_key=self._api_key,
            base_url=self._base_url,
        )

    async def close(self) -> None:
        """Close the async HTTP client when this instance owns it."""
        if self._owns_http_client:
            await self._http_client.aclose()

    async def __aenter__(self) -> Self:
        """Return this client for use in an ``async with`` statement."""
        return self

    async def __aexit__(self, *_: object) -> None:
        """Close the owned async HTTP client after an ``async with`` block."""
        await self.close()

    async def create_response(
        self,
        request: ResponsesRequest | Mapping[str, Any],
    ) -> ResponseObject:
        """Asynchronously create a Responses API response."""
        return await self.generate.create_response(request)

    async def stream_response(
        self,
        request: ResponsesRequest | Mapping[str, Any],
    ) -> AsyncIterator[StreamEvent]:
        """Asynchronously yield Responses API events."""
        async for event in self.generate.stream_response(request):
            yield event

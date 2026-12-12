from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

import httpx2

from upstageai._utils import payload_for
from upstageai.exceptions import raise_for_api_error
from upstageai.generate.models import (
    ResponseObject,
    ResponsesRequest,
    StreamEvent,
)
from upstageai.generate.response import (
    parse_response,
    parse_stream_event,
)
from upstageai.generate.sse import SSEDecoder

_TERMINAL_EVENT_TYPES = {
    "response.completed",
    "response.incomplete",
    "response.failed",
}


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


class GenerateService:
    """Synchronous text generation through the Responses API."""

    def __init__(
        self,
        http_client: httpx2.Client,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._http_client = http_client
        self._headers = _auth_headers(api_key)
        self._base_url = base_url.rstrip("/")

    def create_response(
        self,
        request: ResponsesRequest | Mapping[str, Any],
    ) -> ResponseObject:
        """Create a non-streaming Responses API response."""
        payload = payload_for(ResponsesRequest, request)
        if payload.get("stream"):
            msg = "Use stream_response() when stream=True"
            raise ValueError(msg)

        response = self._http_client.post(
            url=f"{self._base_url}/responses",
            json=payload,
            headers=self._headers,
        )
        raise_for_api_error(response)
        return parse_response(response)

    def stream_response(
        self,
        request: ResponsesRequest | Mapping[str, Any],
    ) -> Iterator[StreamEvent]:
        """Yield Responses API events until the stream reaches a terminal event."""
        payload = payload_for(ResponsesRequest, request)
        payload["stream"] = True
        with self._http_client.stream(
            method="POST",
            url=f"{self._base_url}/responses",
            json=payload,
            headers=self._headers,
        ) as response:
            if not response.is_success:
                response.read()
                raise_for_api_error(response)

            for sse_event in SSEDecoder().decode(response.iter_lines()):
                stream_event = parse_stream_event(sse_event)
                yield stream_event
                if stream_event.type in _TERMINAL_EVENT_TYPES:
                    return


class AsyncGenerateService:
    """Asynchronous text generation through the Responses API."""

    def __init__(
        self,
        http_client: httpx2.AsyncClient,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._http_client = http_client
        self._headers = _auth_headers(api_key)
        self._base_url = base_url.rstrip("/")

    async def create_response(
        self,
        request: ResponsesRequest | Mapping[str, Any],
    ) -> ResponseObject:
        """Asynchronously create a non-streaming Responses API response."""
        payload = payload_for(ResponsesRequest, request)
        if payload.get("stream"):
            msg = "Use stream_response() when stream=True"
            raise ValueError(msg)

        response = await self._http_client.post(
            url=f"{self._base_url}/responses",
            json=payload,
            headers=self._headers,
        )
        raise_for_api_error(response)
        return parse_response(response)

    async def stream_response(
        self,
        request: ResponsesRequest | Mapping[str, Any],
    ) -> AsyncIterator[StreamEvent]:
        """Asynchronously yield Responses API events until a terminal event."""
        payload = payload_for(ResponsesRequest, request)
        payload["stream"] = True
        async with self._http_client.stream(
            method="POST",
            url=f"{self._base_url}/responses",
            json=payload,
            headers=self._headers,
        ) as response:
            if not response.is_success:
                await response.aread()
                raise_for_api_error(response)

            async for sse_event in SSEDecoder().decode_async(
                response.aiter_lines(),
            ):
                stream_event = parse_stream_event(sse_event)
                yield stream_event
                if stream_event.type in _TERMINAL_EVENT_TYPES:
                    return

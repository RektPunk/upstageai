from collections.abc import Mapping
from typing import Any

import httpx2

from upstageai._utils import payload_for
from upstageai.embed.models import EmbeddingRequest, EmbeddingResponse
from upstageai.embed.response import parse_embedding_response
from upstageai.exceptions import raise_for_api_error


class EmbedService:
    """Synchronous Embeddings API."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def create(
        self,
        request: EmbeddingRequest | Mapping[str, Any],
    ) -> EmbeddingResponse:
        """Create embeddings from a request object or mapping."""
        payload = payload_for(EmbeddingRequest, request)
        response = self._client.post(
            f"{self._base_url}/embeddings",
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        raise_for_api_error(response)
        return parse_embedding_response(response)

    def embed(
        self,
        input: str | list[str],
        *,
        model: str = "solar-embedding-2-query",
    ) -> EmbeddingResponse:
        """Embed one string or a batch of up to 100 strings."""
        return self.create(EmbeddingRequest(model=model, input=input))


class AsyncEmbedService:
    """Asynchronous Embeddings API."""

    def __init__(
        self,
        client: httpx2.AsyncClient,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    async def create(
        self,
        request: EmbeddingRequest | Mapping[str, Any],
    ) -> EmbeddingResponse:
        """Asynchronously create embeddings."""
        payload = payload_for(EmbeddingRequest, request)
        response = await self._client.post(
            f"{self._base_url}/embeddings",
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        raise_for_api_error(response)
        return parse_embedding_response(response)

    async def embed(
        self,
        input: str | list[str],
        *,
        model: str = "solar-embedding-2-query",
    ) -> EmbeddingResponse:
        """Asynchronously embed one string or a batch of strings."""
        return await self.create(EmbeddingRequest(model=model, input=input))

import asyncio
import json

import httpx2
import pytest

from upstageai.embed.service import AsyncEmbedService, EmbedService
from upstageai.exceptions import UpstageAPIError

BASE_URL = "https://api.upstage.ai/v1"


def test_sync_embed_service_sends_batch_request(embedding_payload):
    def handler(request):
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body == {
            "model": "solar-embedding-2-query",
            "input": ["one", "two"],
        }
        return httpx2.Response(200, json=embedding_payload)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = EmbedService(client, api_key="test-key", base_url=BASE_URL)
        result = service.embed(["one", "two"])

    assert result.vectors == [[0.1, 0.2, 0.3]]


def test_async_embed_service_sends_request(embedding_payload):
    async def run():
        def handler(request):
            body = json.loads(request.content)
            assert body["input"] == "hello"
            return httpx2.Response(200, json=embedding_payload)

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler),
        ) as client:
            service = AsyncEmbedService(
                client,
                api_key="test-key",
                base_url=BASE_URL,
            )
            return await service.embed("hello")

    result = asyncio.run(run())
    assert result.data[0].embedding == [0.1, 0.2, 0.3]


def test_embed_service_translates_http_error():
    with httpx2.Client(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(401, json={"error": {"message": "bad key"}}),
        ),
    ) as client:
        service = EmbedService(client, api_key="test-key", base_url=BASE_URL)
        with pytest.raises(UpstageAPIError, match="bad key"):
            service.embed("hello")

import asyncio

import httpx2
import pytest

from upstageai import AsyncUpstage, Upstage
from upstageai.classify.service import AsyncClassifyService, ClassifyService
from upstageai.embed.service import AsyncEmbedService, EmbedService
from upstageai.extract.service import AsyncExtractService, ExtractService
from upstageai.file_search.service import AsyncFileSearchService, FileSearchService
from upstageai.generate.service import AsyncGenerateService, GenerateService
from upstageai.parse.service import AsyncParseService, ParseService


def test_client_reads_api_key_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("UPSTAGE_API_KEY", "test-key")
    client = Upstage()

    assert isinstance(client.classify, ClassifyService)
    assert isinstance(client.embed, EmbedService)
    assert isinstance(client.generate, GenerateService)
    assert isinstance(client.extract, ExtractService)
    assert isinstance(client.file_search, FileSearchService)
    assert isinstance(client.parse, ParseService)
    client.close()


def test_client_requires_api_key_when_environment_is_empty(monkeypatch) -> None:
    monkeypatch.delenv("UPSTAGE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="UPSTAGE_API_KEY"):
        Upstage()


def test_client_closes_only_the_http_client_it_owns() -> None:
    owned_client = Upstage("test-key")
    owned_http_client = owned_client._http_client
    owned_client.close()
    assert owned_http_client.is_closed

    injected_http_client = httpx2.Client()
    injected_client = Upstage("test-key", http_client=injected_http_client)
    injected_client.close()
    assert not injected_http_client.is_closed
    injected_http_client.close()


def test_client_with_context_manager_closes_transport() -> None:
    with Upstage("test-key") as client:
        http_client = client._http_client

    assert http_client.is_closed


def test_client_uses_custom_base_url_and_sends_authorization(
    response_payload,
) -> None:
    requests = []

    def handler(request):
        requests.append(request)
        return httpx2.Response(200, json=response_payload)

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client,
        Upstage(
            "test-key",
            http_client=http_client,
        ) as client,
    ):
        result = client.generate.create_response({"input": "Hi"})

    assert result.output_text == "Hello"
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.upstage.ai/v1/responses"
    assert requests[0].headers["authorization"] == "Bearer test-key"


def test_client_routes_file_search_to_the_v2_api(file_payload) -> None:
    requests = []

    def handler(request):
        requests.append(str(request.url))
        return httpx2.Response(200, json=file_payload)

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client,
        Upstage("test-key", http_client=http_client) as client,
    ):
        client.file_search.files.retrieve("file-test")

    assert requests == ["https://api.upstage.ai/v2/files/file-test"]


def test_client_streams_responses(sse_event) -> None:
    stream_body = sse_event(
        "response.completed",
        response={"id": "resp-test", "output": []},
    )

    def handler(request):
        assert request.url.path == "/v1/responses"
        return httpx2.Response(200, text=stream_body)

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client,
        Upstage("test-key", http_client=http_client) as client,
    ):
        events = list(client.generate.stream_response({"input": "Hi"}))

    assert [event.type for event in events] == ["response.completed"]


def test_async_client_services_and_owned_transport_close() -> None:
    async def run() -> None:
        client = AsyncUpstage("test-key")
        http_client = client._http_client

        assert isinstance(client.classify, AsyncClassifyService)
        assert isinstance(client.embed, AsyncEmbedService)
        assert isinstance(client.generate, AsyncGenerateService)
        assert isinstance(client.extract, AsyncExtractService)
        assert isinstance(client.file_search, AsyncFileSearchService)
        assert isinstance(client.parse, AsyncParseService)
        await client.close()
        assert http_client.is_closed

    asyncio.run(run())


def test_async_client_context_manager_closes_owned_transport() -> None:
    async def run() -> None:
        async with AsyncUpstage("test-key") as client:
            http_client = client._http_client

        assert http_client.is_closed

    asyncio.run(run())


def test_async_client_does_not_close_injected_transport() -> None:
    async def run() -> None:
        injected_http_client = httpx2.AsyncClient()
        async with AsyncUpstage(
            "test-key",
            http_client=injected_http_client,
        ) as client:
            assert isinstance(client.generate, AsyncGenerateService)

        assert not injected_http_client.is_closed
        await injected_http_client.aclose()

    asyncio.run(run())


def test_async_client_creates_response(response_payload) -> None:
    async def handler(request):
        return httpx2.Response(200, json=response_payload)

    async def run():
        transport = httpx2.MockTransport(handler)
        async with (
            httpx2.AsyncClient(transport=transport) as http_client,
            AsyncUpstage("test-key", http_client=http_client) as client,
        ):
            return await client.generate.create_response({"input": "Hi"})

    response = asyncio.run(run())

    assert response.output_text == "Hello"


def test_async_client_streams_responses(sse_event) -> None:
    stream_body = sse_event(
        "response.completed",
        response={"id": "resp-test", "output": []},
    )

    async def handler(request):
        assert request.url.path == "/v1/responses"
        return httpx2.Response(200, text=stream_body)

    async def run():
        transport = httpx2.MockTransport(handler)
        async with (
            httpx2.AsyncClient(transport=transport) as http_client,
            AsyncUpstage("test-key", http_client=http_client) as client,
        ):
            return [
                event
                async for event in client.generate.stream_response({"input": "Hi"})
            ]

    events = asyncio.run(run())

    assert [event.type for event in events] == ["response.completed"]


def test_async_client_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("UPSTAGE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="UPSTAGE_API_KEY"):
        AsyncUpstage()

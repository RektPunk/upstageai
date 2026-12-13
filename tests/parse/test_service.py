import asyncio

import httpx2
import pytest

from upstageai.exceptions import UpstageAPIError
from upstageai.parse.models import ParseRequest
from upstageai.parse.service import AsyncParseService, ParseService

BASE_URL = "https://api.upstage.ai/v1"


def _assert_parse_request(request):
    assert request.url.path == "/v1/document-digitization"
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["content-type"].startswith("multipart/form-data")
    body = request.content
    assert b'name="model"' in body
    assert b"document-parse" in body
    assert b'name="output_formats"' in body
    assert b'["html", "markdown"]' in body
    assert b'name="document"' in body
    assert b"file content" in body


def test_sync_parse_service_sends_multipart_request(parse_payload):
    def handler(request):
        _assert_parse_request(request)
        return httpx2.Response(200, json=parse_payload)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = ParseService(client, api_key="test-key", base_url=BASE_URL)
        result = service.parse(
            b"file content",
            ParseRequest(output_formats=["html", "markdown"]),
        )

    assert result.elements[0].content is not None
    assert result.elements[0].content.text == "Hello"


def test_sync_parse_service_manages_async_requests():
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/document-digitization/async":
            return httpx2.Response(200, json={"request_id": "req-1"})
        if request.method == "DELETE":
            return httpx2.Response(
                200,
                json={"id": "req-1", "deleted": True},
            )
        if request.url.path == "/v1/document-digitization/requests/req-1":
            return httpx2.Response(
                200,
                json={
                    "id": "req-1",
                    "status": "COMPLETED",
                    "batches": [
                        {
                            "id": 1,
                            "status": "COMPLETED",
                            "download_url": "https://files.example/result.json",
                        },
                    ],
                },
            )
        if request.url.path.endswith("/requests/delete"):
            return httpx2.Response(
                200,
                json={"results": [{"request_id": "req-1", "deleted": True}]},
            )
        if request.url.path == "/v1/document-digitization/requests":
            return httpx2.Response(
                200,
                json={
                    "requests": [
                        {"id": "req-1", "status": "COMPLETED"},
                    ],
                },
            )
        return httpx2.Response(200, json={"id": "req-1", "deleted": True})

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = ParseService(client, api_key="test-key", base_url=BASE_URL)
        created = service.create_async_request(b"file content")
        status = service.retrieve_async_request("req-1")
        listed = service.list_async_requests()
        deleted = service.delete_async_request("req-1")
        bulk = service.delete_async_requests(["req-1"])

    assert created.request_id == "req-1"
    assert status.batches[0].download_url is not None
    assert listed.requests[0].id == "req-1"
    assert deleted.deleted is True
    assert bulk.results[0].request_id == "req-1"


def test_sync_parse_service_downloads_batch_result(parse_payload):
    def handler(request):
        assert request.url.host == "files.example"
        assert "authorization" not in request.headers
        return httpx2.Response(200, json=parse_payload)

    with httpx2.Client(
        transport=httpx2.MockTransport(handler),
        headers={"Authorization": "Bearer test-key"},
    ) as client:
        service = ParseService(client, api_key="test-key", base_url=BASE_URL)
        result = service.download_result("https://files.example/result.json")

    assert result.content is not None
    assert result.content.text == "Hello"


def test_async_parse_service_downloads_batch_result(parse_payload):
    async def run():
        def handler(request):
            assert request.url.host == "files.example"
            assert "authorization" not in request.headers
            return httpx2.Response(200, json=parse_payload)

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler),
            headers={"Authorization": "Bearer test-key"},
        ) as client:
            service = AsyncParseService(
                client,
                api_key="test-key",
                base_url=BASE_URL,
            )
            return await service.download_result("https://files.example/result.json")

    result = asyncio.run(run())
    assert result.content is not None
    assert result.content.text == "Hello"


def test_async_parse_service_sends_multipart_request(parse_payload):
    async def run():
        def handler(request):
            _assert_parse_request(request)
            return httpx2.Response(200, json=parse_payload)

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler),
        ) as client:
            service = AsyncParseService(
                client,
                api_key="test-key",
                base_url=BASE_URL,
            )
            return await service.parse(
                b"file content",
                ParseRequest(output_formats=["html", "markdown"]),
            )

    result = asyncio.run(run())
    assert result.content is not None
    assert result.content.text == "Hello"


def test_parse_service_translates_http_error():
    with httpx2.Client(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(400, json={"error": {"message": "bad document"}}),
        ),
    ) as client:
        service = ParseService(client, api_key="test-key", base_url=BASE_URL)
        with pytest.raises(UpstageAPIError, match="bad document"):
            service.parse(b"file content")

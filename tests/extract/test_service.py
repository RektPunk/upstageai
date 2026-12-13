import asyncio
import json

import httpx2
import pytest

from upstageai.exceptions import UpstageAPIError
from upstageai.extract.models import ExtractAsyncRequest, ExtractChunking
from upstageai.extract.service import AsyncExtractService, ExtractService

BASE_URL = "https://api.upstage.ai/v1"
SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}


def test_sync_extract_service_sends_schema_and_document(extract_payload):
    def handler(request):
        assert request.url.path == "/v1/information-extraction"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "information-extract"
        assert body["messages"][0]["content"][0]["type"] == "image_url"
        assert body["messages"][0]["content"][0]["image_url"]["url"].startswith(
            "data:image/png;base64,",
        )
        assert body["response_format"]["json_schema"]["schema"] == SCHEMA
        assert body["confidence"] is True
        return httpx2.Response(200, json=extract_payload)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = ExtractService(client, api_key="test-key", base_url=BASE_URL)
        result = service.extract(
            b"document",
            SCHEMA,
            confidence=True,
            chunking=ExtractChunking(pages_per_chunk=10),
        )

    assert result.content == '{"name": "John"}'


def test_sync_extract_service_submits_and_reads_async_jobs(extract_payload):
    def handler(request):
        if request.url.path == "/v1/information-extraction/async":
            assert request.headers["content-type"].startswith("multipart/form-data")
            body = request.content
            assert b'name="documents"' in body
            assert b'name="schema"' in body
            assert b'"type": "json_schema"' in body
            assert b'"name": "document_schema"' in body
            assert b'"properties"' in body
            return httpx2.Response(
                200,
                json={"job_id": "job-1", "status": "CREATED"},
            )
        if request.url.path == "/v1/information-extraction/jobs/job-1":
            assert request.url.params["with_result"] == "true"
            return httpx2.Response(
                200,
                json={
                    "job_id": "job-1",
                    "status": "COMPLETED",
                    "batches": [
                        {
                            "batch_id": "batch-1",
                            "file_name": "doc.png",
                            "status": "COMPLETED",
                            "result": extract_payload,
                        },
                    ],
                },
            )
        if request.url.path == "/v1/information-extraction/jobs":
            return httpx2.Response(
                200,
                json={
                    "total_count": 1,
                    "limit": 10,
                    "offset": 0,
                    "items": [{"job_id": "job-1", "status": "COMPLETED"}],
                },
            )
        return httpx2.Response(404)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = ExtractService(client, api_key="test-key", base_url=BASE_URL)
        created = service.create_async_job(
            [b"one", b"two"],
            SCHEMA,
            ExtractAsyncRequest(confidence=True),
        )
        job = service.retrieve_job("job-1", with_result=True)
        jobs = service.list_jobs(limit=10, status="COMPLETED")

    assert created.job_id == "job-1"
    assert job.batches[0].result is not None
    assert job.batches[0].result.content == '{"name": "John"}'
    assert jobs.items[0].job_id == "job-1"


def test_create_async_job_preserves_prewrapped_schema():
    captured = {}

    def handler(request):
        captured["body"] = request.content
        return httpx2.Response(200, json={"job_id": "job-2", "status": "CREATED"})

    wrapped = json.dumps(
        {
            "type": "json_schema",
            "json_schema": {"name": "custom", "schema": SCHEMA},
        }
    )

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = ExtractService(client, api_key="test-key", base_url=BASE_URL)
        service.create_async_job([b"document"], wrapped)

    body = captured["body"]
    assert b'"name": "custom"' in body
    assert body.count(b'"type": "json_schema"') == 1


def test_async_extract_service_sends_request(extract_payload):
    async def run():
        def handler(request):
            body = json.loads(request.content)
            assert body["response_format"]["json_schema"]["schema"] == SCHEMA
            return httpx2.Response(200, json=extract_payload)

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler),
        ) as client:
            service = AsyncExtractService(
                client,
                api_key="test-key",
                base_url=BASE_URL,
            )
            return await service.extract(b"document", SCHEMA)

    result = asyncio.run(run())
    assert result.content == '{"name": "John"}'


def test_extract_service_translates_http_error():
    with httpx2.Client(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(422, json={"error": {"message": "bad schema"}}),
        ),
    ) as client:
        service = ExtractService(client, api_key="test-key", base_url=BASE_URL)
        with pytest.raises(UpstageAPIError, match="bad schema"):
            service.extract(b"document", SCHEMA)

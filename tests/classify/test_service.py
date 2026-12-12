import asyncio
import json

import httpx2
import pytest

from upstageai.classify.service import AsyncClassifyService, ClassifyService
from upstageai.exceptions import UpstageAPIError

BASE_URL = "https://api.upstage.ai/v1"


def test_sync_classify_service_normalizes_labels_and_sends_request(classify_payload):
    def handler(request):
        assert request.url.path == "/v1/document-classification"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["type"] == "string"
        assert schema["oneOf"] == [
            {"const": "invoice", "description": "A bill"},
            {"const": "receipt", "description": "receipt"},
        ]
        assert body["split"] is True
        assert body["split_criteria"] == [
            {"criterion": "page", "description": "Split by page"},
        ]
        return httpx2.Response(200, json=classify_payload)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = ClassifyService(client, api_key="test-key", base_url=BASE_URL)
        result = service.classify(
            b"document",
            [("invoice", "A bill"), "receipt"],
            split=True,
            split_criteria=[{"criterion": "page", "description": "Split by page"}],
        )

    assert result.label == "invoice"


def test_async_classify_service_sends_request(classify_payload):
    async def run():
        def handler(request):
            body = json.loads(request.content)
            assert body["messages"][0]["content"][0]["image_url"]["url"].startswith(
                "data:image/png;base64,",
            )
            return httpx2.Response(200, json=classify_payload)

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler),
        ) as client:
            service = AsyncClassifyService(
                client,
                api_key="test-key",
                base_url=BASE_URL,
            )
            return await service.classify(b"document", ["invoice"])

    result = asyncio.run(run())
    assert result.choices[0].message.content == "invoice"


def test_classify_service_translates_http_error():
    with httpx2.Client(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(400, json={"error": {"message": "bad labels"}}),
        ),
    ) as client:
        service = ClassifyService(client, api_key="test-key", base_url=BASE_URL)
        with pytest.raises(UpstageAPIError, match="bad labels"):
            service.classify(b"document", ["invoice"])

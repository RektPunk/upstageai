import pytest
from pydantic import ValidationError

from upstageai.extract.models import (
    ExtractAsyncRequest,
    ExtractChunking,
    ExtractRequest,
    ExtractResponse,
)

MESSAGES = [
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,AA=="},
            },
        ],
    },
]


def test_extract_request_requires_schema_and_serializes_alias():
    with pytest.raises(ValidationError):
        ExtractRequest.model_validate(
            {
                "messages": MESSAGES,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x"},
                },
            },
        )

    request = ExtractRequest.model_validate(
        {
            "messages": MESSAGES,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": {"type": "object"}},
            },
            "confidence": True,
        },
    )

    payload = request.model_dump(exclude_none=True, by_alias=True)
    assert payload["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert payload["confidence"] is True


def test_extract_async_request_defaults():
    request = ExtractAsyncRequest()

    assert request.model == "information-extract"
    assert request.location is False
    assert request.chunking is None


def test_extract_chunking_requires_positive_pages():
    with pytest.raises(ValidationError):
        ExtractChunking(pages_per_chunk=0)


def test_extract_response_content_property(extract_payload):
    response = ExtractResponse.model_validate(extract_payload)

    assert response.content == '{"name": "John"}'
    assert response.usage is not None
    assert response.usage.total_tokens == 5

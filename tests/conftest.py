import json

import pytest


@pytest.fixture
def response_payload():
    return {
        "id": "resp-test",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "solar-pro-4",
        "output": [
            {"type": "reasoning", "id": "rs-test", "summary": []},
            {
                "type": "message",
                "id": "msg-test",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Hello", "annotations": []},
                ],
            },
        ],
        "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    }


@pytest.fixture
def parse_payload():
    return {
        "api": "document-digitization",
        "model": "document-parse",
        "elements": [
            {
                "id": 1,
                "category": "paragraph",
                "page": 1,
                "content": {
                    "text": "Hello",
                    "html": "<p>Hello</p>",
                    "markdown": "Hello",
                },
                "coordinates": [{"x": 0.1, "y": 0.2}],
            },
            {
                "id": 2,
                "category": "table",
                "page": 1,
                "content": {"text": "A B"},
                "nested_elements": [
                    {
                        "nested_id": 1,
                        "category": "table_cell",
                        "sub_category": "header",
                    },
                ],
            },
        ],
        "content": {
            "text": "Hello",
            "html": "<p>Hello</p>",
            "markdown": "Hello",
        },
        "usage": {"pages": 1, "standard": [1], "enhanced": []},
    }


@pytest.fixture
def extract_payload():
    return {
        "id": "extract-test",
        "object": "information-extraction",
        "created": 1,
        "model": "information-extract",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": '{"name": "John"}'},
                "finish_reason": "stop",
            },
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


@pytest.fixture
def sse_event():
    """Build one Responses API server-sent event as raw SSE text."""

    def encode(event_type: str, **data) -> str:
        payload = {"type": event_type, **data}
        return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"

    return encode

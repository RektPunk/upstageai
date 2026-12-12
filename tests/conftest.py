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
def sse_event():
    """Build one Responses API server-sent event as raw SSE text."""

    def encode(event_type: str, **data) -> str:
        payload = {"type": event_type, **data}
        return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"

    return encode

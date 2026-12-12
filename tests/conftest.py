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


@pytest.fixture
def classify_payload():
    return {
        "id": "dc-test",
        "object": "chat.completion",
        "created": 1,
        "model": "document-classify",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "invoice"},
            },
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }


@pytest.fixture
def embedding_payload():
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
        ],
        "model": "solar-embedding-2-query",
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }


@pytest.fixture
def file_payload():
    return {
        "id": "file-test",
        "object": "file",
        "bytes": 3,
        "created_at": 1,
        "filename": "doc.txt",
        "purpose": "assistants",
    }


@pytest.fixture
def vector_store_payload():
    return {
        "id": "vs_test",
        "object": "vector_store",
        "created_at": 1,
        "name": "docs",
        "usage_bytes": 0,
        "file_counts": {
            "in_progress": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "total": 0,
        },
        "status": "completed",
        "last_active_at": 1,
        "metadata": {},
    }


@pytest.fixture
def vector_store_file_payload():
    return {
        "id": "file-test",
        "object": "vector_store.file",
        "created_at": 1,
        "vector_store_id": "vs_test",
        "status": "in_progress",
        "usage_bytes": 0,
        "chunking_strategy": {"type": "auto"},
        "attributes": None,
    }


@pytest.fixture
def file_batch_payload():
    return {
        "id": "vsfb_test",
        "object": "vector_store.files_batch",
        "created_at": 1,
        "vector_store_id": "vs_test",
        "status": "in_progress",
        "file_counts": {
            "in_progress": 1,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "total": 1,
        },
    }


@pytest.fixture
def search_payload():
    return {
        "object": "vector_store.search_results.page",
        "search_query": ["refund policy"],
        "data": [
            {
                "file_id": "file-test",
                "filename": "doc.txt",
                "score": 0.9,
                "attributes": {"source": "handbook"},
                "content": [{"type": "text", "text": "Refunds take five days."}],
            },
        ],
        "has_more": False,
        "next_page": None,
    }

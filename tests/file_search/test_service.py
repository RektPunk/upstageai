import asyncio
import json

import httpx2
import pytest

from upstageai.client import V2_BASE_URL
from upstageai.exceptions import UpstageAPIError
from upstageai.file_search.service import (
    AsyncFileSearchService,
    FileSearchService,
    FilesService,
)


def test_files_service_uses_v2_paths(file_payload):
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/v2/files" and request.method == "POST":
            assert request.headers["content-type"].startswith("multipart/form-data")
            assert b'name="file"' in request.content
            return httpx2.Response(200, json=file_payload)
        if request.url.path == "/v2/files":
            return httpx2.Response(
                200,
                json={
                    "object": "list",
                    "data": [file_payload],
                    "first_id": "file-test",
                    "last_id": "file-test",
                    "has_more": False,
                },
            )
        if request.method == "DELETE":
            return httpx2.Response(
                200,
                json={"id": "file-test", "object": "file", "deleted": True},
            )
        return httpx2.Response(200, json=file_payload)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = FilesService(client, api_key="test-key", base_url=V2_BASE_URL)
        uploaded = service.upload(b"abc")
        listed = service.list(limit=10, order="desc")
        retrieved = service.retrieve("file-test")
        deleted = service.delete("file-test")

    assert [call[1] for call in calls] == [
        "/v2/files",
        "/v2/files",
        "/v2/files/file-test",
        "/v2/files/file-test",
    ]
    assert uploaded.filename == "doc.txt"
    assert listed.data[0].id == "file-test"
    assert retrieved.bytes == 3
    assert deleted.deleted is True


def test_file_search_service_manages_vector_store_files_and_batches(
    vector_store_payload,
    vector_store_file_payload,
    file_batch_payload,
):
    calls = []

    def handler(request):
        path = request.url.path
        calls.append((request.method, path))
        if path == "/v2/vector_stores" and request.method == "POST":
            assert json.loads(request.content)["name"] == "docs"
            return httpx2.Response(200, json=vector_store_payload)
        if path == "/v2/vector_stores":
            return httpx2.Response(
                200,
                json={
                    "object": "list",
                    "data": [vector_store_payload],
                    "has_more": False,
                },
            )
        if path == "/v2/vector_stores/vs_test" and request.method == "POST":
            assert json.loads(request.content)["name"] == "renamed"
            return httpx2.Response(200, json=vector_store_payload)
        if path == "/v2/vector_stores/vs_test" and request.method == "DELETE":
            return httpx2.Response(
                200,
                json={
                    "id": "vs_test",
                    "object": "vector_store.deleted",
                    "deleted": True,
                },
            )
        if path == "/v2/vector_stores/vs_test":
            return httpx2.Response(200, json=vector_store_payload)
        if path == "/v2/vector_stores/vs_test/files" and request.method == "POST":
            assert json.loads(request.content)["file_id"] == "file-test"
            return httpx2.Response(200, json=vector_store_file_payload)
        if path == "/v2/vector_stores/vs_test/files":
            return httpx2.Response(
                200,
                json={
                    "object": "list",
                    "data": [vector_store_file_payload],
                    "has_more": False,
                },
            )
        if path == "/v2/vector_stores/vs_test/files/file-test":
            if request.method == "DELETE":
                return httpx2.Response(
                    200,
                    json={
                        "id": "file-test",
                        "object": "vector_store.file.deleted",
                        "deleted": True,
                    },
                )
            return httpx2.Response(200, json=vector_store_file_payload)
        if (
            path == "/v2/vector_stores/vs_test/file_batches"
            and request.method == "POST"
        ):
            assert json.loads(request.content)["file_ids"] == ["file-test"]
            return httpx2.Response(200, json=file_batch_payload)
        if path == "/v2/vector_stores/vs_test/file_batches/vsfb_test":
            return httpx2.Response(200, json=file_batch_payload)
        if path == "/v2/vector_stores/vs_test/file_batches/vsfb_test/files":
            return httpx2.Response(
                200,
                json={
                    "object": "list",
                    "data": [vector_store_file_payload],
                    "has_more": False,
                },
            )
        if path.endswith("/cancel"):
            return httpx2.Response(200, json=file_batch_payload)
        return httpx2.Response(404)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = FileSearchService(client, api_key="test-key", base_url=V2_BASE_URL)
        store = service.vector_stores.create(name="docs")
        stores = service.vector_stores.list()
        retrieved = service.vector_stores.retrieve("vs_test")
        modified = service.vector_stores.modify("vs_test", name="renamed")
        added = service.vector_stores.files.create("vs_test", file_id="file-test")
        files = service.vector_stores.files.list("vs_test")
        vector_file = service.vector_stores.files.retrieve("vs_test", "file-test")
        removed = service.vector_stores.files.delete("vs_test", "file-test")
        batch = service.vector_stores.file_batches.create(
            "vs_test",
            file_ids=["file-test"],
        )
        batch_retrieved = service.vector_stores.file_batches.retrieve(
            "vs_test",
            "vsfb_test",
        )
        batch_files = service.vector_stores.file_batches.list_files(
            "vs_test",
            "vsfb_test",
        )
        cancelled = service.vector_stores.file_batches.cancel("vs_test", "vsfb_test")
        deleted = service.vector_stores.delete("vs_test")

    assert store.name == "docs"
    assert stores.data[0].id == "vs_test"
    assert retrieved.id == "vs_test"
    assert modified.id == "vs_test"
    assert added.status == "in_progress"
    assert files.data[0].id == "file-test"
    assert vector_file.vector_store_id == "vs_test"
    assert removed.deleted is True
    assert batch.id == "vsfb_test"
    assert batch_retrieved.id == "vsfb_test"
    assert batch_files.data[0].id == "file-test"
    assert cancelled.status == "in_progress"
    assert deleted.deleted is True


def test_file_search_service_searches_and_generates_grounded_answers(
    search_payload,
    response_payload,
):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        body = json.loads(request.content)
        if request.url.path.endswith("/search"):
            assert body["query"] == "refund policy"
            assert body["max_num_results"] == 3
            return httpx2.Response(200, json=search_payload)
        if request.url.path == "/v2/responses":
            assert body["model"] == "solar-pro4"
            assert body["tools"] == [
                {"type": "file_search", "vector_store_ids": ["vs_test"]},
            ]
            return httpx2.Response(200, json=response_payload)
        return httpx2.Response(404)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        service = FileSearchService(client, api_key="test-key", base_url=V2_BASE_URL)
        results = service.search(
            "vs_test",
            query="refund policy",
            max_num_results=3,
        )
        answer = service.create_response(
            input="How long do refunds take?",
            tools=[{"type": "file_search", "vector_store_ids": ["vs_test"]}],
        )

    assert calls == [
        "/v2/vector_stores/vs_test/search",
        "/v2/responses",
    ]
    assert results.data[0].text == "Refunds take five days."
    assert answer.output_text == "Hello"


def test_async_file_search_service_searches(search_payload):
    async def run():
        def handler(request):
            assert request.url.path == "/v2/vector_stores/vs_test/search"
            return httpx2.Response(200, json=search_payload)

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler),
        ) as client:
            service = AsyncFileSearchService(
                client,
                api_key="test-key",
                base_url=V2_BASE_URL,
            )
            return await service.search("vs_test", query="refund policy")

    results = asyncio.run(run())
    assert results.search_query == ["refund policy"]


def test_file_search_service_translates_http_error():
    with httpx2.Client(
        transport=httpx2.MockTransport(
            lambda _: httpx2.Response(
                404, json={"error": {"message": "missing store"}}
            ),
        ),
    ) as client:
        service = FileSearchService(client, api_key="test-key", base_url=V2_BASE_URL)
        with pytest.raises(UpstageAPIError, match="missing store"):
            service.search("vs_missing", query="anything")

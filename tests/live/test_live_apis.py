import asyncio
import contextlib
import json
import os
import time

import pytest

from upstageai import AsyncUpstage, ResponsesRequest, Upstage
from upstageai.exceptions import UpstageAPIError

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("UPSTAGE_API_KEY") or not os.getenv("UPSTAGE_LIVE_TESTS"),
        reason="set UPSTAGE_API_KEY to run live API tests",
    ),
]

_TERMINAL_EVENTS = {
    "response.completed",
    "response.incomplete",
    "response.failed",
}
_EXTRACT_TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELED"}
_PARSE_TERMINAL = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELED", "DONE"}
_INDEX_TERMINAL = {"completed", "failed", "cancelled"}
_INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"},
        "total": {"type": "number"},
    },
    "required": ["vendor", "total"],
}


def _markdown_text(result) -> str:
    return "\n".join(
        element.content.markdown or ""
        for element in result.elements
        if element.content is not None
    )


def _wait_for_extract_job(client, job_id: str, *, attempts: int = 12):
    job = None
    for _ in range(attempts):
        job = client.extract.retrieve_job(job_id, with_result=True)
        if job.status in _EXTRACT_TERMINAL:
            return job
        time.sleep(5)
    return job


def _wait_for_parse_request(client, request_id: str, *, attempts: int = 90):
    request = None
    for _ in range(attempts):
        request = client.parse.retrieve_async_request(request_id)
        if request.status.upper() in _PARSE_TERMINAL:
            return request
        time.sleep(2)
    return request


def _wait_for_vector_file(
    client,
    store_id: str,
    file_id: str,
    *,
    attempts: int = 90,
):
    vector_file = None
    for _ in range(attempts):
        vector_file = client.file_search.vector_stores.files.retrieve(
            store_id,
            file_id,
        )
        if (vector_file.status or "").lower() in _INDEX_TERMINAL:
            return vector_file
        time.sleep(2)
    return vector_file


def _delete_vector_store(client, store_id: str) -> None:
    for _ in range(10):
        try:
            client.file_search.vector_stores.delete(store_id)
            return
        except UpstageAPIError as exc:
            if exc.status_code != 409:
                raise
            time.sleep(2)


def test_generate_live() -> None:
    request = ResponsesRequest(
        input="Reply with exactly: pong",
        max_output_tokens=64,
        temperature=0,
    )

    with Upstage() as client:
        response = client.generate.create_response(request)
        assert response.output_text.strip()

        events = list(client.generate.stream_response(request))
        assert events[-1].type in _TERMINAL_EVENTS
        assert "".join(
            event.delta or ""
            for event in events
            if event.type == "response.output_text.delta"
        ).strip()


def test_generate_async_live() -> None:
    async def run() -> None:
        request = ResponsesRequest(
            input="Reply with exactly: pong",
            max_output_tokens=64,
            temperature=0,
        )
        async with AsyncUpstage() as client:
            response = await client.generate.create_response(request)
            assert response.output_text.strip()

            deltas: list[str] = []
            terminal = None
            async for event in client.generate.stream_response(request):
                if event.type == "response.output_text.delta":
                    deltas.append(event.delta or "")
                terminal = event.type
            assert terminal in _TERMINAL_EVENTS
            assert "".join(deltas).strip()

    asyncio.run(run())


def test_embed_live() -> None:
    with Upstage() as client:
        result = client.embed.embed(["hello", "world"])

    assert len(result.vectors) == 2
    assert all(result.vectors)
    assert len({len(vector) for vector in result.vectors}) == 1


def test_embed_async_live() -> None:
    async def run():
        async with AsyncUpstage() as client:
            return await client.embed.embed(["hello", "world"])

    result = asyncio.run(run())
    assert len(result.vectors) == 2
    assert all(result.vectors)
    assert len({len(vector) for vector in result.vectors}) == 1


def test_classify_live(invoice_pdf: bytes) -> None:
    labels = ["invoice", "receipt", "purchase order"]
    with Upstage() as client:
        result = client.classify.classify(invoice_pdf, labels)

    assert result.label in labels


def test_classify_async_live(invoice_pdf: bytes) -> None:
    labels = ["invoice", "receipt", "purchase order"]

    async def run():
        async with AsyncUpstage() as client:
            return await client.classify.classify(invoice_pdf, labels)

    result = asyncio.run(run())
    assert result.label in labels


def test_extract_live(invoice_pdf: bytes) -> None:
    with Upstage() as client:
        result = client.extract.extract(invoice_pdf, _INVOICE_SCHEMA)

    assert result.content is not None
    parsed = json.loads(result.content)
    assert parsed["vendor"]
    assert parsed["total"] == 42


def test_extract_async_live(invoice_pdf: bytes) -> None:
    async def run():
        async with AsyncUpstage() as client:
            return await client.extract.extract(invoice_pdf, _INVOICE_SCHEMA)

    result = asyncio.run(run())
    assert result.content is not None
    parsed = json.loads(result.content)
    assert parsed["vendor"]
    assert parsed["total"] == 42


@pytest.mark.xfail(
    reason="Upstage async extraction jobs have been stuck in CREATED",
    strict=False,
)
def test_extract_async_job_live(invoice_pdf: bytes) -> None:
    with Upstage() as client:
        try:
            created = client.extract.create_async_job([invoice_pdf], _INVOICE_SCHEMA)
        except UpstageAPIError as exc:
            pytest.xfail(f"job creation failed with HTTP {exc.status_code}")

        job = _wait_for_extract_job(client, created.job_id)
        if job is None or job.status not in _EXTRACT_TERMINAL:
            status = None if job is None else job.status
            pytest.xfail(f"job did not finish; last status was {status}")
        if job.status != "COMPLETED":
            pytest.xfail(f"job ended with {job.status}: {job.error_message}")

        assert job.batches
        assert job.batches[0].result is not None
        assert job.batches[0].result.content


def test_parse_live(invoice_pdf: bytes) -> None:
    with Upstage() as client:
        result = client.parse.parse(invoice_pdf, {"output_formats": ["markdown"]})

    assert result.elements
    assert "INVOICE" in _markdown_text(result).upper()


def test_parse_async_live(invoice_pdf: bytes) -> None:
    async def run():
        async with AsyncUpstage() as client:
            return await client.parse.parse(
                invoice_pdf,
                {"output_formats": ["markdown"]},
            )

    result = asyncio.run(run())
    assert result.elements
    assert "INVOICE" in _markdown_text(result).upper()


def test_parse_async_request_live(invoice_pdf: bytes) -> None:
    with Upstage() as client:
        created = client.parse.create_async_request(
            invoice_pdf,
            {"output_formats": ["markdown"]},
        )
        try:
            listing = client.parse.list_async_requests()
            assert any(request.id == created.request_id for request in listing.requests)

            request = _wait_for_parse_request(client, created.request_id)
            assert request is not None
            assert request.status.upper() in {"COMPLETED", "PARTIALLY_COMPLETED"}
            assert request.batches

            results = [
                client.parse.download_result(batch.download_url)
                for batch in request.batches
                if batch.download_url
            ]
            assert results
            assert any(_markdown_text(result).strip() for result in results)
        finally:
            deleted = client.parse.delete_async_request(created.request_id)
            assert deleted.deleted is True


def test_file_search_live(text_documents: tuple) -> None:
    handbook, faq = text_documents

    with Upstage() as client:
        service = client.file_search
        uploaded = []
        store = None
        try:
            file_a = service.files.upload(handbook)
            uploaded.append(file_a)
            file_b = service.files.upload(faq)
            uploaded.append(file_b)

            assert service.files.retrieve(file_a.id).id == file_a.id
            assert any(
                file.id == file_a.id for file in service.files.list(limit=20).data
            )

            store = service.vector_stores.create(
                name=f"upstageai-live-{os.getpid()}",
            )
            assert service.vector_stores.retrieve(store.id).id == store.id
            assert any(
                item.id == store.id
                for item in service.vector_stores.list(limit=20).data
            )
            renamed = f"{store.name}-renamed"
            assert service.vector_stores.modify(store.id, name=renamed).name == renamed

            created = service.vector_stores.files.create(
                store.id,
                file_id=file_a.id,
            )
            assert created.status in {"in_progress", "completed"}

            batch = service.vector_stores.file_batches.create(
                store.id,
                file_ids=[file_b.id],
            )
            assert (
                service.vector_stores.file_batches.retrieve(store.id, batch.id).id
                == batch.id
            )
            assert any(
                file.id == file_b.id
                for file in service.vector_stores.file_batches.list_files(
                    store.id,
                    batch.id,
                ).data
            )

            indexed = [
                _wait_for_vector_file(client, store.id, file.id)
                for file in (file_a, file_b)
            ]

            assert all(
                file is not None and (file.status or "").lower() == "completed"
                for file in indexed
            )
            assert {
                file.id
                for file in service.vector_stores.files.list(
                    store.id,
                    limit=20,
                ).data
            } >= {file_a.id, file_b.id}

            results = service.search(
                store.id,
                query="How long do refunds take?",
                max_num_results=5,
            )
            assert results.data
            assert (
                "five business days"
                in " ".join(result.text for result in results.data).lower()
            )

            answer = service.create_response(
                input="How long do refunds take?",
                tools=[{"type": "file_search", "vector_store_ids": [store.id]}],
            )
            lower_answer = answer.output_text.lower()
            assert lower_answer.strip()
            assert "five" in lower_answer or "5" in lower_answer
        finally:
            if store is not None:
                _delete_vector_store(client, store.id)
            for file in uploaded:
                with contextlib.suppress(UpstageAPIError):
                    service.files.delete(file.id)


def test_file_search_async_live(text_documents: tuple) -> None:
    handbook = text_documents[0]

    async def run() -> None:
        async with AsyncUpstage() as client:
            service = client.file_search
            uploaded = None
            store = None
            try:
                uploaded = await service.files.upload(handbook)
                store = await service.vector_stores.create(
                    name=f"upstageai-live-async-{os.getpid()}",
                )
                await service.vector_stores.files.create(
                    store.id,
                    file_id=uploaded.id,
                )

                indexed = None
                for _ in range(90):
                    indexed = await service.vector_stores.files.retrieve(
                        store.id,
                        uploaded.id,
                    )
                    if (indexed.status or "").lower() in _INDEX_TERMINAL:
                        break
                    await asyncio.sleep(2)
                assert indexed is not None
                assert (indexed.status or "").lower() == "completed"

                results = await service.search(
                    store.id,
                    query="How long do refunds take?",
                    max_num_results=5,
                )
                assert results.data

                answer = await service.create_response(
                    input="How long do refunds take?",
                    tools=[
                        {
                            "type": "file_search",
                            "vector_store_ids": [store.id],
                        },
                    ],
                )
                assert answer.output_text.strip()
            finally:
                if store is not None:
                    for _ in range(10):
                        try:
                            await service.vector_stores.delete(store.id)
                            break
                        except UpstageAPIError as exc:
                            if exc.status_code != 409:
                                raise
                            await asyncio.sleep(2)
                if uploaded is not None:
                    with contextlib.suppress(UpstageAPIError):
                        await service.files.delete(uploaded.id)

    asyncio.run(run())

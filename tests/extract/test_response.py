import httpx2
import pytest

from upstageai.exceptions import UpstageResponseError
from upstageai.extract.models import ExtractResponse
from upstageai.extract.response import (
    parse_extract_response,
    parse_job_created_response,
    parse_job_list_response,
    parse_job_response,
)


def test_parse_extract_response_returns_typed_object(extract_payload):
    result = parse_extract_response(httpx2.Response(200, json=extract_payload))

    assert isinstance(result, ExtractResponse)
    assert result.content == '{"name": "John"}'
    assert result.usage is not None
    assert result.usage.total_tokens == 5


def test_parse_job_responses_return_typed_objects(extract_payload):
    created = parse_job_created_response(
        httpx2.Response(200, json={"job_id": "job-1", "status": "CREATED"}),
    )
    job = parse_job_response(
        httpx2.Response(
            200,
            json={
                "job_id": "job-1",
                "status": "COMPLETED",
                "batches": [{"id": 0, "result": extract_payload}],
            },
        ),
    )
    jobs = parse_job_list_response(
        httpx2.Response(
            200,
            json={"total_count": 1, "items": [{"job_id": "job-1", "status": "DONE"}]},
        ),
    )

    assert created.job_id == "job-1"
    assert job.batches[0].batch_id == "0"
    assert job.batches[0].result is not None
    assert job.batches[0].result.content == '{"name": "John"}'
    assert jobs.items[0].job_id == "job-1"


def test_parse_job_response_reads_batch_failures():
    job = parse_job_response(
        httpx2.Response(
            200,
            json={
                "job_id": "job-1",
                "status": "FAILED",
                "error_message": "Internal Server Error",
                "batches": [
                    {
                        "id": 0,
                        "file_name": "invoice.pdf",
                        "status": "FAILED",
                        "failure_message": "Internal Server Error",
                        "failed_at": "2026-01-01T00:00:00+00:00",
                    },
                ],
            },
        ),
    )

    batch = job.batches[0]
    assert job.error_message == "Internal Server Error"
    assert batch.file_name == "invoice.pdf"
    assert batch.failure_message == "Internal Server Error"
    assert batch.failed_at == "2026-01-01T00:00:00+00:00"


@pytest.mark.parametrize(
    "parser",
    [
        parse_extract_response,
        parse_job_created_response,
        parse_job_response,
        parse_job_list_response,
    ],
)
def test_extract_responses_reject_invalid_json(parser):
    with pytest.raises(UpstageResponseError, match="Invalid"):
        parser(httpx2.Response(200, text="not json"))


def test_extract_responses_reject_missing_required_fields():
    with pytest.raises(UpstageResponseError, match="Invalid"):
        parse_extract_response(httpx2.Response(200, json={"id": "extract-test"}))

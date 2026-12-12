import httpx2
import pytest

from upstageai.exceptions import UpstageResponseError
from upstageai.parse.models import ParseResponse
from upstageai.parse.response import (
    parse_async_bulk_delete_response,
    parse_async_created_response,
    parse_async_delete_response,
    parse_async_request_list_response,
    parse_async_request_response,
    parse_document_response,
)


def test_parse_document_response_returns_typed_object(parse_payload):
    result = parse_document_response(httpx2.Response(200, json=parse_payload))

    assert isinstance(result, ParseResponse)
    assert result.elements[0].content is not None
    assert result.elements[0].content.text == "Hello"


def test_parse_async_responses_return_typed_objects():
    created = parse_async_created_response(
        httpx2.Response(200, json={"request_id": "req-1"}),
    )
    status = parse_async_request_response(
        httpx2.Response(200, json={"id": "req-1", "status": "COMPLETED"}),
    )
    listed = parse_async_request_list_response(
        httpx2.Response(200, json={"requests": [{"id": "req-1", "status": "DONE"}]}),
    )
    deleted = parse_async_delete_response(
        httpx2.Response(200, json={"id": "req-1", "deleted": True}),
    )
    bulk = parse_async_bulk_delete_response(
        httpx2.Response(
            200,
            json={"results": [{"request_id": "req-1", "deleted": True}]},
        ),
    )

    assert created.request_id == "req-1"
    assert status.batches == []
    assert listed.requests[0].id == "req-1"
    assert deleted.deleted is True
    assert bulk.results[0].request_id == "req-1"


@pytest.mark.parametrize(
    "parser",
    [
        parse_document_response,
        parse_async_created_response,
        parse_async_request_response,
        parse_async_request_list_response,
        parse_async_delete_response,
        parse_async_bulk_delete_response,
    ],
)
def test_parse_responses_reject_invalid_json(parser):
    with pytest.raises(UpstageResponseError, match="Invalid"):
        parser(httpx2.Response(200, text="not json"))


def test_parse_responses_reject_missing_required_fields():
    with pytest.raises(UpstageResponseError, match="Invalid"):
        parse_async_created_response(httpx2.Response(200, json={}))

    with pytest.raises(UpstageResponseError, match="Invalid"):
        parse_async_delete_response(httpx2.Response(200, json={"id": "req-1"}))

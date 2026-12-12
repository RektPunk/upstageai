import json

import httpx2
import pytest

from upstageai.exceptions import UpstageResponseError
from upstageai.generate.models import ResponseObject
from upstageai.generate.response import parse_response, parse_stream_event
from upstageai.generate.sse import ServerSentEvent


def test_parse_response_returns_typed_object(response_payload):
    result = parse_response(httpx2.Response(200, json=response_payload))

    assert isinstance(result, ResponseObject)
    assert result.output_text == "Hello"
    assert result.usage is not None
    assert result.usage.total_tokens == 3


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, text="<html>not json</html>"),
        httpx2.Response(200, json={"object": "response"}),
        httpx2.Response(200, json=[]),
    ],
)
def test_parse_response_rejects_invalid_payloads(response):
    with pytest.raises(UpstageResponseError, match="Invalid response object"):
        parse_response(response)


def test_parse_stream_event_returns_typed_event():
    event = ServerSentEvent(
        data=json.dumps({"type": "response.output_text.delta", "delta": "Hi"}),
    )

    parsed = parse_stream_event(event)

    assert parsed.type == "response.output_text.delta"
    assert parsed.delta == "Hi"


def test_parse_stream_event_allows_extra_fields():
    event = ServerSentEvent(
        data=json.dumps(
            {
                "type": "response.completed",
                "sequence_number": 3,
                "response": {"id": "resp-test", "output": []},
                "future_field": "ignored",
            },
        ),
    )

    parsed = parse_stream_event(event)

    assert parsed.type == "response.completed"
    assert parsed.response is not None
    assert parsed.response.id == "resp-test"


def test_parse_stream_event_rejects_invalid_json():
    event = ServerSentEvent(data="not json")

    with pytest.raises(
        UpstageResponseError,
        match="Invalid response stream event",
    ):
        parse_stream_event(event)

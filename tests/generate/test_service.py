import asyncio
import json

import httpx2
import pytest

from upstageai.exceptions import UpstageAPIError
from upstageai.generate.service import AsyncGenerateService, GenerateService

BASE_URL = "https://api.upstage.ai/v1"
COMPLETED_RESPONSE = {
    "id": "resp-test",
    "object": "response",
    "status": "completed",
    "output": [],
}


def test_create_response_posts_payload_and_returns_parsed_response(response_payload):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx2.Response(200, json=response_payload)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client:
        service = GenerateService(
            http_client,
            api_key="test-key",
            base_url=f"{BASE_URL}/",
        )
        result = service.create_response({"input": "Hi"})

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/responses"
    assert request.headers["authorization"] == "Bearer test-key"
    assert json.loads(request.content) == {
        "model": "solar-pro-4",
        "input": "Hi",
        "temperature": 1.0,
        "top_p": 1.0,
        "stream": False,
    }
    assert result.output_text == "Hello"


def test_create_response_rejects_streaming_requests():
    def handler(request):
        raise AssertionError("the request should not be sent")

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client:
        service = GenerateService(
            http_client,
            api_key="test-key",
            base_url=BASE_URL,
        )

        with pytest.raises(ValueError, match="stream_response"):
            service.create_response({"input": "Hi", "stream": True})


def test_create_response_raises_api_error():
    def handler(request):
        return httpx2.Response(429, json={"error": {"message": "slow down"}})

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client:
        service = GenerateService(
            http_client,
            api_key="test-key",
            base_url=BASE_URL,
        )

        with pytest.raises(UpstageAPIError, match="slow down") as error:
            service.create_response({"input": "Hi"})

    assert error.value.status_code == 429
    assert error.value.body == {"error": {"message": "slow down"}}


def test_stream_response_yields_events_until_terminal_event(sse_event):
    stream_body = (
        sse_event("response.created", sequence_number=1)
        + sse_event(
            "response.output_text.delta",
            sequence_number=2,
            delta="Hi",
        )
        + sse_event(
            "response.completed",
            sequence_number=3,
            response=COMPLETED_RESPONSE,
        )
        + sse_event(
            "response.output_text.delta",
            sequence_number=4,
            delta="ignored",
        )
    )
    request_bodies = []

    def handler(request):
        request_bodies.append(json.loads(request.content))
        return httpx2.Response(200, text=stream_body)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client:
        service = GenerateService(
            http_client,
            api_key="test-key",
            base_url=BASE_URL,
        )
        events = list(service.stream_response({"input": "Hi"}))

    assert [event.type for event in events] == [
        "response.created",
        "response.output_text.delta",
        "response.completed",
    ]
    assert events[1].delta == "Hi"
    assert request_bodies == [
        {
            "model": "solar-pro-4",
            "input": "Hi",
            "temperature": 1.0,
            "top_p": 1.0,
            "stream": True,
        },
    ]


@pytest.mark.parametrize("terminal_type", ["response.incomplete", "response.failed"])
def test_stream_response_stops_at_each_terminal_event(sse_event, terminal_type):
    def handler(request):
        return httpx2.Response(
            200,
            text=sse_event(terminal_type, sequence_number=1),
        )

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client:
        service = GenerateService(
            http_client,
            api_key="test-key",
            base_url=BASE_URL,
        )
        events = list(service.stream_response({"input": "Hi"}))

    assert [event.type for event in events] == [terminal_type]


def test_stream_response_raises_api_error():
    def handler(request):
        return httpx2.Response(500, text="server exploded")

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as http_client:
        service = GenerateService(
            http_client,
            api_key="test-key",
            base_url=BASE_URL,
        )

        with pytest.raises(UpstageAPIError, match="server exploded"):
            list(service.stream_response({"input": "Hi"}))


def test_async_service_creates_and_streams_responses(response_payload, sse_event):
    stream_body = sse_event(
        "response.output_text.delta",
        sequence_number=1,
        delta="Hi",
    ) + sse_event(
        "response.completed",
        sequence_number=2,
        response=COMPLETED_RESPONSE,
    )
    request_bodies = []

    async def handler(request):
        body = json.loads(request.content)
        request_bodies.append(body)
        if body["stream"]:
            return httpx2.Response(200, text=stream_body)
        return httpx2.Response(200, json=response_payload)

    async def run():
        transport = httpx2.MockTransport(handler)
        async with httpx2.AsyncClient(transport=transport) as http_client:
            service = AsyncGenerateService(
                http_client,
                api_key="test-key",
                base_url=BASE_URL,
            )
            result = await service.create_response({"input": "Hi"})
            events = [event async for event in service.stream_response({"input": "Hi"})]
            return result, events

    result, events = asyncio.run(run())

    assert result.output_text == "Hello"
    assert [event.type for event in events] == [
        "response.output_text.delta",
        "response.completed",
    ]
    assert [body["stream"] for body in request_bodies] == [False, True]


def test_async_create_response_rejects_streaming_requests():
    async def handler(request):
        raise AssertionError("the request should not be sent")

    async def run():
        transport = httpx2.MockTransport(handler)
        async with httpx2.AsyncClient(transport=transport) as http_client:
            service = AsyncGenerateService(
                http_client,
                api_key="test-key",
                base_url=BASE_URL,
            )

            with pytest.raises(ValueError, match="stream_response"):
                await service.create_response({"input": "Hi", "stream": True})

    asyncio.run(run())


def test_async_create_response_raises_api_error():
    async def handler(request):
        return httpx2.Response(401, json={"message": "invalid key"})

    async def run():
        transport = httpx2.MockTransport(handler)
        async with httpx2.AsyncClient(transport=transport) as http_client:
            service = AsyncGenerateService(
                http_client,
                api_key="test-key",
                base_url=BASE_URL,
            )

            with pytest.raises(UpstageAPIError, match="invalid key") as error:
                await service.create_response({"input": "Hi"})

        return error.value

    error = asyncio.run(run())

    assert error.status_code == 401


def test_async_stream_response_raises_api_error():
    async def handler(request):
        return httpx2.Response(503, text="unavailable")

    async def run():
        transport = httpx2.MockTransport(handler)
        async with httpx2.AsyncClient(transport=transport) as http_client:
            service = AsyncGenerateService(
                http_client,
                api_key="test-key",
                base_url=BASE_URL,
            )

            with pytest.raises(UpstageAPIError, match="unavailable"):
                async for _ in service.stream_response({"input": "Hi"}):
                    pass

    asyncio.run(run())

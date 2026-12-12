import httpx2

from upstageai.exceptions import UpstageResponseError
from upstageai.generate.models import (
    ResponseObject,
    StreamEvent,
)
from upstageai.generate.sse import ServerSentEvent


def parse_response(response: httpx2.Response) -> ResponseObject:
    """Validate a non-streaming HTTP response as a Responses object."""
    try:
        return ResponseObject.model_validate_json(response.content)
    except (ValueError, TypeError) as exc:
        msg = "Invalid response object"
        raise UpstageResponseError(msg) from exc


def parse_stream_event(sse_event: ServerSentEvent) -> StreamEvent:
    """Validate one server-sent event from the Responses API."""
    try:
        return StreamEvent.model_validate_json(sse_event.data)
    except (TypeError, ValueError) as exc:
        msg = f"Invalid response stream event: {sse_event.data!r}"
        raise UpstageResponseError(msg) from exc

import httpx2
from pydantic import BaseModel

from upstageai.exceptions import UpstageResponseError
from upstageai.parse.models import (
    ParseAsyncBulkDeleteResult,
    ParseAsyncDeleteResult,
    ParseAsyncRequest,
    ParseAsyncRequestCreated,
    ParseAsyncRequestList,
    ParseResponse,
)


def _parse[ModelT: BaseModel](
    model: type[ModelT],
    response: httpx2.Response,
    label: str,
) -> ModelT:
    try:
        return model.model_validate_json(response.content)
    except (TypeError, ValueError) as exc:
        msg = f"Invalid {label} response"
        raise UpstageResponseError(msg) from exc


def parse_document_response(response: httpx2.Response) -> ParseResponse:
    """Validate a Document Parse response."""
    return _parse(ParseResponse, response, "document parse")


def parse_async_created_response(
    response: httpx2.Response,
) -> ParseAsyncRequestCreated:
    """Validate an async parse request creation response."""
    return _parse(ParseAsyncRequestCreated, response, "async parse creation")


def parse_async_request_response(response: httpx2.Response) -> ParseAsyncRequest:
    """Validate an async parse request status response."""
    return _parse(ParseAsyncRequest, response, "async parse request")


def parse_async_request_list_response(
    response: httpx2.Response,
) -> ParseAsyncRequestList:
    """Validate an async parse request list response."""
    return _parse(ParseAsyncRequestList, response, "async parse request list")


def parse_async_delete_response(
    response: httpx2.Response,
) -> ParseAsyncDeleteResult:
    """Validate a single async parse deletion response."""
    return _parse(ParseAsyncDeleteResult, response, "async parse deletion")


def parse_async_bulk_delete_response(
    response: httpx2.Response,
) -> ParseAsyncBulkDeleteResult:
    """Validate a bulk async parse deletion response."""
    return _parse(ParseAsyncBulkDeleteResult, response, "async parse bulk deletion")

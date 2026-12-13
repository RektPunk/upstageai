import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx2

from upstageai._multipart import FileInput, open_multipart_file
from upstageai._utils import form_for, payload_for
from upstageai.exceptions import raise_for_api_error
from upstageai.parse.models import (
    ParseAsyncBulkDeleteResult,
    ParseAsyncDeleteResult,
    ParseAsyncRequest,
    ParseAsyncRequestCreated,
    ParseAsyncRequestList,
    ParseRequest,
    ParseResponse,
)
from upstageai.parse.response import (
    parse_async_bulk_delete_response,
    parse_async_created_response,
    parse_async_delete_response,
    parse_async_request_list_response,
    parse_async_request_response,
    parse_document_response,
)

_JSON_FIELDS = ("output_formats", "base64_encoding", "exclude_categories")


def _parse_form(request: ParseRequest | Mapping[str, Any] | None) -> dict[str, str]:
    payload = payload_for(ParseRequest, request)
    for key in _JSON_FIELDS:
        if key in payload:
            payload[key] = json.dumps(payload[key])
    return form_for(payload)


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


class ParseService:
    """Synchronous Document Parse API, including async request management."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def parse(
        self,
        document: FileInput,
        request: ParseRequest | Mapping[str, Any] | None = None,
    ) -> ParseResponse:
        """Parse one document synchronously."""
        with open_multipart_file(document, "document") as document_file:
            response = self._client.post(
                f"{self._base_url}/document-digitization",
                data=_parse_form(request),
                files={"document": document_file},
                headers=_auth_headers(self._api_key),
            )
            raise_for_api_error(response)
        return parse_document_response(response)

    def create_async_request(
        self,
        document: FileInput,
        request: ParseRequest | Mapping[str, Any] | None = None,
    ) -> ParseAsyncRequestCreated:
        """Submit a document for asynchronous parsing."""
        with open_multipart_file(document, "document") as document_file:
            response = self._client.post(
                f"{self._base_url}/document-digitization/async",
                data=_parse_form(request),
                files={"document": document_file},
                headers=_auth_headers(self._api_key),
            )
            raise_for_api_error(response)
        return parse_async_created_response(response)

    def retrieve_async_request(self, request_id: str) -> ParseAsyncRequest:
        """Retrieve the status and batch download URLs for an async request."""
        response = self._client.get(
            f"{self._base_url}/document-digitization/requests/{request_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_async_request_response(response)

    def list_async_requests(self) -> ParseAsyncRequestList:
        """List all async parse requests."""
        response = self._client.get(
            f"{self._base_url}/document-digitization/requests",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_async_request_list_response(response)

    def delete_async_request(self, request_id: str) -> ParseAsyncDeleteResult:
        """Delete one async parse request and its results."""
        response = self._client.delete(
            f"{self._base_url}/document-digitization/requests/{request_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_async_delete_response(response)

    def delete_async_requests(
        self,
        request_ids: Sequence[str],
    ) -> ParseAsyncBulkDeleteResult:
        """Delete up to 100 async parse requests in one call."""
        response = self._client.post(
            f"{self._base_url}/document-digitization/requests/delete",
            json={"request_ids": list(request_ids)},
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_async_bulk_delete_response(response)

    def download_result(self, download_url: str) -> ParseResponse:
        """Download one batch result using a pre-signed URL."""
        request = self._client.build_request("GET", download_url)
        request.headers.pop("Authorization", None)
        response = self._client.send(request, follow_redirects=True)
        raise_for_api_error(response)
        return parse_document_response(response)


class AsyncParseService:
    """Asynchronous Document Parse API, including async request management."""

    def __init__(
        self,
        client: httpx2.AsyncClient,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    async def parse(
        self,
        document: FileInput,
        request: ParseRequest | Mapping[str, Any] | None = None,
    ) -> ParseResponse:
        """Asynchronously parse one document."""
        with open_multipart_file(document, "document") as document_file:
            response = await self._client.post(
                f"{self._base_url}/document-digitization",
                data=_parse_form(request),
                files={"document": document_file},
                headers=_auth_headers(self._api_key),
            )
            raise_for_api_error(response)
        return parse_document_response(response)

    async def create_async_request(
        self,
        document: FileInput,
        request: ParseRequest | Mapping[str, Any] | None = None,
    ) -> ParseAsyncRequestCreated:
        """Asynchronously submit a document for parsing."""
        with open_multipart_file(document, "document") as document_file:
            response = await self._client.post(
                f"{self._base_url}/document-digitization/async",
                data=_parse_form(request),
                files={"document": document_file},
                headers=_auth_headers(self._api_key),
            )
            raise_for_api_error(response)
        return parse_async_created_response(response)

    async def retrieve_async_request(self, request_id: str) -> ParseAsyncRequest:
        """Asynchronously retrieve an async request."""
        response = await self._client.get(
            f"{self._base_url}/document-digitization/requests/{request_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_async_request_response(response)

    async def list_async_requests(self) -> ParseAsyncRequestList:
        """Asynchronously list all async parse requests."""
        response = await self._client.get(
            f"{self._base_url}/document-digitization/requests",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_async_request_list_response(response)

    async def delete_async_request(self, request_id: str) -> ParseAsyncDeleteResult:
        """Asynchronously delete one async parse request."""
        response = await self._client.delete(
            f"{self._base_url}/document-digitization/requests/{request_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_async_delete_response(response)

    async def delete_async_requests(
        self,
        request_ids: Sequence[str],
    ) -> ParseAsyncBulkDeleteResult:
        """Asynchronously delete multiple async parse requests."""
        response = await self._client.post(
            f"{self._base_url}/document-digitization/requests/delete",
            json={"request_ids": list(request_ids)},
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_async_bulk_delete_response(response)

    async def download_result(self, download_url: str) -> ParseResponse:
        """Asynchronously download one batch result from a pre-signed URL."""
        request = self._client.build_request("GET", download_url)
        request.headers.pop("Authorization", None)
        response = await self._client.send(request, follow_redirects=True)
        raise_for_api_error(response)
        return parse_document_response(response)

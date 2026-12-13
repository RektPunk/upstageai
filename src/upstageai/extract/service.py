import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import httpx2

from upstageai._multipart import FileInput, image_data_url, open_multipart_files
from upstageai._utils import form_for, payload_for, query_for
from upstageai.exceptions import raise_for_api_error
from upstageai.extract.models import (
    ExtractAsyncRequest,
    ExtractChunking,
    ExtractImageContent,
    ExtractImageURL,
    ExtractJob,
    ExtractJobCreated,
    ExtractJobList,
    ExtractJSONSchema,
    ExtractMessage,
    ExtractRequest,
    ExtractResponse,
    ExtractResponseFormat,
)
from upstageai.extract.response import (
    parse_extract_response,
    parse_job_created_response,
    parse_job_list_response,
    parse_job_response,
)

LocationGranularity = Literal["element", "word", "all"]


def _request_for_document(
    document: FileInput,
    schema: Mapping[str, Any],
    *,
    schema_name: str,
    model: str,
    mode: Literal["standard", "enhanced"],
    location: bool,
    location_granularity: LocationGranularity,
    split: bool,
    confidence: bool,
    chunking: ExtractChunking | None,
) -> ExtractRequest:
    return ExtractRequest(
        model=model,
        messages=[
            ExtractMessage(
                content=[
                    ExtractImageContent(
                        image_url=ExtractImageURL(url=image_data_url(document)),
                    ),
                ],
            ),
        ],
        response_format=ExtractResponseFormat(
            json_schema=ExtractJSONSchema(
                name=schema_name,
                schema=dict(schema),
            ),
        ),
        mode=mode,
        location=location,
        location_granularity=location_granularity,
        split=split,
        confidence=confidence,
        chunking=chunking,
    )


def _async_schema(schema: Mapping[str, Any] | str, name: str) -> str:
    """Serialize a schema in the wrapper the async endpoint requires."""
    if isinstance(schema, str):
        try:
            parsed: Any = json.loads(schema)
        except ValueError as exc:
            msg = "schema must be a mapping or a JSON string"
            raise ValueError(msg) from exc
    else:
        parsed = dict(schema)

    if isinstance(parsed, Mapping) and parsed.get("type") == "json_schema":
        return json.dumps(parsed)

    return json.dumps(
        {
            "type": "json_schema",
            "json_schema": {"name": name, "schema": parsed},
        }
    )


def _async_form(
    schema: Mapping[str, Any] | str,
    request: ExtractAsyncRequest | Mapping[str, Any] | None,
    schema_name: str,
) -> dict[str, str]:
    payload = payload_for(ExtractAsyncRequest, request)
    if "chunking" in payload:
        payload["chunking"] = json.dumps(payload["chunking"])

    payload["schema"] = _async_schema(schema, schema_name)
    return form_for(payload)


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


class ExtractService:
    """Synchronous Universal Information Extraction API."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def create(
        self,
        request: ExtractRequest | Mapping[str, Any],
    ) -> ExtractResponse:
        """Create an extraction request with full control over the payload."""
        payload = payload_for(ExtractRequest, request)
        response = self._client.post(
            f"{self._base_url}/information-extraction",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_extract_response(response)

    def extract(
        self,
        document: FileInput,
        schema: Mapping[str, Any],
        *,
        schema_name: str = "document_schema",
        model: str = "information-extract",
        mode: Literal["standard", "enhanced"] = "standard",
        location: bool = False,
        location_granularity: LocationGranularity = "element",
        split: bool = False,
        confidence: bool = False,
        chunking: ExtractChunking | None = None,
    ) -> ExtractResponse:
        """Extract fields from a document using a JSON Schema."""
        request = _request_for_document(
            document,
            schema,
            schema_name=schema_name,
            model=model,
            mode=mode,
            location=location,
            location_granularity=location_granularity,
            split=split,
            confidence=confidence,
            chunking=chunking,
        )
        return self.create(request)

    def create_async_job(
        self,
        documents: Sequence[FileInput],
        schema: Mapping[str, Any] | str,
        request: ExtractAsyncRequest | Mapping[str, Any] | None = None,
        *,
        schema_name: str = "document_schema",
    ) -> ExtractJobCreated:
        """Submit multiple documents for asynchronous extraction."""
        data = _async_form(schema, request, schema_name)
        with open_multipart_files(documents, "document") as opened:
            files = [("documents", file) for file in opened]
            response = self._client.post(
                f"{self._base_url}/information-extraction/async",
                data=data,
                files=files,
                headers=_auth_headers(self._api_key),
            )
            raise_for_api_error(response)
        return parse_job_created_response(response)

    def retrieve_job(
        self,
        job_id: str,
        *,
        with_result: bool = False,
    ) -> ExtractJob:
        """Retrieve one extraction job, optionally including its results."""
        response = self._client.get(
            f"{self._base_url}/information-extraction/jobs/{job_id}",
            params=query_for(with_result=with_result),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_job_response(response)

    def list_jobs(
        self,
        *,
        limit: int | None = None,
        offset: int | None = None,
        status: str | None = None,
    ) -> ExtractJobList:
        """List extraction jobs with optional pagination and status filtering."""
        response = self._client.get(
            f"{self._base_url}/information-extraction/jobs",
            params=query_for(limit=limit, offset=offset, status=status),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_job_list_response(response)


class AsyncExtractService:
    """Asynchronous Universal Information Extraction API."""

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

    async def create(
        self,
        request: ExtractRequest | Mapping[str, Any],
    ) -> ExtractResponse:
        """Asynchronously create an extraction request."""
        payload = payload_for(ExtractRequest, request)
        response = await self._client.post(
            f"{self._base_url}/information-extraction",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_extract_response(response)

    async def extract(
        self,
        document: FileInput,
        schema: Mapping[str, Any],
        *,
        schema_name: str = "document_schema",
        model: str = "information-extract",
        mode: Literal["standard", "enhanced"] = "standard",
        location: bool = False,
        location_granularity: LocationGranularity = "element",
        split: bool = False,
        confidence: bool = False,
        chunking: ExtractChunking | None = None,
    ) -> ExtractResponse:
        """Asynchronously extract fields from a document using a JSON Schema."""
        request = _request_for_document(
            document,
            schema,
            schema_name=schema_name,
            model=model,
            mode=mode,
            location=location,
            location_granularity=location_granularity,
            split=split,
            confidence=confidence,
            chunking=chunking,
        )
        return await self.create(request)

    async def create_async_job(
        self,
        documents: Sequence[FileInput],
        schema: Mapping[str, Any] | str,
        request: ExtractAsyncRequest | Mapping[str, Any] | None = None,
        *,
        schema_name: str = "document_schema",
    ) -> ExtractJobCreated:
        """Asynchronously submit multiple documents for extraction."""
        data = _async_form(schema, request, schema_name)
        with open_multipart_files(documents, "document") as opened:
            files = [("documents", file) for file in opened]
            response = await self._client.post(
                f"{self._base_url}/information-extraction/async",
                data=data,
                files=files,
                headers=_auth_headers(self._api_key),
            )
            raise_for_api_error(response)
        return parse_job_created_response(response)

    async def retrieve_job(
        self,
        job_id: str,
        *,
        with_result: bool = False,
    ) -> ExtractJob:
        """Asynchronously retrieve one extraction job."""
        response = await self._client.get(
            f"{self._base_url}/information-extraction/jobs/{job_id}",
            params=query_for(with_result=with_result),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_job_response(response)

    async def list_jobs(
        self,
        *,
        limit: int | None = None,
        offset: int | None = None,
        status: str | None = None,
    ) -> ExtractJobList:
        """Asynchronously list extraction jobs."""
        response = await self._client.get(
            f"{self._base_url}/information-extraction/jobs",
            params=query_for(limit=limit, offset=offset, status=status),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_job_list_response(response)

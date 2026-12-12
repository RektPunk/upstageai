from collections.abc import Mapping
from typing import Any

import httpx2

from upstageai._multipart import FileInput, open_multipart_file
from upstageai._utils import payload_for, query_for
from upstageai.exceptions import raise_for_api_error
from upstageai.file_search.models import (
    AddFileRequest,
    FileBatch,
    FileBatchCreateRequest,
    FileDeleted,
    FileList,
    FileObject,
    SearchRequest,
    SearchResponse,
    VectorStore,
    VectorStoreCreateRequest,
    VectorStoreDeleted,
    VectorStoreFile,
    VectorStoreFileDeleted,
    VectorStoreFileList,
    VectorStoreList,
    VectorStoreModifyRequest,
)
from upstageai.file_search.response import (
    parse_file,
    parse_file_batch,
    parse_file_deleted,
    parse_file_list,
    parse_search,
    parse_vector_store,
    parse_vector_store_deleted,
    parse_vector_store_file,
    parse_vector_store_file_deleted,
    parse_vector_store_file_list,
    parse_vector_store_list,
)
from upstageai.generate.models import ResponseObject, ResponsesRequest
from upstageai.generate.response import parse_response


def _overrides(**kwargs: Any) -> dict[str, Any]:
    return {key: value for key, value in kwargs.items() if value is not None}


def _payload(
    model,
    request,
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    return payload_for(model, request, overrides)


def _grounded_payload(
    request: ResponsesRequest | Mapping[str, Any] | None,
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    """Default grounded answers to the model used by the v2 file-search API."""
    merged = dict(overrides)
    if request is None or isinstance(request, Mapping) and "model" not in request:
        merged.setdefault("model", "solar-pro4")
    return payload_for(ResponsesRequest, request, merged)


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


class FilesService:
    """Synchronous Files API (``/v2/files``)."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url

    def upload(self, file: FileInput) -> FileObject:
        """Upload a file for use in vector stores."""
        with open_multipart_file(file, "upload.txt", "text/plain") as opened:
            response = self._client.post(
                f"{self._base_url}/files",
                files={"file": opened},
                headers=_auth_headers(self._api_key),
            )
            raise_for_api_error(response)
        return parse_file(response)

    def list(
        self,
        *,
        limit: int | None = None,
        order: str | None = None,
        after: str | None = None,
        before: str | None = None,
    ) -> FileList:
        """List uploaded files."""
        response = self._client.get(
            f"{self._base_url}/files",
            params=query_for(limit=limit, order=order, after=after, before=before),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_list(response)

    def retrieve(self, file_id: str) -> FileObject:
        """Retrieve one uploaded file."""
        response = self._client.get(
            f"{self._base_url}/files/{file_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file(response)

    def delete(self, file_id: str) -> FileDeleted:
        """Delete one uploaded file."""
        response = self._client.delete(
            f"{self._base_url}/files/{file_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_deleted(response)


class AsyncFilesService:
    """Asynchronous Files API (``/v2/files``)."""

    def __init__(
        self,
        client: httpx2.AsyncClient,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url

    async def upload(self, file: FileInput) -> FileObject:
        """Asynchronously upload a file."""
        with open_multipart_file(file, "upload.txt", "text/plain") as opened:
            response = await self._client.post(
                f"{self._base_url}/files",
                files={"file": opened},
                headers=_auth_headers(self._api_key),
            )
            raise_for_api_error(response)
        return parse_file(response)

    async def list(
        self,
        *,
        limit: int | None = None,
        order: str | None = None,
        after: str | None = None,
        before: str | None = None,
    ) -> FileList:
        """Asynchronously list uploaded files."""
        response = await self._client.get(
            f"{self._base_url}/files",
            params=query_for(limit=limit, order=order, after=after, before=before),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_list(response)

    async def retrieve(self, file_id: str) -> FileObject:
        """Asynchronously retrieve one uploaded file."""
        response = await self._client.get(
            f"{self._base_url}/files/{file_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file(response)

    async def delete(self, file_id: str) -> FileDeleted:
        """Asynchronously delete one uploaded file."""
        response = await self._client.delete(
            f"{self._base_url}/files/{file_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_deleted(response)


class VectorStoreFilesService:
    """Synchronous files inside one vector store."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url

    def create(
        self,
        vector_store_id: str,
        request: AddFileRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> VectorStoreFile:
        """Add one file to a vector store."""
        payload = _payload(AddFileRequest, request, _overrides(**overrides))
        response = self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}/files",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file(response)

    def list(
        self,
        vector_store_id: str,
        *,
        limit: int | None = None,
        order: str | None = None,
        after: str | None = None,
        before: str | None = None,
        filter: str | None = None,
    ) -> VectorStoreFileList:
        """List files in a vector store."""
        response = self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}/files",
            params=query_for(
                limit=limit,
                order=order,
                after=after,
                before=before,
                filter=filter,
            ),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file_list(response)

    def retrieve(self, vector_store_id: str, file_id: str) -> VectorStoreFile:
        """Retrieve one file in a vector store."""
        response = self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}/files/{file_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file(response)

    def delete(self, vector_store_id: str, file_id: str) -> VectorStoreFileDeleted:
        """Remove one file and its vectors from a vector store."""
        response = self._client.delete(
            f"{self._base_url}/vector_stores/{vector_store_id}/files/{file_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file_deleted(response)


class AsyncVectorStoreFilesService:
    """Asynchronous files inside one vector store."""

    def __init__(
        self,
        client: httpx2.AsyncClient,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url

    async def create(
        self,
        vector_store_id: str,
        request: AddFileRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> VectorStoreFile:
        """Asynchronously add one file to a vector store."""
        payload = _payload(AddFileRequest, request, _overrides(**overrides))
        response = await self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}/files",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file(response)

    async def list(
        self,
        vector_store_id: str,
        *,
        limit: int | None = None,
        order: str | None = None,
        after: str | None = None,
        before: str | None = None,
        filter: str | None = None,
    ) -> VectorStoreFileList:
        """Asynchronously list files in a vector store."""
        response = await self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}/files",
            params=query_for(
                limit=limit,
                order=order,
                after=after,
                before=before,
                filter=filter,
            ),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file_list(response)

    async def retrieve(
        self,
        vector_store_id: str,
        file_id: str,
    ) -> VectorStoreFile:
        """Asynchronously retrieve one file in a vector store."""
        response = await self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}/files/{file_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file(response)

    async def delete(
        self,
        vector_store_id: str,
        file_id: str,
    ) -> VectorStoreFileDeleted:
        """Asynchronously remove one file from a vector store."""
        response = await self._client.delete(
            f"{self._base_url}/vector_stores/{vector_store_id}/files/{file_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file_deleted(response)


class FileBatchesService:
    """Synchronous batch additions to a vector store."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url

    def create(
        self,
        vector_store_id: str,
        request: FileBatchCreateRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> FileBatch:
        """Add up to 50 files to a vector store in one batch."""
        payload = _payload(
            FileBatchCreateRequest,
            request,
            _overrides(**overrides),
        )
        response = self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}/file_batches",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_batch(response)

    def retrieve(self, vector_store_id: str, batch_id: str) -> FileBatch:
        """Retrieve a file batch."""
        response = self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}/file_batches/{batch_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_batch(response)

    def list_files(
        self,
        vector_store_id: str,
        batch_id: str,
        *,
        limit: int | None = None,
        order: str | None = None,
        after: str | None = None,
        before: str | None = None,
        filter: str | None = None,
    ) -> VectorStoreFileList:
        """List files in a file batch."""
        response = self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}"
            f"/file_batches/{batch_id}/files",
            params=query_for(
                limit=limit,
                order=order,
                after=after,
                before=before,
                filter=filter,
            ),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file_list(response)

    def cancel(self, vector_store_id: str, batch_id: str) -> FileBatch:
        """Cancel an in-progress file batch."""
        response = self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}"
            f"/file_batches/{batch_id}/cancel",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_batch(response)


class AsyncFileBatchesService:
    """Asynchronous batch additions to a vector store."""

    def __init__(
        self,
        client: httpx2.AsyncClient,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url

    async def create(
        self,
        vector_store_id: str,
        request: FileBatchCreateRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> FileBatch:
        """Asynchronously add multiple files to a vector store."""
        payload = _payload(
            FileBatchCreateRequest,
            request,
            _overrides(**overrides),
        )
        response = await self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}/file_batches",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_batch(response)

    async def retrieve(self, vector_store_id: str, batch_id: str) -> FileBatch:
        """Asynchronously retrieve a file batch."""
        response = await self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}/file_batches/{batch_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_batch(response)

    async def list_files(
        self,
        vector_store_id: str,
        batch_id: str,
        *,
        limit: int | None = None,
        order: str | None = None,
        after: str | None = None,
        before: str | None = None,
        filter: str | None = None,
    ) -> VectorStoreFileList:
        """Asynchronously list files in a file batch."""
        response = await self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}"
            f"/file_batches/{batch_id}/files",
            params=query_for(
                limit=limit,
                order=order,
                after=after,
                before=before,
                filter=filter,
            ),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_file_list(response)

    async def cancel(self, vector_store_id: str, batch_id: str) -> FileBatch:
        """Asynchronously cancel a file batch."""
        response = await self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}"
            f"/file_batches/{batch_id}/cancel",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_file_batch(response)


class VectorStoresService:
    """Synchronous Vector Stores API."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url
        self.files = VectorStoreFilesService(
            client,
            api_key=api_key,
            base_url=base_url,
        )
        self.file_batches = FileBatchesService(
            client,
            api_key=api_key,
            base_url=base_url,
        )

    def create(
        self,
        request: VectorStoreCreateRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> VectorStore:
        """Create a vector store."""
        payload = _payload(
            VectorStoreCreateRequest,
            request,
            _overrides(**overrides),
        )
        response = self._client.post(
            f"{self._base_url}/vector_stores",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store(response)

    def list(
        self,
        *,
        limit: int | None = None,
        order: str | None = None,
        after: str | None = None,
        before: str | None = None,
    ) -> VectorStoreList:
        """List vector stores."""
        response = self._client.get(
            f"{self._base_url}/vector_stores",
            params=query_for(limit=limit, order=order, after=after, before=before),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_list(response)

    def retrieve(self, vector_store_id: str) -> VectorStore:
        """Retrieve one vector store."""
        response = self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store(response)

    def modify(
        self,
        vector_store_id: str,
        request: VectorStoreModifyRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> VectorStore:
        """Update a vector store's name, expiration, or metadata."""
        payload = _payload(
            VectorStoreModifyRequest,
            request,
            _overrides(**overrides),
        )
        response = self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store(response)

    def delete(self, vector_store_id: str) -> VectorStoreDeleted:
        """Delete a vector store and all of its vectors."""
        response = self._client.delete(
            f"{self._base_url}/vector_stores/{vector_store_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_deleted(response)


class AsyncVectorStoresService:
    """Asynchronous Vector Stores API."""

    def __init__(
        self,
        client: httpx2.AsyncClient,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url
        self.files = AsyncVectorStoreFilesService(
            client,
            api_key=api_key,
            base_url=base_url,
        )
        self.file_batches = AsyncFileBatchesService(
            client,
            api_key=api_key,
            base_url=base_url,
        )

    async def create(
        self,
        request: VectorStoreCreateRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> VectorStore:
        """Asynchronously create a vector store."""
        payload = _payload(
            VectorStoreCreateRequest,
            request,
            _overrides(**overrides),
        )
        response = await self._client.post(
            f"{self._base_url}/vector_stores",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store(response)

    async def list(
        self,
        *,
        limit: int | None = None,
        order: str | None = None,
        after: str | None = None,
        before: str | None = None,
    ) -> VectorStoreList:
        """Asynchronously list vector stores."""
        response = await self._client.get(
            f"{self._base_url}/vector_stores",
            params=query_for(limit=limit, order=order, after=after, before=before),
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_list(response)

    async def retrieve(self, vector_store_id: str) -> VectorStore:
        """Asynchronously retrieve one vector store."""
        response = await self._client.get(
            f"{self._base_url}/vector_stores/{vector_store_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store(response)

    async def modify(
        self,
        vector_store_id: str,
        request: VectorStoreModifyRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> VectorStore:
        """Asynchronously update a vector store."""
        payload = _payload(
            VectorStoreModifyRequest,
            request,
            _overrides(**overrides),
        )
        response = await self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store(response)

    async def delete(self, vector_store_id: str) -> VectorStoreDeleted:
        """Asynchronously delete a vector store."""
        response = await self._client.delete(
            f"{self._base_url}/vector_stores/{vector_store_id}",
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_vector_store_deleted(response)


class FileSearchService:
    """Synchronous File Search API: files, vector stores, search, and RAG."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url
        self.files = FilesService(
            client,
            api_key=api_key,
            base_url=base_url,
        )
        self.vector_stores = VectorStoresService(
            client,
            api_key=api_key,
            base_url=self._base_url,
        )

    def search(
        self,
        vector_store_id: str,
        request: SearchRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> SearchResponse:
        """Search a vector store with a natural-language query."""
        payload = _payload(SearchRequest, request, _overrides(**overrides))
        response = self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}/search",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_search(response)

    def create_response(
        self,
        request: ResponsesRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ResponseObject:
        """Generate a grounded answer with the file_search tool."""
        payload = _grounded_payload(request, _overrides(**overrides))
        response = self._client.post(
            f"{self._base_url}/responses",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_response(response)


class AsyncFileSearchService:
    """Asynchronous File Search API: files, vector stores, search, and RAG."""

    def __init__(
        self,
        client: httpx2.AsyncClient,
        *,
        api_key: str,
        base_url: str,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url
        self.files = AsyncFilesService(
            client,
            api_key=api_key,
            base_url=base_url,
        )
        self.vector_stores = AsyncVectorStoresService(
            client,
            api_key=api_key,
            base_url=self._base_url,
        )

    async def search(
        self,
        vector_store_id: str,
        request: SearchRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> SearchResponse:
        """Asynchronously search a vector store."""
        payload = _payload(SearchRequest, request, _overrides(**overrides))
        response = await self._client.post(
            f"{self._base_url}/vector_stores/{vector_store_id}/search",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_search(response)

    async def create_response(
        self,
        request: ResponsesRequest | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> ResponseObject:
        """Asynchronously generate a grounded answer with file_search."""
        payload = _grounded_payload(request, _overrides(**overrides))
        response = await self._client.post(
            f"{self._base_url}/responses",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_response(response)

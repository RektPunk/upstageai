import httpx2

from upstageai.exceptions import UpstageResponseError
from upstageai.file_search.models import (
    FileBatch,
    FileDeleted,
    FileList,
    FileObject,
    SearchResponse,
    VectorStore,
    VectorStoreDeleted,
    VectorStoreFile,
    VectorStoreFileDeleted,
    VectorStoreFileList,
    VectorStoreList,
)


def _parse(model, response: httpx2.Response, label: str):
    try:
        return model.model_validate_json(response.content)
    except (TypeError, ValueError) as exc:
        msg = f"Invalid {label} response"
        raise UpstageResponseError(msg) from exc


def parse_file(response: httpx2.Response) -> FileObject:
    return _parse(FileObject, response, "file")


def parse_file_list(response: httpx2.Response) -> FileList:
    return _parse(FileList, response, "file list")


def parse_file_deleted(response: httpx2.Response) -> FileDeleted:
    return _parse(FileDeleted, response, "file deletion")


def parse_vector_store(response: httpx2.Response) -> VectorStore:
    return _parse(VectorStore, response, "vector store")


def parse_vector_store_list(response: httpx2.Response) -> VectorStoreList:
    return _parse(VectorStoreList, response, "vector store list")


def parse_vector_store_deleted(response: httpx2.Response) -> VectorStoreDeleted:
    return _parse(VectorStoreDeleted, response, "vector store deletion")


def parse_vector_store_file(response: httpx2.Response) -> VectorStoreFile:
    return _parse(VectorStoreFile, response, "vector store file")


def parse_vector_store_file_list(response: httpx2.Response) -> VectorStoreFileList:
    return _parse(VectorStoreFileList, response, "vector store file list")


def parse_vector_store_file_deleted(
    response: httpx2.Response,
) -> VectorStoreFileDeleted:
    return _parse(VectorStoreFileDeleted, response, "vector store file deletion")


def parse_file_batch(response: httpx2.Response) -> FileBatch:
    return _parse(FileBatch, response, "file batch")


def parse_search(response: httpx2.Response) -> SearchResponse:
    return _parse(SearchResponse, response, "vector store search")

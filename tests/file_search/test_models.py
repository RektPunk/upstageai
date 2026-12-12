import pytest
from pydantic import ValidationError

from upstageai.file_search.models import (
    ExpiresAfter,
    FileBatchCreateRequest,
    SearchRequest,
    SearchResponse,
    VectorStore,
    VectorStoreFile,
)


def test_search_request_defaults_and_limits():
    request = SearchRequest(query="refund policy")

    assert request.max_num_results == 5
    with pytest.raises(ValidationError):
        SearchRequest(query="refund policy", max_num_results=21)
    with pytest.raises(ValidationError):
        SearchRequest(query="")


def test_file_batch_limits_file_ids():
    with pytest.raises(ValidationError):
        FileBatchCreateRequest(file_ids=[])
    with pytest.raises(ValidationError):
        FileBatchCreateRequest(file_ids=[f"file-{index}" for index in range(51)])


def test_vector_store_defaults(vector_store_payload):
    store = VectorStore.model_validate(vector_store_payload)

    assert store.id == "vs_test"
    assert store.file_counts.total == 0
    assert store.metadata == {}


def test_expires_after_validates_days():
    with pytest.raises(ValidationError):
        ExpiresAfter(days=0)
    with pytest.raises(ValidationError):
        ExpiresAfter(days=366)


def test_search_response_result_text(search_payload):
    response = SearchResponse.model_validate(search_payload)

    assert response.search_query == ["refund policy"]
    assert response.data[0].text == "Refunds take five days."
    assert response.data[0].score == 0.9


def test_vector_store_file_accepts_static_chunking_strategy(
    vector_store_file_payload,
):
    vector_store_file_payload["chunking_strategy"] = {
        "type": "static",
        "static": {
            "chunk_overlap_tokens": 400,
            "chunk_size_tokens": 1500,
        },
    }

    vector_file = VectorStoreFile.model_validate(vector_store_file_payload)

    assert vector_file.chunking_strategy is not None
    assert vector_file.chunking_strategy.type == "static"
    assert vector_file.chunking_strategy.static is not None
    assert vector_file.chunking_strategy.static.chunk_size_tokens == 1500

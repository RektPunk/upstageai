import pytest
from pydantic import ValidationError

from upstageai.embed.models import EmbeddingRequest, EmbeddingResponse


def test_embedding_request_defaults():
    request = EmbeddingRequest(input="hello")

    assert request.model == "solar-embedding-2-query"


@pytest.mark.parametrize("value", ["", []])
def test_embedding_request_rejects_empty_input(value):
    with pytest.raises(ValidationError):
        EmbeddingRequest(input=value)


def test_embedding_request_limits_batch_size():
    with pytest.raises(ValidationError, match="100"):
        EmbeddingRequest(input=["text"] * 101)


def test_embedding_response_vectors(embedding_payload):
    response = EmbeddingResponse.model_validate(embedding_payload)

    assert response.vectors == [[0.1, 0.2, 0.3]]
    assert response.usage is not None
    assert response.usage.total_tokens == 1

import httpx2

from upstageai.embed.models import EmbeddingResponse
from upstageai.exceptions import UpstageResponseError


def parse_embedding_response(response: httpx2.Response) -> EmbeddingResponse:
    """Validate an Embeddings API response."""
    try:
        return EmbeddingResponse.model_validate_json(response.content)
    except (TypeError, ValueError) as exc:
        msg = "Invalid embedding response"
        raise UpstageResponseError(msg) from exc

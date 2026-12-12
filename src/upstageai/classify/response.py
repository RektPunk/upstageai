import httpx2

from upstageai.classify.models import ClassifyResponse
from upstageai.exceptions import UpstageResponseError


def parse_classify_response(response: httpx2.Response) -> ClassifyResponse:
    """Validate a Document Classification response."""
    try:
        return ClassifyResponse.model_validate_json(response.content)
    except (TypeError, ValueError) as exc:
        msg = "Invalid document classification response"
        raise UpstageResponseError(msg) from exc

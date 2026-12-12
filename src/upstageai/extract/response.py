import httpx2
from pydantic import BaseModel

from upstageai.exceptions import UpstageResponseError
from upstageai.extract.models import (
    ExtractJob,
    ExtractJobCreated,
    ExtractJobList,
    ExtractResponse,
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


def parse_extract_response(response: httpx2.Response) -> ExtractResponse:
    """Validate an Information Extraction response."""
    return _parse(ExtractResponse, response, "information extraction")


def parse_job_created_response(response: httpx2.Response) -> ExtractJobCreated:
    """Validate an async extraction job creation response."""
    return _parse(ExtractJobCreated, response, "extraction job creation")


def parse_job_response(response: httpx2.Response) -> ExtractJob:
    """Validate an async extraction job status response."""
    return _parse(ExtractJob, response, "extraction job")


def parse_job_list_response(response: httpx2.Response) -> ExtractJobList:
    """Validate an async extraction job list response."""
    return _parse(ExtractJobList, response, "extraction job list")

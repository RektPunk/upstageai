from collections.abc import Mapping, Sequence
from typing import Any

import httpx2

from upstageai._multipart import FileInput, image_data_url
from upstageai._utils import payload_for
from upstageai.classify.models import (
    ClassifyImageContent,
    ClassifyImageURL,
    ClassifyJSONSchema,
    ClassifyLabel,
    ClassifyMessage,
    ClassifyRequest,
    ClassifyResponse,
    ClassifyResponseFormat,
    ClassifySchema,
    ClassifySplitCriterion,
)
from upstageai.classify.response import parse_classify_response
from upstageai.exceptions import raise_for_api_error

LabelInput = str | ClassifyLabel | Mapping[str, Any] | tuple[str, str]


def _normalize_labels(labels: Sequence[LabelInput]) -> list[ClassifyLabel]:
    normalized: list[ClassifyLabel] = []
    for label in labels:
        if isinstance(label, ClassifyLabel):
            normalized.append(label)
        elif isinstance(label, str):
            normalized.append(ClassifyLabel(const=label, description=label))
        elif isinstance(label, tuple):
            const, description = label
            normalized.append(ClassifyLabel(const=const, description=description))
        else:
            data = dict(label)
            data.setdefault("description", data.get("const", ""))
            normalized.append(ClassifyLabel.model_validate(data))
    return normalized


def _request_for_document(
    document: FileInput,
    labels: Sequence[LabelInput],
    *,
    name: str,
    model: str,
    split: bool,
    split_criteria: Sequence[ClassifySplitCriterion | Mapping[str, Any]] | None,
) -> ClassifyRequest:
    criteria = None
    if split_criteria is not None:
        criteria = [
            criterion
            if isinstance(criterion, ClassifySplitCriterion)
            else ClassifySplitCriterion.model_validate(criterion)
            for criterion in split_criteria
        ]

    return ClassifyRequest(
        model=model,
        messages=[
            ClassifyMessage(
                content=[
                    ClassifyImageContent(
                        image_url=ClassifyImageURL(url=image_data_url(document)),
                    ),
                ],
            ),
        ],
        response_format=ClassifyResponseFormat(
            json_schema=ClassifyJSONSchema(
                name=name,
                schema=ClassifySchema(oneOf=_normalize_labels(labels)),
            ),
        ),
        split=split,
        split_criteria=criteria,
    )


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


class ClassifyService:
    """Synchronous Document Classification API."""

    def __init__(self, client: httpx2.Client, *, api_key: str, base_url: str) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")

    def create(
        self,
        request: ClassifyRequest | Mapping[str, Any],
    ) -> ClassifyResponse:
        """Create a classification request with full control over the payload."""
        payload = payload_for(ClassifyRequest, request)
        response = self._client.post(
            f"{self._base_url}/document-classification",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_classify_response(response)

    def classify(
        self,
        document: FileInput,
        labels: Sequence[LabelInput],
        *,
        name: str = "document-classify",
        model: str = "document-classify",
        split: bool = False,
        split_criteria: Sequence[ClassifySplitCriterion | Mapping[str, Any]]
        | None = None,
    ) -> ClassifyResponse:
        """Classify one document into user-defined labels."""
        request = _request_for_document(
            document,
            labels,
            name=name,
            model=model,
            split=split,
            split_criteria=split_criteria,
        )
        return self.create(request)


class AsyncClassifyService:
    """Asynchronous Document Classification API."""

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
        request: ClassifyRequest | Mapping[str, Any],
    ) -> ClassifyResponse:
        """Asynchronously create a classification request."""
        payload = payload_for(ClassifyRequest, request)
        response = await self._client.post(
            f"{self._base_url}/document-classification",
            json=payload,
            headers=_auth_headers(self._api_key),
        )
        raise_for_api_error(response)
        return parse_classify_response(response)

    async def classify(
        self,
        document: FileInput,
        labels: Sequence[LabelInput],
        *,
        name: str = "document-classify",
        model: str = "document-classify",
        split: bool = False,
        split_criteria: Sequence[ClassifySplitCriterion | Mapping[str, Any]]
        | None = None,
    ) -> ClassifyResponse:
        """Asynchronously classify one document into user-defined labels."""
        request = _request_for_document(
            document,
            labels,
            name=name,
            model=model,
            split=split,
            split_criteria=split_criteria,
        )
        return await self.create(request)

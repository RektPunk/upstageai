from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel


def payload_for[ModelT: BaseModel](
    request_model: type[ModelT],
    request: ModelT | Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a request model or mapping and return a JSON-ready payload."""
    if request is None:
        payload: dict[str, Any] = {}
    elif isinstance(request, request_model):
        payload = request.model_dump(exclude_none=True, by_alias=True)
    elif isinstance(request, Mapping):
        payload = dict(request)
    else:
        msg = f"request must be a {request_model.__name__} or mapping"
        raise TypeError(msg)

    if overrides:
        payload.update(overrides)

    validated = request_model.model_validate(payload)
    return validated.model_dump(exclude_none=True, by_alias=True)


def query_for(**params: Any) -> dict[str, Any]:
    """Drop ``None`` values and serialize booleans for query strings."""
    query: dict[str, Any] = {}
    for key, value in params.items():
        if value is None:
            continue
        query[key] = str(value).lower() if isinstance(value, bool) else value
    return query


def form_for(payload: Mapping[str, Any]) -> dict[str, str]:
    """Serialize a JSON payload as multipart text fields."""
    form: dict[str, str] = {}
    for key, value in payload.items():
        if value is None:
            continue
        if isinstance(value, bool):
            form[key] = str(value).lower()
        else:
            form[key] = str(value)
    return form

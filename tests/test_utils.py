from typing import Any, ClassVar

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from upstageai._utils import payload_for


class RequestModel(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        populate_by_name=True,
    )

    name: str
    count: int = 1
    optional: str | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")


def test_payload_for_accepts_a_request_model():
    payload = payload_for(RequestModel, RequestModel(name="value"))

    assert payload == {"name": "value", "count": 1}


def test_payload_for_accepts_a_mapping_and_applies_overrides():
    payload = payload_for(
        RequestModel,
        {"name": "value"},
        {"count": 2},
    )

    assert payload == {"name": "value", "count": 2}


def test_payload_for_treats_none_as_an_empty_mapping():
    payload = payload_for(RequestModel, None, {"name": "value"})

    assert payload == {"name": "value", "count": 1}


def test_payload_for_uses_field_aliases():
    payload = payload_for(
        RequestModel,
        {"name": "value", "schema": {"type": "object"}},
    )

    assert payload["schema"] == {"type": "object"}
    assert "schema_" not in payload


def test_payload_for_validates_the_merged_payload():
    with pytest.raises(ValidationError):
        _ = payload_for(RequestModel, {"name": "value"}, {"unknown": True})


def test_payload_for_rejects_unsupported_request_types():
    unsupported: Any = 1

    with pytest.raises(TypeError, match="RequestModel"):
        _ = payload_for(RequestModel, unsupported)

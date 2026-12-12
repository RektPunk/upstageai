import pytest
from pydantic import ValidationError

from upstageai.parse.models import ParseRequest, ParseResponse


def test_parse_request_defaults():
    request = ParseRequest()

    assert request.model == "document-parse"
    assert request.mode == "standard"
    assert request.output_formats == ["html"]
    assert request.ocr == "auto"


def test_parse_request_validates_enum_and_dpi():
    with pytest.raises(ValidationError):
        ParseRequest.model_validate({"mode": "unknown"})
    with pytest.raises(ValidationError):
        ParseRequest(dpi=10)


def test_parse_response_parses_elements_and_usage(parse_payload):
    response = ParseResponse.model_validate(parse_payload)

    element = response.elements[0]
    assert element.category == "paragraph"
    assert element.content is not None
    assert element.content.markdown == "Hello"
    assert response.content is not None
    assert response.content.text == "Hello"
    assert response.usage is not None
    assert response.usage.pages == 1
    assert element.nested_elements == []
    assert response.elements[1].nested_elements[0].category == "table_cell"

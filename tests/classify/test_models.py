import pytest
from pydantic import ValidationError

from upstageai.classify.models import (
    ClassifyLabel,
    ClassifyRequest,
    ClassifyResponse,
    ClassifySchema,
    ClassifySplitCriterion,
)


def test_classify_request_serializes_one_of_schema():
    request = ClassifyRequest.model_validate(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AA=="},
                        },
                    ],
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "document-classify",
                    "schema": {
                        "type": "string",
                        "oneOf": [{"const": "invoice", "description": "A bill"}],
                    },
                },
            },
        }
    )

    payload = request.model_dump(exclude_none=True, by_alias=True)
    schema = payload["response_format"]["json_schema"]["schema"]
    assert schema["oneOf"] == [{"const": "invoice", "description": "A bill"}]


def test_classify_label_requires_const():
    with pytest.raises(ValidationError):
        ClassifyLabel.model_validate({"description": "no label"})


def test_classify_label_requires_description():
    with pytest.raises(ValidationError):
        ClassifyLabel.model_validate({"const": "invoice"})


def test_classify_schema_requires_at_least_one_class():
    with pytest.raises(ValidationError):
        ClassifySchema(oneOf=[])


def test_classify_split_criterion_serializes():
    criterion = ClassifySplitCriterion(
        criterion="card_id",
        description="Split each ID card",
    )

    assert criterion.model_dump(exclude_none=True) == {
        "criterion": "card_id",
        "description": "Split each ID card",
    }


def test_classify_response_accepts_tool_calls_without_ids(classify_payload):
    classify_payload["choices"][0]["message"]["tool_calls"] = [
        {
            "type": "function",
            "function": {
                "name": "additional_values",
                "arguments": {
                    "document_type": {
                        "_value": "invoice",
                        "confidence": "high",
                    },
                },
            },
        },
    ]

    response = ClassifyResponse.model_validate(classify_payload)

    assert response.label == "invoice"
    assert response.choices is not None
    assert response.choices[0].message.tool_calls is not None
    assert response.choices[0].message.tool_calls[0].id is None
    assert isinstance(
        response.choices[0].message.tool_calls[0].function.arguments, dict
    )
    assert (
        response.choices[0]
        .message.tool_calls[0]
        .function.arguments["document_type"]["_value"]
        == "invoice"
    )

import pytest
from pydantic import ValidationError

from upstageai.generate.models import (
    FileSearchTool,
    FunctionTool,
    FunctionToolChoice,
    OutputFileSearchCall,
    OutputFunctionCall,
    OutputReasoning,
    ResponseObject,
    ResponsesRequest,
)


def test_responses_request_applies_defaults():
    payload = ResponsesRequest(input="Hi").model_dump(
        exclude_none=True,
        by_alias=True,
    )

    assert payload == {
        "model": "solar-pro-4",
        "input": "Hi",
        "temperature": 1.0,
        "top_p": 1.0,
        "stream": False,
    }


def test_responses_request_serializes_conversation_items():
    request = ResponsesRequest.model_validate(
        {
            "input": [
                {"type": "message", "role": "user", "content": "Hi"},
                {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "lookup",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call-1",
                    "output": "42",
                },
                {"type": "reasoning"},
            ],
        },
    )

    payload = request.model_dump(exclude_none=True, by_alias=True)
    assert payload["input"] == [
        {"type": "message", "role": "user", "content": "Hi"},
        {
            "type": "function_call",
            "call_id": "call-1",
            "name": "lookup",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call-1",
            "output": "42",
        },
        {"type": "reasoning"},
    ]


def test_responses_request_accepts_replayed_output_items():
    request = ResponsesRequest.model_validate(
        {
            "input": [
                {"type": "reasoning", "id": "rs-test", "summary": []},
                {
                    "type": "message",
                    "id": "msg-test",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Hi",
                            "annotations": [],
                        },
                    ],
                },
                {
                    "type": "function_call",
                    "id": "fc-test",
                    "status": "completed",
                    "call_id": "call-test",
                    "name": "lookup",
                    "arguments": "{}",
                },
            ],
        },
    )

    payload = request.model_dump(exclude_none=True, by_alias=True)
    assert payload["input"] == [
        {"type": "reasoning", "id": "rs-test", "summary": []},
        {
            "type": "message",
            "id": "msg-test",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": "Hi",
                    "annotations": [],
                },
            ],
        },
        {
            "type": "function_call",
            "id": "fc-test",
            "status": "completed",
            "call_id": "call-test",
            "name": "lookup",
            "arguments": "{}",
        },
    ]


def test_responses_request_serializes_json_schema_alias():
    request = ResponsesRequest.model_validate(
        {
            "input": "Hi",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "schema": {"type": "object"},
                },
            },
        },
    )

    payload = request.model_dump(exclude_none=True, by_alias=True)
    assert payload["text"]["format"]["schema"] == {"type": "object"}
    assert "schema_" not in payload["text"]["format"]


def test_responses_request_serializes_function_and_file_search_tools():
    request = ResponsesRequest(
        input="Hi",
        tools=[
            FunctionTool(
                type="function",
                name="lookup",
                description="Look up a value",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            ),
            FileSearchTool(
                vector_store_ids=["vs-test"],
                max_num_results=5,
            ),
        ],
        tool_choice=FunctionToolChoice(name="lookup"),
    )

    payload = request.model_dump(exclude_none=True, by_alias=True)
    assert payload["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        },
        {
            "type": "file_search",
            "vector_store_ids": ["vs-test"],
            "max_num_results": 5,
        },
    ]
    assert payload["tool_choice"] == {"type": "function", "name": "lookup"}


def test_responses_request_accepts_raw_tool_mappings():
    request = ResponsesRequest.model_validate(
        {
            "input": "Hi",
            "tools": [
                {
                    "type": "function",
                    "name": "lookup",
                    "parameters": {"type": "object"},
                },
                {
                    "type": "file_search",
                    "vector_store_ids": ["vs-test"],
                },
            ],
            "tool_choice": {"type": "function", "name": "lookup"},
        },
    )

    payload = request.model_dump(exclude_none=True, by_alias=True)
    assert payload["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "parameters": {"type": "object"},
        },
        {
            "type": "file_search",
            "vector_store_ids": ["vs-test"],
        },
    ]
    assert payload["tool_choice"] == {"type": "function", "name": "lookup"}


def test_responses_request_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        ResponsesRequest.model_validate({"input": "Hi", "unknown": True})


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_output_tokens": 0},
        {"max_output_tokens": 131_073},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"top_p": -0.1},
        {"top_p": 1.1},
        {"frequency_penalty": -2.1},
        {"frequency_penalty": 2.1},
    ],
)
def test_responses_request_validates_numeric_bounds(overrides):
    with pytest.raises(ValidationError):
        ResponsesRequest(input="Hi", **overrides)


def test_file_search_tool_validates_result_limits():
    with pytest.raises(ValidationError):
        FileSearchTool(vector_store_ids=[])

    with pytest.raises(ValidationError):
        FileSearchTool(vector_store_ids=["vs-test"], max_num_results=21)


def test_response_output_text_concatenates_message_parts():
    response = ResponseObject.model_validate(
        {
            "id": "resp-test",
            "output": [
                {
                    "type": "message",
                    "id": "msg-test",
                    "content": [
                        {"type": "output_text", "text": "Hello "},
                        {"type": "output_text", "text": "world"},
                    ],
                },
            ],
        },
    )

    assert response.output_text == "Hello world"


def test_response_parses_reasoning_and_function_call_items():
    response = ResponseObject.model_validate(
        {
            "id": "resp-test",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs-test",
                    "content": [{"type": "reasoning_text", "text": "thinking"}],
                },
                {
                    "type": "function_call",
                    "id": "fc-test",
                    "call_id": "call-test",
                    "name": "lookup",
                    "arguments": "{}",
                },
            ],
        },
    )

    assert isinstance(response.output[0], OutputReasoning)
    assert isinstance(response.output[1], OutputFunctionCall)
    assert response.output[1].call_id == "call-test"
    assert response.output_text == ""


def test_response_accepts_file_search_call_output():
    response = ResponseObject.model_validate(
        {
            "id": "resp-test",
            "output": [
                {
                    "type": "file_search_call",
                    "id": "fs-test",
                    "status": "completed",
                    "queries": ["refund policy"],
                    "vector_store_ids": ["vs_test"],
                },
                {
                    "type": "message",
                    "id": "msg-test",
                    "content": [{"type": "output_text", "text": "Five days."}],
                },
            ],
        },
    )

    assert isinstance(response.output[0], OutputFileSearchCall)
    assert response.output_text == "Five days."


def test_response_parses_error_and_incomplete_details():
    response = ResponseObject.model_validate(
        {
            "id": "resp-test",
            "status": "failed",
            "error": {"code": "server_error", "message": "boom"},
            "incomplete_details": {"reason": "max_output_tokens"},
        },
    )

    assert response.error is not None
    assert response.error.code == "server_error"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_output_tokens"


def test_response_usage_defaults_to_zero():
    response = ResponseObject.model_validate(
        {"id": "resp-test", "usage": {}},
    )

    assert response.usage is not None
    assert response.usage.total_tokens == 0
    assert response.output_text == ""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class _Response(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class InputText(_Request):
    """A text part inside a Responses API message."""

    type: Literal["input_text", "output_text"]
    text: str
    annotations: list[Any] | None = None


class InputMessage(_Request):
    """A conversation turn sent to the Responses API."""

    type: Literal["message"] = "message"
    id: str | None = None
    role: Literal["user", "assistant", "system", "developer"]
    content: str | list[InputText]
    status: str | None = None


class FunctionCallInput(_Request):
    """A function call replayed from a previous response."""

    type: Literal["function_call"] = "function_call"
    id: str | None = None
    call_id: str
    name: str
    arguments: str
    status: str | None = None


class FunctionCallOutputInput(_Request):
    """The result of a function call."""

    type: Literal["function_call_output"] = "function_call_output"
    call_id: str
    output: str | list[InputText]


class ReasoningInput(_Request):
    """A reasoning item replayed from a previous response."""

    type: Literal["reasoning"] = "reasoning"
    id: str | None = None
    summary: list[Any] | None = None


ResponseInputItem = (
    InputMessage | FunctionCallInput | FunctionCallOutputInput | ReasoningInput
)


class TextFormat(_Request):
    """Free-form text output."""

    type: Literal["text"] = "text"


class JSONObjectFormat(_Request):
    """JSON object output without a schema."""

    type: Literal["json_object"] = "json_object"


class JSONSchemaFormat(_Request):
    """Structured output constrained to a JSON Schema."""

    type: Literal["json_schema"] = "json_schema"
    name: str
    description: str | None = None
    strict: bool | None = None
    schema_: dict[str, Any] = Field(alias="schema")


OutputFormat = Annotated[
    TextFormat | JSONObjectFormat | JSONSchemaFormat,
    Field(discriminator="type"),
]


class TextConfig(_Request):
    """Output-format configuration for the Responses API."""

    format: OutputFormat = Field(default_factory=TextFormat)
    verbosity: str | None = None


class FunctionTool(_Request):
    """A function tool for the Responses API."""

    type: Literal["function"]
    name: str
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    strict: bool | None = None


class FileSearchTool(_Request):
    """The file_search tool used for retrieval-augmented generation."""

    type: Literal["file_search"] = "file_search"
    vector_store_ids: list[str] = Field(min_length=1)
    max_num_results: int | None = Field(default=None, ge=1, le=20)


Tool = Annotated[
    FunctionTool | FileSearchTool,
    Field(discriminator="type"),
]


class FunctionToolChoice(_Request):
    """Force the model to call one particular function."""

    type: Literal["function"] = "function"
    name: str


ToolChoice = Literal["none", "auto", "required"] | FunctionToolChoice
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class Reasoning(_Request):
    """Reasoning controls for the Responses API."""

    effort: ReasoningEffort | None = None
    summary: str | None = None


class ResponsesRequest(_Request):
    """Parameters for the Responses API."""

    model: str = "solar-pro-4"
    input: str | list[ResponseInputItem]
    instructions: str | None = None
    text: TextConfig | None = None
    tools: list[Tool] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    reasoning: Reasoning | None = None
    max_output_tokens: int | None = Field(default=None, gt=0, le=131_072)
    temperature: float = Field(default=1.0, ge=0, le=2)
    top_p: float = Field(default=1.0, ge=0, le=1)
    stream: bool = False
    prompt_cache_key: str | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)


class OutputText(_Response):
    """One output text part of an assistant message."""

    type: Literal["output_text"] = "output_text"
    text: str
    annotations: list[Any] = Field(default_factory=list)


class OutputReasoningText(_Response):
    """One reasoning text part."""

    type: Literal["reasoning_text"] = "reasoning_text"
    text: str


class OutputMessage(_Response):
    """An assistant message output item."""

    type: Literal["message"] = "message"
    id: str
    status: str | None = None
    role: str = "assistant"
    content: list[OutputText] = Field(default_factory=list)


class OutputReasoning(_Response):
    """A reasoning output item."""

    type: Literal["reasoning"] = "reasoning"
    id: str
    status: str | None = None
    summary: list[Any] = Field(default_factory=list)
    content: list[OutputReasoningText] = Field(default_factory=list)


class OutputFunctionCall(_Response):
    """A function call output item."""

    type: Literal["function_call"] = "function_call"
    id: str
    status: str | None = None
    call_id: str
    name: str
    arguments: str


class OutputFileSearchCall(_Response):
    """A file search tool call output item."""

    type: Literal["file_search_call"] = "file_search_call"
    id: str
    status: str | None = None
    queries: list[str] = Field(default_factory=list)
    vector_store_ids: list[str] = Field(default_factory=list)
    results: list[Any] | None = None


OutputItem = Annotated[
    OutputMessage | OutputReasoning | OutputFunctionCall | OutputFileSearchCall,
    Field(discriminator="type"),
]


class InputTokensDetails(_Response):
    """Breakdown of input tokens."""

    cached_tokens: int | None = None


class OutputTokensDetails(_Response):
    """Breakdown of output tokens."""

    reasoning_tokens: int | None = None


class Usage(_Response):
    """Token usage for a Responses API request."""

    input_tokens: int = 0
    input_tokens_details: InputTokensDetails | None = None
    output_tokens: int = 0
    output_tokens_details: OutputTokensDetails | None = None
    total_tokens: int = 0


class IncompleteDetails(_Response):
    """Why a response was incomplete."""

    reason: str | None = None


class ResponseError(_Response):
    """A mid-stream error reported in a failed response."""

    code: str | None = None
    message: str | None = None


class TextInfo(_Response):
    """The output format echoed back by the API."""

    format: OutputFormat | None = None


class ResponseObject(_Response):
    """A non-streaming Responses API response."""

    id: str
    object: str = "response"
    created_at: int | None = None
    status: str | None = None
    model: str | None = None
    output: list[OutputItem] = Field(default_factory=list)
    text: TextInfo | None = None
    incomplete_details: IncompleteDetails | None = None
    error: ResponseError | None = None
    usage: Usage | None = None

    @property
    def output_text(self) -> str:
        """Concatenate every ``output_text`` part in message items."""
        parts: list[str] = []
        for item in self.output:
            if isinstance(item, OutputMessage):
                parts.extend(part.text for part in item.content)
        return "".join(parts)


class StreamEvent(_Response):
    """One server-sent event from a streaming Responses API call."""

    type: str
    sequence_number: int | None = None
    response: ResponseObject | None = None
    output_index: int | None = None
    content_index: int | None = None
    item_id: str | None = None
    item: dict[str, Any] | None = None
    part: dict[str, Any] | None = None
    delta: str | None = None
    text: str | None = None
    arguments: str | None = None
    name: str | None = None

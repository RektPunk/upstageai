from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class _Response(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ExtractImageURL(_Request):
    """A URL or data URL for an input document."""

    url: str


class ExtractImageContent(_Request):
    """One ``image_url`` content item."""

    type: Literal["image_url"] = "image_url"
    image_url: ExtractImageURL


class ExtractMessage(_Request):
    """The single user message accepted by Information Extraction."""

    role: Literal["user"] = "user"
    content: list[ExtractImageContent] = Field(min_length=1, max_length=1)


class ExtractJSONSchema(_Request):
    """The target schema used for extraction."""

    name: str = "document_schema"
    description: str | None = None
    strict: bool | None = None
    schema_: dict[str, Any] = Field(alias="schema")


class ExtractResponseFormat(_Request):
    """The structured-output format accepted by Information Extraction."""

    type: Literal["json_schema"] = "json_schema"
    json_schema: ExtractJSONSchema


class ExtractChunking(_Request):
    """Chunking options for long documents."""

    pages_per_chunk: int = Field(default=5, ge=1)


class ExtractRequest(_Request):
    """Parameters for a synchronous Information Extraction request."""

    model: str = "information-extract"
    messages: list[ExtractMessage] = Field(min_length=1)
    response_format: ExtractResponseFormat
    mode: Literal["standard", "enhanced"] = "standard"
    location: bool = False
    location_granularity: Literal["element", "word", "all"] = "element"
    split: bool = False
    confidence: bool = False
    chunking: ExtractChunking | None = None


class ExtractFunctionCall(_Response):
    """The function call that carries additional extracted values."""

    name: str
    arguments: str | dict[str, Any]


class ExtractToolCall(_Response):
    """One tool call in an extraction response."""

    id: str | None = None
    type: str = "function"
    function: ExtractFunctionCall


class ExtractMessageResponse(_Response):
    """The assistant message returned by Information Extraction."""

    role: str
    content: str | None = None
    tool_calls: list[ExtractToolCall] | None = None


class ExtractChoice(_Response):
    """One extraction result."""

    index: int
    message: ExtractMessageResponse
    finish_reason: str | None = None


class ExtractUsage(_Response):
    """Token usage for an extraction request."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ExtractResponse(_Response):
    """The chat-completion-shaped Information Extraction response."""

    id: str
    object: str | None = None
    created: int
    model: str
    choices: list[ExtractChoice]
    usage: ExtractUsage | None = None

    @property
    def content(self) -> str | None:
        """Return the first choice's stringified JSON content."""
        if not self.choices:
            return None
        return self.choices[0].message.content


class ExtractAsyncRequest(_Request):
    """Options for an asynchronous Information Extraction job."""

    model: str = "information-extract"
    mode: Literal["standard", "enhanced"] = "standard"
    location: bool = False
    location_granularity: Literal["element", "word", "all"] = "element"
    split: bool = False
    confidence: bool = False
    chunking: ExtractChunking | None = None


class ExtractJobCreated(_Response):
    """The response returned when an extraction job is created."""

    job_id: str
    status: str
    created_at: str | None = None
    message: str | None = None


class ExtractJobBatch(_Response):
    """One per-document batch in an extraction job."""

    id: int | str | None = None
    file_name: str | None = None
    status: str | None = None
    failure_message: str | None = None
    created_at: str | None = None
    completed_at: str | None = None
    failed_at: str | None = None
    cancelled_at: str | None = None
    result: ExtractResponse | None = None

    @property
    def batch_id(self) -> str | None:
        """Return the batch identifier as a string, if present."""
        return None if self.id is None else str(self.id)


class ExtractJob(_Response):
    """Detailed status and results for an extraction job."""

    job_id: str
    status: str
    model: str | None = None
    total_documents: int | None = None
    completed_documents: int | None = None
    created_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    failed_at: str | None = None
    cancelled_at: str | None = None
    error_message: str | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    batches: list[ExtractJobBatch] = Field(default_factory=list)


class ExtractJobSummary(_Response):
    """A summary of one extraction job."""

    job_id: str
    status: str
    model: str | None = None
    total_documents: int | None = None
    completed_documents: int | None = None
    created_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None


class ExtractJobList(_Response):
    """A paginated list of extraction jobs."""

    total_count: int = 0
    limit: int = 0
    offset: int = 0
    items: list[ExtractJobSummary] = Field(default_factory=list)

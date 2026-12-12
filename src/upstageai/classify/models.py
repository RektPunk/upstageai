from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class _Response(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ClassifyImageURL(_Request):
    """A URL or data URL for the document to classify."""

    url: str


class ClassifyImageContent(_Request):
    """One ``image_url`` content item."""

    type: Literal["image_url"] = "image_url"
    image_url: ClassifyImageURL


class ClassifyMessage(_Request):
    """The single user message accepted by Document Classification."""

    role: Literal["user"] = "user"
    content: list[ClassifyImageContent] = Field(min_length=1, max_length=1)


class ClassifyLabel(_Request):
    """One user-defined class and its description."""

    const: str
    description: str = Field(min_length=1)


class ClassifySchema(_Request):
    """The string enum schema accepted by Document Classification."""

    type: Literal["string"] = "string"
    one_of: list[ClassifyLabel] = Field(min_length=1, alias="oneOf")


class ClassifyJSONSchema(_Request):
    """The named schema wrapper used in the response format."""

    name: str = "document-classify"
    description: str | None = None
    strict: bool | None = None
    schema_: ClassifySchema = Field(alias="schema")


class ClassifyResponseFormat(_Request):
    """The structured-output format accepted by Document Classification."""

    type: Literal["json_schema"] = "json_schema"
    json_schema: ClassifyJSONSchema


class ClassifySplitCriterion(_Request):
    """An additional criterion used when splitting a document."""

    criterion: str
    description: str | None = None


class ClassifyRequest(_Request):
    """Parameters for a Document Classification request."""

    model: str = "document-classify"
    messages: list[ClassifyMessage] = Field(min_length=1)
    response_format: ClassifyResponseFormat
    split: bool = False
    split_criteria: list[ClassifySplitCriterion] | None = None


class ClassifyFunctionCall(_Response):
    """The function call that carries classification details."""

    name: str
    arguments: str | dict[str, Any]


class ClassifyToolCall(_Response):
    """One tool call in a classification response."""

    id: str | None = None
    type: str = "function"
    function: ClassifyFunctionCall


class ClassifyMessageResponse(_Response):
    """The assistant message returned by Document Classification."""

    role: str
    content: str | None = None
    tool_calls: list[ClassifyToolCall] | None = None


class ClassifyChoice(_Response):
    """One classified document group."""

    index: int
    message: ClassifyMessageResponse
    finish_reason: str | None = None


class ClassifyUsage(_Response):
    """Token usage for a classification request."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ClassifyResponse(_Response):
    """The chat-completion-shaped Document Classification response."""

    id: str
    object: str | None = None
    created: int
    model: str
    choices: list[ClassifyChoice]
    usage: ClassifyUsage | None = None

    @property
    def label(self) -> str | None:
        """Return the first choice's class label."""
        if not self.choices:
            return None
        return self.choices[0].message.content

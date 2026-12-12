from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class _Response(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ParsePoint(_Response):
    """One normalized point of a bounding box."""

    x: float
    y: float


class ParseContent(_Response):
    """A layout element rendered in one or more formats."""

    text: str | None = None
    html: str | None = None
    markdown: str | None = None


class ParseNestedElement(_Response):
    """An element nested inside a table cell."""

    nested_id: int
    page: int | None = None
    category: str
    sub_category: str | None = None
    coordinates: list[ParsePoint] | None = None
    base64_encoding: str | None = None


class ParseElement(_Response):
    """One layout element returned by Document Parse."""

    id: int
    category: str
    sub_category: str | None = None
    page: int | None = None
    content: ParseContent | None = None
    coordinates: list[ParsePoint] | None = None
    base64_encoding: str | None = None
    nested_elements: list[ParseNestedElement] = Field(default_factory=list)


class ParseWord(_Response):
    """One word-level OCR result."""

    text: str | None = None
    page: int | None = None
    coordinates: list[ParsePoint] | None = None


class ParseUsage(_Response):
    """Billing and processing details for a parsed document."""

    pages: int = 0
    standard: list[int] = Field(default_factory=list)
    enhanced: list[int] = Field(default_factory=list)


class ParseResponse(_Response):
    """The synchronous Document Parse response."""

    api: str | None = None
    model: str | None = None
    elements: list[ParseElement] = Field(default_factory=list)
    content: ParseContent | None = None
    usage: ParseUsage | None = None
    words: list[ParseWord] | None = None


class ParseRequest(_Request):
    """Options for parsing a document."""

    model: str = "document-parse"
    mode: Literal["standard", "enhanced", "auto"] = "standard"
    chart_recognition: bool = True
    merge_multipage_tables: bool = False
    ocr: Literal["auto", "force"] = "auto"
    output_formats: list[Literal["text", "html", "markdown"]] = Field(
        default_factory=lambda: ["html"],
    )
    coordinates: bool = True
    base64_encoding: list[str] = Field(default_factory=list)
    words: bool = False
    exclude_categories: list[Literal["header", "footer"]] = Field(
        default_factory=list,
    )
    dpi: int | None = Field(default=None, ge=50, le=600)


class ParseAsyncRequestCreated(_Response):
    """The identifier returned when an async parse request is accepted."""

    request_id: str


class ParseAsyncBatch(_Response):
    """One batch of up to ten pages in an async parse request."""

    id: int
    model: str | None = None
    status: str
    failure_message: str | None = None
    download_url: str | None = None
    start_page: int | None = None
    end_page: int | None = None
    requested_at: str | None = None
    updated_at: str | None = None


class ParseAsyncRequest(_Response):
    """The status of one async parse request."""

    id: str
    status: str
    model: str | None = None
    failure_message: str | None = None
    total_pages: int | None = None
    completed_pages: int | None = None
    batches: list[ParseAsyncBatch] = Field(default_factory=list)
    requested_at: str | None = None
    completed_at: str | None = None


class ParseAsyncRequestSummary(_Response):
    """A summary of an async parse request."""

    id: str
    status: str
    model: str | None = None
    requested_at: str | None = None
    completed_at: str | None = None


class ParseAsyncRequestList(_Response):
    """All async parse requests for the current API key."""

    requests: list[ParseAsyncRequestSummary] = Field(default_factory=list)


class ParseAsyncDeleteResult(_Response):
    """The result of deleting one async parse request."""

    id: str
    deleted: bool


class ParseAsyncBulkDeleteItem(_Response):
    """The outcome for one request ID in a bulk delete."""

    request_id: str
    deleted: bool
    error: dict[str, Any] | None = None


class ParseAsyncBulkDeleteResult(_Response):
    """The results of deleting multiple async parse requests."""

    results: list[ParseAsyncBulkDeleteItem] = Field(default_factory=list)

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class _Response(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


class FileObject(_Response):
    """A file uploaded through the Files API."""

    id: str
    object: str = "file"
    bytes: int | None = None
    created_at: int | None = None
    expires_at: int | None = None
    filename: str | None = None
    purpose: str | None = None
    status: str | None = None
    error: dict[str, Any] | None = None


class FileList(_Response):
    """A paginated list of files."""

    object: str = "list"
    data: list[FileObject] = Field(default_factory=list)
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = False


class FileDeleted(_Response):
    """Confirmation that a file was deleted."""

    id: str
    object: str = "file"
    deleted: bool


# ---------------------------------------------------------------------------
# Vector stores
# ---------------------------------------------------------------------------


class ChunkingStrategy(_Request):
    """The only supported chunking strategy for requests."""

    type: Literal["auto"] = "auto"


class StaticChunkingStrategy(_Response):
    """The static chunk sizes reported by the API."""

    chunk_overlap_tokens: int | None = None
    chunk_size_tokens: int | None = None
    max_chunk_size_tokens: int | None = None


class ChunkingStrategyResponse(_Response):
    """The chunking strategy reported for an indexed file."""

    type: str
    static: StaticChunkingStrategy | None = None


class ExpiresAfter(_Request):
    """A vector store expiration policy."""

    anchor: Literal["last_active_at"] = "last_active_at"
    days: int = Field(ge=1, le=365)


class FileCounts(_Response):
    """A breakdown of file statuses in a vector store or batch."""

    in_progress: int = 0
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    total: int = 0


class VectorStore(_Response):
    """A vector store object."""

    id: str
    object: str = "vector_store"
    created_at: int | None = None
    name: str = ""
    description: str | None = None
    usage_bytes: int = 0
    file_counts: FileCounts = Field(default_factory=FileCounts)
    status: str = "completed"
    last_active_at: int | None = None
    chunking_strategy: ChunkingStrategyResponse | None = None
    expires_after: ExpiresAfter | None = None
    expires_at: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorStoreList(_Response):
    """A paginated list of vector stores."""

    object: str = "list"
    data: list[VectorStore] = Field(default_factory=list)
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = False


class VectorStoreDeleted(_Response):
    """Confirmation that a vector store was deleted."""

    id: str
    object: str = "vector_store.deleted"
    deleted: bool


class VectorStoreCreateRequest(_Request):
    """Parameters for creating a vector store."""

    name: str | None = None
    description: str | None = None
    file_ids: list[str] | None = None
    chunking_strategy: ChunkingStrategy | None = None
    expires_after: ExpiresAfter | None = None
    metadata: dict[str, Any] | None = None


class VectorStoreModifyRequest(_Request):
    """Parameters for modifying a vector store."""

    name: str | None = Field(default=None, min_length=1)
    expires_after: ExpiresAfter | None = None
    metadata: dict[str, Any] | None = None


class VectorStoreFile(_Response):
    """One file inside a vector store."""

    id: str
    object: str = "vector_store.file"
    created_at: int | None = None
    vector_store_id: str | None = None
    status: str | None = None
    last_error: dict[str, Any] | None = None
    usage_bytes: int = 0
    chunking_strategy: ChunkingStrategyResponse | None = None
    attributes: dict[str, Any] | None = None


class VectorStoreFileList(_Response):
    """A paginated list of files in a vector store or batch."""

    object: str = "list"
    data: list[VectorStoreFile] = Field(default_factory=list)
    first_id: str | None = None
    last_id: str | None = None
    has_more: bool = False


class VectorStoreFileDeleted(_Response):
    """Confirmation that a file was removed from a vector store."""

    id: str
    object: str = "vector_store.file.deleted"
    deleted: bool


class AddFileRequest(_Request):
    """Parameters for adding one file to a vector store."""

    file_id: str
    chunking_strategy: ChunkingStrategy | None = None
    attributes: dict[str, Any] | None = None


class FileBatchCreateRequest(_Request):
    """Parameters for adding multiple files to a vector store."""

    file_ids: list[str] = Field(min_length=1, max_length=50)
    chunking_strategy: ChunkingStrategy | None = None
    attributes: dict[str, Any] | None = None


class FileBatch(_Response):
    """A batch of files added to a vector store."""

    id: str
    object: str = "vector_store.file_batch"
    created_at: int | None = None
    vector_store_id: str | None = None
    status: str | None = None
    file_counts: FileCounts = Field(default_factory=FileCounts)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class SearchRequest(_Request):
    """Parameters for searching a vector store."""

    query: str | list[str]
    max_num_results: int = Field(default=5, ge=1, le=20)
    filters: dict[str, Any] | None = None
    ranking_options: dict[str, Any] | None = None
    rewrite_query: bool | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str | list[str]) -> str | list[str]:
        """Reject empty queries while accepting an OpenAI-compatible array."""
        if isinstance(value, str):
            if not value:
                msg = "query must not be empty"
                raise ValueError(msg)
            return value
        if not value:
            msg = "query must contain at least one string"
            raise ValueError(msg)
        return value


class SearchContentBlock(_Response):
    """One content block in a search result."""

    type: str = "text"
    text: str


class SearchResult(_Response):
    """One matched chunk in a vector store search."""

    file_id: str
    filename: str | None = None
    score: float
    attributes: dict[str, Any] | None = None
    content: list[SearchContentBlock] = Field(default_factory=list)

    @property
    def text(self) -> str:
        """Concatenate the text of every content block."""
        return "".join(block.text for block in self.content)


class SearchResponse(_Response):
    """The vector store search results page."""

    object: str = "vector_store.search_results.page"
    search_query: list[str] = Field(default_factory=list)
    data: list[SearchResult] = Field(default_factory=list)
    has_more: bool = False
    next_page: str | None = None

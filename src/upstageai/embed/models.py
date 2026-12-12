from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class _Response(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class EmbeddingRequest(_Request):
    """Parameters for an Embeddings request."""

    model: str = "solar-embedding-2-query"
    input: str | list[str]

    @field_validator("input")
    @classmethod
    def validate_input(cls, value: str | list[str]) -> str | list[str]:
        """Reject empty inputs and batches larger than the API limit."""
        if isinstance(value, str):
            if not value:
                msg = "input must not be empty"
                raise ValueError(msg)
            return value

        if not value:
            msg = "input must contain at least one string"
            raise ValueError(msg)
        if len(value) > 100:
            msg = "input supports at most 100 strings per request"
            raise ValueError(msg)
        if any(not item for item in value):
            msg = "input strings must not be empty"
            raise ValueError(msg)
        return value


class EmbeddingObject(_Response):
    """One embedding vector."""

    object: str = "embedding"
    index: int
    embedding: list[float]


class EmbeddingUsage(_Response):
    """Token usage for an embeddings request."""

    prompt_tokens: int = 0
    total_tokens: int = 0


class EmbeddingResponse(_Response):
    """The Embeddings API response."""

    object: str = "list"
    data: list[EmbeddingObject] = Field(default_factory=list)
    model: str
    usage: EmbeddingUsage | None = None

    @property
    def vectors(self) -> list[list[float]]:
        """Return every embedding vector in response order."""
        return [item.embedding for item in self.data]

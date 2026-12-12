from collections.abc import Mapping
from typing import Any

import httpx2


class UpstageError(Exception):
    """Base exception for client, protocol, and API errors."""


class UpstageAPIError(UpstageError):
    """An HTTP error returned by the Upstage API."""

    def __init__(self, status_code: int, message: str, *, body: Any = None) -> None:
        self.status_code = status_code
        self.body = body
        super().__init__(f"Upstage API returned HTTP {status_code}: {message}")


class UpstageResponseError(UpstageError):
    """A successful HTTP response that could not be decoded as expected."""


def raise_for_api_error(response: httpx2.Response) -> None:
    """Raise a structured error when the API returned a non-success status."""
    if response.is_success:
        return

    try:
        body: Any = response.json()
    except ValueError:
        body = response.text

    message = body
    if isinstance(body, Mapping):
        error = body.get("error", body)
        message = error.get("message", error) if isinstance(error, Mapping) else error

    raise UpstageAPIError(response.status_code, str(message), body=body)

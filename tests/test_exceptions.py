import httpx2
import pytest

from upstageai.exceptions import (
    UpstageAPIError,
    UpstageError,
    UpstageResponseError,
    raise_for_api_error,
)


def test_raise_for_api_error_translates_http_error() -> None:
    response = httpx2.Response(429, json={"error": {"message": "slow down"}})

    with pytest.raises(UpstageAPIError, match="slow down") as error:
        raise_for_api_error(response)

    assert error.value.status_code == 429
    assert error.value.body["error"]["message"] == "slow down"


def test_raise_for_api_error_accepts_plain_text_and_top_level_message() -> None:
    with pytest.raises(UpstageAPIError, match="bad request") as error:
        raise_for_api_error(httpx2.Response(400, text="bad request"))

    assert error.value.body == "bad request"

    with pytest.raises(UpstageAPIError, match="invalid key") as error:
        raise_for_api_error(httpx2.Response(401, json={"message": "invalid key"}))

    assert error.value.status_code == 401


def test_raise_for_api_error_accepts_a_string_error_field() -> None:
    with pytest.raises(UpstageAPIError, match="permission denied") as error:
        raise_for_api_error(httpx2.Response(403, json={"error": "permission denied"}))

    assert error.value.body == {"error": "permission denied"}


def test_raise_for_api_error_accepts_a_non_mapping_body() -> None:
    with pytest.raises(UpstageAPIError) as error:
        raise_for_api_error(httpx2.Response(400, json=["bad", "request"]))

    assert error.value.status_code == 400
    assert error.value.body == ["bad", "request"]


def test_raise_for_api_error_accepts_an_empty_body() -> None:
    with pytest.raises(UpstageAPIError) as error:
        raise_for_api_error(httpx2.Response(500, text=""))

    assert error.value.status_code == 500
    assert error.value.body == ""


def test_raise_for_api_error_allows_success() -> None:
    raise_for_api_error(httpx2.Response(200, json={"ok": True}))


def test_exception_hierarchy() -> None:
    assert issubclass(UpstageAPIError, UpstageError)
    assert issubclass(UpstageResponseError, UpstageError)

import base64
from io import BytesIO

import pytest

from upstageai._multipart import (
    image_data_url,
    open_multipart_file,
    open_multipart_files,
)

PDF_BYTES = b"%PDF-1.7\n..."
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"rest"
JPEG_BYTES = b"\xff\xd8\xff" + b"rest"
GIF_BYTES = b"GIF89a" + b"rest"
WEBP_BYTES = b"RIFF\x00\x00\x00\x00WEBP" + b"rest"


class NamedBytesIO(BytesIO):
    name = "picked.bin"


def _read(opened):
    return opened[1].read()


def test_open_multipart_file_detects_pdf_bytes():
    with open_multipart_file(PDF_BYTES, "document") as opened:
        assert opened[0] == "document.pdf"
        assert opened[2] == "application/pdf"
        assert _read(opened) == PDF_BYTES


def test_open_multipart_file_replaces_the_default_extension():
    with open_multipart_file(PNG_BYTES, "upload.txt", "text/plain") as opened:
        assert opened[0] == "upload.png"
        assert opened[2] == "image/png"


def test_open_multipart_file_detects_jpeg_gif_and_webp_bytes():
    for data, name, content_type in (
        (JPEG_BYTES, "document.jpg", "image/jpeg"),
        (GIF_BYTES, "document.gif", "image/gif"),
        (WEBP_BYTES, "document.webp", "image/webp"),
    ):
        with open_multipart_file(data, "document") as opened:
            assert opened[0] == name
            assert opened[2] == content_type


def test_open_multipart_file_keeps_unknown_bytes_as_given():
    with open_multipart_file(b"plain text", "document.txt", "text/plain") as opened:
        assert opened[0] == "document.txt"
        assert opened[2] == "text/plain"
        assert _read(opened) == b"plain text"


def test_open_multipart_file_uses_path_metadata(tmp_path):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(PDF_BYTES)

    with open_multipart_file(path, "document") as opened:
        assert opened[0] == "invoice.pdf"
        assert opened[2] == "application/pdf"
        assert _read(opened) == PDF_BYTES


def test_open_multipart_file_preserves_file_object_name():
    with open_multipart_file(NamedBytesIO(PNG_BYTES), "document") as opened:
        assert opened[0] == "picked.bin"
        assert opened[2] == "application/octet-stream"
        assert _read(opened) == PNG_BYTES


def test_open_multipart_files_prepares_every_document():
    with open_multipart_files([PDF_BYTES, PNG_BYTES], "document") as opened:
        assert [item[0] for item in opened] == ["document.pdf", "document.png"]
        assert [item[2] for item in opened] == ["application/pdf", "image/png"]


def test_open_multipart_file_rejects_unsupported_input():
    with (
        pytest.raises(TypeError, match="paths, bytes, or binary file objects"),
        open_multipart_file(1, "document"),  # type: ignore
    ):
        pass


def test_image_data_url_encodes_bytes():
    assert image_data_url(PNG_BYTES) == (
        "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()
    )


def test_image_data_url_passes_through_urls_and_data_urls():
    for value in ("https://example.com/doc.png", "data:image/png;base64,AAA"):
        assert image_data_url(value) == value


def test_image_data_url_reads_paths(tmp_path):
    path = tmp_path / "invoice.pdf"
    path.write_bytes(PDF_BYTES)

    assert image_data_url(path) == (
        "data:application/pdf;base64," + base64.b64encode(PDF_BYTES).decode()
    )

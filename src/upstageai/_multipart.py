import base64
import mimetypes
from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import BinaryIO

FileInput = str | PathLike[str] | BinaryIO | bytes
MultipartFile = tuple[str, BinaryIO, str]

_IMAGE_FALLBACK = "image/png"

_SIGNATURES: tuple[tuple[bytes, str, str], ...] = (
    (b"%PDF", "application/pdf", ".pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png", ".png"),
    (b"\xff\xd8\xff", "image/jpeg", ".jpg"),
    (b"GIF87a", "image/gif", ".gif"),
    (b"GIF89a", "image/gif", ".gif"),
)


def _sniff(data: bytes) -> tuple[str, str] | None:
    """Return the content type and suffix for well-known binary signatures."""
    for magic, content_type, suffix in _SIGNATURES:
        if data.startswith(magic):
            return content_type, suffix
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    return None


def content_type_for(filename: str, default: str = "application/octet-stream") -> str:
    """Guess a content type from a filename."""
    return mimetypes.guess_type(filename)[0] or default


def _multipart_tuple(
    stack: ExitStack,
    source: FileInput,
    default_name: str,
    default_content_type: str,
) -> MultipartFile:
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        detected = _sniff(data)
        if detected is None:
            return (
                default_name,
                BytesIO(data),
                content_type_for(default_name, default_content_type),
            )
        content_type, suffix = detected
        return (
            Path(default_name).with_suffix(suffix).name,
            BytesIO(data),
            content_type,
        )

    if isinstance(source, (str, PathLike)):
        path = Path(source)
        handle = stack.enter_context(path.open("rb"))
        return (
            path.name,
            handle,
            content_type_for(path.name, default_content_type),
        )

    if not hasattr(source, "read"):
        msg = "Files must be paths, bytes, or binary file objects"
        raise TypeError(msg)

    name = getattr(source, "name", default_name)
    filename = Path(str(name)).name if name else default_name
    return (
        filename,
        source,
        content_type_for(filename, default_content_type),
    )


@contextmanager
def open_multipart_file(
    source: FileInput,
    default_name: str,
    default_content_type: str = "application/octet-stream",
) -> Generator[MultipartFile]:
    """Prepare one multipart tuple, closing only handles opened here."""
    with ExitStack() as stack:
        yield _multipart_tuple(stack, source, default_name, default_content_type)


@contextmanager
def open_multipart_files(
    sources: Sequence[FileInput],
    default_name: str,
    default_content_type: str = "application/octet-stream",
) -> Generator[list[MultipartFile]]:
    """Prepare many multipart tuples, closing only handles opened here."""
    with ExitStack() as stack:
        files = [
            _multipart_tuple(stack, source, default_name, default_content_type)
            for source in sources
        ]
        yield files


def image_data_url(source: FileInput) -> str:
    """Return a URL or data URL suitable for an ``image_url`` content item."""
    if isinstance(source, str) and source.startswith(
        ("http://", "https://", "data:"),
    ):
        return source

    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        detected = _sniff(data)
        content_type = detected[0] if detected else _IMAGE_FALLBACK
    elif isinstance(source, (str, PathLike)):
        path = Path(source)
        data = path.read_bytes()
        content_type = content_type_for(path.name, _IMAGE_FALLBACK)
    elif hasattr(source, "read"):
        data = source.read()
        name = getattr(source, "name", "document.png")
        content_type = content_type_for(Path(str(name)).name, _IMAGE_FALLBACK)
    else:
        msg = "Documents must be URLs, paths, bytes, or binary file objects"
        raise TypeError(msg)

    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{content_type};base64,{encoded}"

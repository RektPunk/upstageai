from pathlib import Path

import pytest


def _build_pdf(lines: list[str]) -> bytes:
    """Build a small text-only PDF without extra dependencies."""
    content = (
        "BT /F1 18 Tf 72 720 Td 20 TL\n"
        + "\n".join(f"({line}) Tj T*" for line in lines)
        + "\nET"
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
        (
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content.encode("latin-1")
            + b"\nendstream"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"

    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n".encode()
    pdf += b"0000000000 65535 f \n"
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n".encode()
    pdf += (
        b"trailer\n<< /Size "
        + str(len(objects) + 1).encode()
        + b" /Root 1 0 R >>\nstartxref\n"
        + str(xref).encode()
        + b"\n%%EOF\n"
    )
    return bytes(pdf)


@pytest.fixture(scope="session")
def invoice_pdf() -> bytes:
    """A one-page invoice used by classify, extract, and parse tests."""
    return _build_pdf(
        [
            "INVOICE",
            "Vendor: Acme Corp",
            "Total: $42.00",
            "Due Date: 2026-01-15",
        ],
    )


@pytest.fixture
def text_documents(tmp_path: Path) -> tuple[Path, Path]:
    """Two small text documents used by file search tests."""
    handbook = tmp_path / "handbook.txt"
    handbook.write_text(
        "Refund policy: refunds take five business days.",
        encoding="utf-8",
    )
    faq = tmp_path / "faq.txt"
    faq.write_text(
        "Shipping: orders ship within two business days.",
        encoding="utf-8",
    )
    return handbook, faq

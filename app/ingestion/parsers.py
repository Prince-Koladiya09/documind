"""PDF text extraction with page numbers (PyMuPDF, falling back to pdfplumber)."""

from __future__ import annotations

import re
from pathlib import Path

from app.core.logging import get_logger

log = get_logger(__name__)

_WS = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")
# lines that start a new list item / numbered heading / reference
_LIST_START = re.compile(r"^(\d+(\.\d+)*\.?\s+\S|[•●▪\-–*]\s|\(\d+\)\s|\[\d+\]\s)")


def clean_text(text: str) -> str:
    """Normalise whitespace, de-hyphenate line breaks and drop control characters."""
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = _WS.sub(" ", text)
    text = _BLANKS.sub("\n\n", text)
    return text.strip()


def strip_diagram_noise(raw: str) -> str:
    """Pages that are mostly one-word-per-line (attention heat-maps, plots, tick labels) are noise.

    If a page looks like that, keep only the long lines (figure captions) and drop the rest.
    """
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) < 25:
        return raw
    tiny = sum(1 for ln in lines if len(ln.split()) <= 2)
    if tiny / len(lines) < 0.8:
        return raw
    return "\n".join(ln for ln in lines if len(ln.split()) >= 6)


def reflow(text: str) -> str:
    """Join hard-wrapped lines into paragraphs.

    A line break is kept only when the previous line is clearly short (end of a paragraph
    or a heading) or the next line starts a list item / numbered heading.
    """
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        max_len = max(len(ln) for ln in lines)
        out = [lines[0]]
        for prev, cur in zip(lines, lines[1:]):
            short = len(prev) < 0.7 * max_len
            if short or _LIST_START.match(cur):
                out.append(cur)
            else:
                out[-1] += " " + cur
        paragraphs.append("\n".join(out))
    return "\n\n".join(paragraphs)


def process_page(raw: str) -> str:
    return reflow(clean_text(strip_diagram_noise(raw)))


def _parse_pymupdf(path: Path) -> list[tuple[int, str]]:
    import pymupdf as fitz  # PyMuPDF

    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            pages.append((i, process_page(page.get_text("text"))))
    return pages


def _parse_pdfplumber(path: Path) -> list[tuple[int, str]]:
    import pdfplumber

    pages = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            pages.append((i, process_page(page.extract_text() or "")))
    return pages


def parse_pdf(path: str | Path) -> list[tuple[int, str]]:
    """Return ``[(page_number, text), ...]`` (1-indexed). Empty pages are kept so numbering is stable."""
    path = Path(path)
    try:
        pages = _parse_pymupdf(path)
        if any(t for _, t in pages):
            return pages
        log.warning("pymupdf returned no text, trying pdfplumber", extra={"fields": {"file": path.name}})
    except Exception as exc:  # noqa: BLE001
        log.warning("pymupdf failed, trying pdfplumber", extra={"fields": {"file": path.name, "error": str(exc)}})
    return _parse_pdfplumber(path)

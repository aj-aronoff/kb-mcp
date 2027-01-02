# kb-mcp - an MCP server over a chunked, citation-carrying knowledge base.
# Copyright (C) 2026  Avram (A.J.) Aronoff
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version. It is distributed WITHOUT ANY WARRANTY; without even the implied
# warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# Affero General Public License for more details, in LICENSE or at
# <https://www.gnu.org/licenses/>.

"""Text extraction with provenance, one function per format.

Every extractor returns a list of :class:`Page`. Formats without pages (Markdown,
plain text) return a single page with ``number=None`` rather than pretending to
paginate, so a citation never claims a page that does not exist.

PDFs have two backends and prefer the better one:

* ``pdftotext`` (poppler) when the binary is on PATH. A page with columns is read one
  column at a time (see ``columns.py``), and any other with ``-layout``, which keeps
  the rows of a table together.
* ``pypdf`` otherwise — a pure-Python fallback so the project runs with no system
  dependency, which is what makes the repo portable for anyone who clones it.

Which backend ran is recorded on the page, because extraction quality is part of
provenance: the same PDF chunked through two backends is not the same input.

A picture is a :class:`Page` of its own, so its words never mix with the text around
it. It holds the publisher's description (see ``pictures.py``), which needs pypdf.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

from .chunking import normalise
from .columns import read_columns
from .pictures import picture_descriptions

__all__ = ["Page", "extract", "extract_pdf", "extract_text", "SUPPORTED_SUFFIXES"]

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt", ".markdown"}


@dataclass(frozen=True, slots=True)
class Page:
    """Normalised text for one page (or one whole non-paginated document).

    With ``picture`` set it is not the page's text but what is known about one of its
    pictures, and there may be several for the same ``number``.
    """

    number: int | None
    text: str
    backend: str
    picture: bool = False


def _pdftotext_available() -> bool:
    return shutil.which("pdftotext") is not None


def extract_pdf(path: Path) -> list[Page]:
    """Extract a PDF page by page, preferring poppler, falling back to pypdf.

    The pictures come after all of the text.
    """
    if _pdftotext_available():
        pages = _extract_pdf_poppler(path)
    else:
        pages = _extract_pdf_pypdf(path)
    return pages + _described_pictures(path)


def _described_pictures(path: Path) -> list[Page]:
    """One Page for each picture the publisher described."""
    try:
        described = picture_descriptions(path)
    except ImportError:
        print(f"  pypdf is not installed: pictures not indexed in {path.name}", file=sys.stderr)
        return []
    except Exception as exc:  # the text is good, so a damaged description must not lose it
        print(f"  pictures not indexed in {path.name}: {type(exc).__name__}", file=sys.stderr)
        return []
    return [
        Page(number, normalise(f"Picture: {text}"), "pypdf", picture=True)
        for number, text in described
    ]


def _page_count_poppler(path: Path) -> int:
    """Ask poppler how many pages there are; 0 if it cannot say."""
    if shutil.which("pdfinfo") is None:
        return 0
    result = subprocess.run(
        ["pdfinfo", str(path)], capture_output=True, text=True, check=False
    )
    for line in result.stdout.splitlines():
        if line.startswith("Pages:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return 0
    return 0


def _extract_pdf_poppler(path: Path) -> list[Page]:
    total = _page_count_poppler(path)
    if total <= 0:
        # Cannot enumerate pages: extract whole and report it as unpaginated
        # rather than inventing page numbers.
        result = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        return [Page(None, normalise(result.stdout), "pdftotext")]

    try:
        columns = read_columns(path)
    except (subprocess.CalledProcessError, ElementTree.ParseError) as exc:
        # Such as an old pdftotext. A PDF that cannot be read at all still raises below.
        print(f"  columns not separated in {path.name}: {type(exc).__name__}", file=sys.stderr)
        columns = {}
    pages: list[Page] = []
    for number in range(1, total + 1):
        if number in columns:
            pages.append(Page(number, normalise(columns[number]), "pdftotext columns"))
            continue
        result = subprocess.run(
            ["pdftotext", "-layout", "-f", str(number), "-l", str(number), str(path), "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        body = normalise(result.stdout)
        if body.strip():
            pages.append(Page(number, body, "pdftotext"))
    return pages


def _extract_pdf_pypdf(path: Path) -> list[Page]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "No PDF backend available: install poppler-utils (for pdftotext) "
            "or `pip install 'kb-mcp[pdf]'` for the pypdf fallback."
        ) from exc

    reader = PdfReader(str(path))
    pages: list[Page] = []
    for index, page in enumerate(reader.pages, start=1):
        body = normalise(page.extract_text() or "")
        if body.strip():
            pages.append(Page(index, body, "pypdf"))
    return pages


def extract_text(path: Path) -> list[Page]:
    """Read a Markdown or plain-text file as a single unpaginated page."""
    body = normalise(path.read_text(encoding="utf-8", errors="replace"))
    return [Page(None, body, "text")] if body.strip() else []


def extract(path: Path) -> list[Page]:
    """Dispatch on suffix. Unsupported suffixes return no pages, not an error."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix in {".md", ".markdown", ".txt"}:
        return extract_text(path)
    return []

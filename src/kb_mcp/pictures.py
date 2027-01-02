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
"""The publisher's own descriptions of the pictures in a PDF.

An accessible PDF carries a description of each picture, for people who use a screen
reader. Indexing those lets a picture be found. Nothing here looks at the picture: one
without a description is not reported, and no description is ever made up.
"""

import re
from pathlib import Path

_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")


def picture_descriptions(path: Path) -> list[tuple[int, str]]:
    """(page number, description) for each picture that has a useful one, in order.

    Each description is given once, on the first page that has it. Raises ImportError
    without pypdf.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    root = _resolved(reader.trailer["/Root"].get("/StructTreeRoot"))
    if root is None:
        return []
    numbers = {
        page.indirect_reference.idnum: number
        for number, page in enumerate(reader.pages, start=1)
    }
    # A PDF may call a figure something else, and says so here.
    other_names = _resolved(root.get("/RoleMap")) or {}

    found: dict[str, int] = {}
    waiting = [(root.get("/K"), None)]
    # Each part of the file is read once. In a damaged or hostile PDF, parts can contain
    # each other, and the list of parts still to read would grow without end.
    seen = set()
    while waiting:
        part, page = waiting.pop()
        if hasattr(part, "idnum"):  # a reference to something elsewhere in the PDF
            if (part.idnum, part.generation) in seen:
                continue
            seen.add((part.idnum, part.generation))
        part = _resolved(part)
        if isinstance(part, list):
            waiting.extend((item, page) for item in reversed(part))
        elif isinstance(part, dict):
            # A part is on the page it names, or else on that of the part it is in.
            if "/Pg" in part:
                page = numbers.get(part.raw_get("/Pg").idnum, page)
            role = _resolved(part.get("/S"))
            if "/Figure" in (role, _resolved(other_names.get(role))):
                text = _clean(_resolved(part.get("/Alt")))
                if "/Pg" not in part:
                    page = _page_of_content(part, numbers) or page
                if text and page is not None:
                    found.setdefault(text, page)
            waiting.append((part.get("/K"), page))
    return sorted(((page, text) for text, page in found.items()), key=lambda item: item[0])


def _resolved(item):
    """The thing itself, if this is a reference to something elsewhere in the PDF."""
    return item.get_object() if hasattr(item, "get_object") else item


def _page_of_content(figure, numbers: dict[int, int]) -> int | None:
    """The page named by what is inside a figure, for one that does not name its own."""
    inside = _resolved(figure.get("/K"))
    for item in inside if isinstance(inside, list) else [inside]:
        item = _resolved(item)
        if isinstance(item, dict) and "/Pg" in item:
            return numbers.get(item.raw_get("/Pg").idnum)
    return None


def _clean(description) -> str:
    """The description on one line, or "" if it says nothing about the content."""
    if isinstance(description, bytes):  # pypdf could not tell how it was written
        description = description.decode("utf-8", errors="replace")
    text = " ".join(_CONTROL.sub(" ", str(description or "")).split())
    # One word is a label such as "background". Logos are on every document.
    if len(text.split()) < 2 or re.search(r"\blogo\b", text, re.IGNORECASE):
        return ""
    return text

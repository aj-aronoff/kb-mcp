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
"""Read a page that has columns one column at a time.

``pdftotext -layout`` copies what the page looks like, so a line of text runs straight
across both columns and every passage mixes two subjects. Here poppler says where each
block of text sits, and the blocks are put in reading order.

A table also has text side by side, and its rows must stay together. So a page is only
handled if it clearly has columns and shows no sign of a table. Any other is left to
``-layout``, which is never worse than it was.
"""

import re
import statistics
import subprocess
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

# All sizes are in points: 72 to the inch, so a US Letter page is 612 wide.
# A column has at least this many lines, half of them at least this wide. In the 30
# PDFs this was written against, prose columns measured 128 or more and table cells
# 80 or less.
MIN_LINES = 8
MIN_WIDTH = 120
# A line with fewer words than this may be a heading or a label, and is not counted.
MIN_WORDS = 3
# This many rows make a table. Two things within SAME_ROW of each other are in one row.
TABLE_ROWS = 4
SAME_ROW = 2

# A footer is one line below this much of the page height, with a page number at one
# end. It is read last, or it would come between the two columns.
FOOTER = 0.93
_PAGE_NUMBER = re.compile(r"^(page\s+)?\d{1,3}\b|\b\d{1,3}$", re.IGNORECASE)

_XHTML = "{http://www.w3.org/1999/xhtml}"
# Characters XML does not allow. Poppler copies them from a PDF as they are.
_NOT_XML = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


@dataclass(frozen=True, slots=True)
class Box:
    """Some text and where it is. ``top`` is measured down from the top of the page."""

    left: float
    top: float
    right: float
    bottom: float
    lines: tuple["Box", ...] = ()  # of a block
    text: str = ""  # of a line


@dataclass(frozen=True, slots=True)
class Gutter:
    """The space between two columns: where the left one ends and the right one starts."""

    start: float
    end: float

    @property
    def middle(self) -> float:
        return (self.start + self.end) / 2

    def crossed_by(self, box: Box) -> bool:
        """Does this belong to neither column?

        It reaches into both, or is mostly in the space between them, like a short
        title in the centre. Sticking out of one column a little does not count.
        """
        between = min(box.right, self.end) - max(box.left, self.start)
        return (
            box.left < self.start and box.right > self.end
            or between > (box.right - box.left) / 2
        )


def read_columns(path: Path) -> dict[int, str]:
    """The text, in reading order, of each page that has columns. Needs poppler.

    Every word poppler finds on such a page is in its text.
    """
    result = subprocess.run(
        ["pdftotext", "-q", "-bbox-layout", "-enc", "UTF-8", str(path), "-"],
        capture_output=True, check=True,
    )
    xml = _NOT_XML.sub("", result.stdout.decode("utf-8", errors="replace"))
    found = {}
    for number, page in enumerate(ElementTree.fromstring(xml).iter(_XHTML + "page"), start=1):
        blocks = [_block(element) for element in page.iter(_XHTML + "block")]
        width, height = float(page.get("width")), float(page.get("height"))
        gutter = _gutter(blocks, 0, width)
        if gutter is not None and not _has_table(blocks, gutter):
            found[number] = _read(blocks, width, height)
    return found


def _block(element) -> Box:
    """A block from poppler's XML, with its lines."""
    lines = tuple(
        Box(*_edges(line), text=" ".join(word.text or "" for word in line))
        for line in element.iter(_XHTML + "line")
    )
    return Box(*_edges(element), lines=lines)


def _edges(element) -> tuple[float, ...]:
    """Left, top, right and bottom."""
    return tuple(float(element.get(name)) for name in ("xMin", "yMin", "xMax", "yMax"))


def _read(blocks: list[Box], width: float, height: float) -> str:
    """The text of a page with columns, a blank line between blocks."""
    footer = [
        block for block in blocks
        if block.top > height * FOOTER and len(block.lines) == 1
        and _PAGE_NUMBER.search(block.lines[0].text.strip())
    ]
    body = [block for block in blocks if block not in footer]
    return "\n\n".join(
        "\n".join(line.text for line in block.lines)
        for block in _in_order(body, 0, width) + footer
    )


def _in_order(blocks: list[Box], left: float, right: float) -> list[Box]:
    """Top to bottom, taking each column in turn wherever there are columns.

    A block that reaches across the columns, such as a heading, divides the page:
    both columns above it are read before it, and both below it after.
    """
    blocks = sorted(blocks, key=lambda b: (b.top, b.left))
    gutter = _gutter(blocks, left, right)
    if gutter is None:
        return blocks
    ordered: list[Box] = []
    beside: list[Box] = []  # the blocks since the last one that reached across

    def read_beside() -> None:
        # Each side may have columns of its own, as when two pages are on one sheet.
        first = [b for b in beside if (b.left + b.right) / 2 < gutter.middle]
        second = [b for b in beside if b not in first]
        ordered.extend(_in_order(first, left, gutter.middle))
        ordered.extend(_in_order(second, gutter.middle, right))
        beside.clear()

    for block in blocks:
        if gutter.crossed_by(block):
            read_beside()
            ordered.append(block)
        else:
            beside.append(block)
    read_beside()
    return ordered


def _gutter(blocks: list[Box], left: float, right: float) -> Gutter | None:
    """The space between two columns, or None if there are not two."""
    lines = [line for b in blocks for line in b.lines if len(line.text.split()) >= MIN_WORDS]
    best = None
    for step in range(30, 71):  # columns can be unequal, but not wildly
        x = left + (right - left) * step / 100
        before = [line for line in lines if line.right <= x]
        after = [line for line in lines if line.left >= x]
        if min(len(before), len(after)) < MIN_LINES:
            continue
        if min(_usual_width(before), _usual_width(after)) < MIN_WIDTH:
            continue
        # Side by side, not one after the other.
        level = sum(any(a.top < b.bottom and b.top < a.bottom for b in after) for a in before)
        if level < MIN_LINES / 2:
            continue
        across = len(lines) - len(before) - len(after)
        score = (min(len(before), len(after)) - across, -abs(step - 50))
        if best is None or score > best[0]:
            space = Gutter(max(line.right for line in before), min(line.left for line in after))
            best = (score, space)
    return None if best is None else best[1]


def _usual_width(lines: list[Box]) -> float:
    """The median, so that headings and the ends of paragraphs make no difference."""
    return statistics.median(line.right - line.left for line in lines)


def _has_table(blocks: list[Box], gutter: Gutter) -> bool:
    """Is there any sign of a table on this page?

    Either rows of narrow cells on one side of the gutter, or wide cells on both sides
    that keep starting level with each other. Columns of prose can have level lines
    too, but there most lines carry on a sentence, and so start with a small letter.
    """
    sides: tuple[list[Box], list[Box]] = ([], [])
    for block in blocks:
        if not gutter.crossed_by(block):
            sides[(block.left + block.right) / 2 >= gutter.middle].append(block)

    for side in sides:
        cells = [x for b in side for x in b.lines if x.right - x.left < MIN_WIDTH]
        in_rows = [
            cell for cell in cells
            if any(_same_row(cell, other) and other.left > cell.right for other in cells)
        ]
        if len({round(cell.top / SAME_ROW) for cell in in_rows}) >= TABLE_ROWS:
            return True

    if _mostly_level(*sides):
        return True
    first, second = ([line for block in side for line in block.lines] for side in sides)
    carried_on = sum(line.text[:1].islower() for line in first + second)
    return carried_on < len(first + second) / 4 and _mostly_level(first, second)


def _mostly_level(first: list[Box], second: list[Box]) -> bool:
    """Do most of these start at the same height as one on the other side?"""
    level = sum(any(_same_row(a, b) for b in second) for a in first)
    return level >= TABLE_ROWS and level > min(len(first), len(second)) / 2


def _same_row(a: Box, b: Box) -> bool:
    """Do these start at the same height?"""
    return abs(a.top - b.top) <= SAME_ROW

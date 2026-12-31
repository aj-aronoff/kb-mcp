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

"""Paragraph-aware chunking.

Design notes (the reasoning, not just the mechanics):

* **Offsets are the source of truth.** Every chunk is a half-open span
  ``[char_start, char_end)`` into the *normalised* document text. Chunks are
  built by choosing spans, never by concatenating strings, so a chunk's text is
  always exactly ``text[char_start:char_end]``. That makes provenance checkable:
  a caller can re-derive any chunk from the document and the offsets alone.

* **Paragraph boundaries are preferred, sentence boundaries are the fallback.**
  A chunk ends at a blank line where it can. A paragraph longer than the target
  is divided at sentence boundaries; a sentence longer than the target is hard
  split, because something has to give.

* **Overlap is taken backwards and snapped forwards.** The next chunk starts up
  to ``overlap`` characters before the previous chunk ended, then moves forward
  to the next sentence or word boundary so a chunk never opens mid-word.
  Consecutive chunks therefore overlap in the source: ``char_start`` of chunk
  *n+1* is less than ``char_end`` of chunk *n*. That is intended.

* **Size guarantee: no chunk exceeds ``target + overlap``.** The span a chunk is
  grouped from never exceeds ``target``; overlap then pulls ``char_start``
  backwards by up to ``overlap`` more. Callers sizing a context budget should
  use the sum, not the target.

* **Chunk ids are content addresses.** ``chunk_id`` is a hash of the source id,
  the span and the text, so re-ingesting unchanged input produces identical ids
  and the operation is idempotent.

Known limitation, stated rather than hidden: sentence splitting is regex-based
and will mis-split on abbreviations such as "Dr." or "e.g.". For retrieval this
costs very little — a chunk boundary one sentence early is not a wrong answer —
and the alternative is a sentence-segmentation dependency this project does not
need. See docs/CHUNKING.md.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from typing import Iterator

__all__ = [
    "Chunk",
    "normalise",
    "chunk_document",
    "DEFAULT_TARGET",
    "DEFAULT_OVERLAP",
    "DEFAULT_MIN",
]

DEFAULT_TARGET = 800
DEFAULT_OVERLAP = 150
DEFAULT_MIN = 120

# A paragraph break: a newline, optional whitespace, then another newline.
_PARA_BREAK = re.compile(r"\n[ \t]*\n")

# End of sentence: ., ! or ? possibly followed by a closing quote/bracket,
# then whitespace. The lookahead keeps the whitespace out of the match so the
# boundary lands immediately after the punctuation group.
_SENTENCE_END = re.compile(r"[.!?][\"'\u2019\u201d)\]]*(?=\s)")

_WORD_BOUNDARY = re.compile(r"\s")


@dataclass(frozen=True, slots=True)
class Chunk:
    """One retrievable span of a document."""

    chunk_id: str
    source_id: str
    ordinal: int
    page: int | None
    char_start: int
    char_end: int
    text: str

    def as_dict(self) -> dict:
        return asdict(self)


def normalise(raw: str) -> str:
    """Canonicalise text *before* any offset is computed.

    Line endings are unified, trailing spaces dropped, runs of three or more
    blank lines collapsed to two, and non-breaking spaces turned into ordinary
    ones. Offsets in a :class:`Chunk` refer to the string this returns, so
    normalisation must happen once, up front, and never again afterwards.
    """
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Half-open spans of each non-empty paragraph, in order."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _PARA_BREAK.finditer(text):
        if match.start() > pos:
            spans.append((pos, match.start()))
        pos = match.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _sentence_cuts(text: str, start: int, end: int) -> list[int]:
    """Offsets just after each sentence terminator inside ``[start, end)``."""
    return [start + m.end() for m in _SENTENCE_END.finditer(text[start:end])]


def _split_long_span(
    text: str, start: int, end: int, target: int
) -> Iterator[tuple[int, int]]:
    """Divide an over-long span at sentence boundaries, hard splitting if needed."""
    cuts = _sentence_cuts(text, start, end)
    cursor = start
    while end - cursor > target:
        # The furthest sentence boundary that still fits.
        candidates = [c for c in cuts if cursor < c <= cursor + target]
        if candidates:
            cut = candidates[-1]
        else:
            # No sentence boundary in range: fall back to a word boundary,
            # then to a hard split if even that is unavailable.
            window = text[cursor : cursor + target]
            space = window.rfind(" ")
            cut = cursor + space + 1 if space > target // 2 else cursor + target
        yield cursor, cut
        cursor = cut
    if cursor < end:
        yield cursor, end


def _snap_forward(text: str, pos: int, limit: int) -> int:
    """Move ``pos`` forward to a sentence boundary, else a word boundary.

    Never moves past ``limit``. Used to stop an overlapped chunk from opening
    in the middle of a word.
    """
    if pos <= 0:
        return 0
    window_end = min(limit, len(text))
    sentence = _SENTENCE_END.search(text, pos, window_end)
    if sentence is not None:
        after = sentence.end()
        while after < window_end and text[after].isspace():
            after += 1
        if after < limit:
            return after
    word = _WORD_BOUNDARY.search(text, pos, window_end)
    if word is not None:
        after = word.end()
        while after < window_end and text[after].isspace():
            after += 1
        if after < limit:
            return after
    return pos


def _make_id(source_id: str, start: int, end: int, body: str) -> str:
    digest = hashlib.sha256(
        f"{source_id}\x00{start}\x00{end}\x00{body}".encode("utf-8")
    ).hexdigest()
    return digest[:16]


def chunk_document(
    text: str,
    source_id: str,
    *,
    page: int | None = None,
    target: int = DEFAULT_TARGET,
    overlap: int = DEFAULT_OVERLAP,
    minimum: int = DEFAULT_MIN,
    normalised: bool = False,
    start_ordinal: int = 0,
) -> list[Chunk]:
    """Chunk one document (or one page of one) into overlapping spans.

    ``text`` is normalised first unless ``normalised=True``, in which case the
    caller guarantees it has already been through :func:`normalise` — which
    matters, because offsets are only meaningful against the normalised form.

    A trailing chunk shorter than ``minimum`` is merged back into its
    predecessor rather than left as a fragment -- but only when the merged span
    still fits inside ``target``. No chunk ever exceeds ``target``; that
    guarantee takes precedence over tidying up a short tail.
    """
    if target <= 0:
        raise ValueError("target must be positive")
    if not 0 <= overlap < target:
        raise ValueError("overlap must be >= 0 and < target")

    body = text if normalised else normalise(text)
    if not body.strip():
        return []

    # 1. Group paragraphs greedily into spans no longer than the target.
    grouped: list[tuple[int, int]] = []
    current: tuple[int, int] | None = None
    for p_start, p_end in _paragraph_spans(body):
        if p_end - p_start > target:
            if current is not None:
                grouped.append(current)
                current = None
            grouped.extend(_split_long_span(body, p_start, p_end, target))
            continue
        if current is None:
            current = (p_start, p_end)
        elif p_end - current[0] <= target:
            current = (current[0], p_end)
        else:
            grouped.append(current)
            current = (p_start, p_end)
    if current is not None:
        grouped.append(current)

    if not grouped:
        return []

    # 2. Merge a runt tail into its predecessor -- but never past the target.
    #    Merging two spans can exceed `target`, so the cap is checked first. A
    #    slightly short final chunk is harmless; an oversized one breaks the
    #    guarantee every caller relies on.
    if len(grouped) > 1:
        last_start, last_end = grouped[-1]
        if last_end - last_start < minimum:
            prev_start, _ = grouped[-2]
            if last_end - prev_start <= target:
                grouped[-2:] = [(prev_start, last_end)]

    # 3. Apply backward overlap, snapped forward off word boundaries.
    chunks: list[Chunk] = []
    for index, (start, end) in enumerate(grouped):
        if index > 0 and overlap:
            previous_start = grouped[index - 1][0]
            wanted = max(previous_start + 1, start - overlap)
            start = _snap_forward(body, wanted, start) if wanted < start else start
        piece = body[start:end]
        if not piece.strip():
            continue
        chunks.append(
            Chunk(
                chunk_id=_make_id(source_id, start, end, piece),
                source_id=source_id,
                ordinal=start_ordinal + len(chunks),
                page=page,
                char_start=start,
                char_end=end,
                text=piece,
            )
        )
    return chunks

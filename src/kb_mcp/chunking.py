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
need. See docs/corpus/CHUNKING.md.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from typing import Callable, Iterator

__all__ = [
    "Chunk",
    "normalise",
    "chunk_document",
    "DEFAULT_TARGET",
    "DEFAULT_OVERLAP",
    "DEFAULT_MIN",
    "DEFAULT_FLOOR",
]

DEFAULT_TARGET = 800
DEFAULT_OVERLAP = 150
DEFAULT_MIN = 120

# Below this many characters a chunk carries no retrievable meaning, and is
# dropped rather than indexed. Added 1 Jan 2027 after two 2-character chunks
# (both page numbers) reached the index and would have become unit vectors
# competing on cosine similarity against real content.
#
# Why 25, honestly. Two earlier versions of this comment justified the constant
# from a measured distribution, and BOTH described a rule the code no longer
# runs. The first quoted raw length where the floor compares stripped length.
# The second quoted `dropped: 2, 2, 10, 15, 24, 24` against `shortest
# survivor: 27` and called 25 "a gap of 24..27, three characters of margin" --
# but four of those six drops contain letters and are now kept unconditionally,
# so that margin was measured between a folio and a HEADING, which is not the
# boundary this constant sits on.
#
# Measured against the rule actually shipped (sub-floor AND page-number-shaped
# AND leading), over all 98 pages of the three PDFs in `corpus/`, 1 Jan 2027:
#
#   floor:   3   10   25   50  100  119  121
#   drops:   2    2    2    2    2    2    2      <- always the same two
#   lengths: both 2 chars, pages 28 and 30, both offset 0
#
# So on this corpus the constant discriminates NOTHING: every value from 3 to
# past DEFAULT_MIN removes exactly the two page-number folios and nothing else.
# There is no empirical margin to tune, and a comment claiming one invites a
# future reader to "retune" against noise.
#
# 25 is therefore a judgement about what a page number can look like, not a
# threshold the data chose: it clears decorated folios ("-- 12 --", "[ 7 ]") while
# staying far below any plausible line of content. It is NOT DEFAULT_MIN (120)
# because the floor DELETES where `minimum` MERGES; deletion wants the most
# conservative bound that still does the job, and the measurement above shows
# 25 does the whole job.
DEFAULT_FLOOR = 25

# What a page number looks like: one to three digits, either bare or decorated on
# BOTH sides ("- 12 -", "[7]", "(3)"). Everything else is kept, because keeping a
# page number costs a little noise and deleting content loses it. Kept on purpose:
# four digits (a year or an MQ reason code is likelier than a page past 999), and
# "12 / 340", which cannot be told from a date or a fraction.
_RULE = r"[\-\u2013\u2014|\u2022\u00b7]+"
_FOLIO = re.compile(
    rf"\d{{1,3}}|{_RULE}\s*\d{{1,3}}\s*{_RULE}|\[\s*\d{{1,3}}\s*\]|\(\s*\d{{1,3}}\s*\)"
)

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
    floor: int = DEFAULT_FLOOR,
    normalised: bool = False,
    start_ordinal: int = 0,
    protect_last: bool = True,
    on_drop: Callable[[int | None, int, int], None] | None = None,
) -> list[Chunk]:
    """Chunk one document (or one page of one) into overlapping spans.

    ``text`` is normalised first unless ``normalised=True``, in which case the
    caller guarantees it has already been through :func:`normalise` — which
    matters, because offsets are only meaningful against the normalised form.

    A trailing chunk shorter than ``minimum`` is merged back into its
    predecessor rather than left as a fragment -- but only when the merged span
    still fits inside ``target``. No chunk ever exceeds ``target``; that
    guarantee takes precedence over tidying up a short tail.

    **Mirroring that merge forward is not a reliable fix for a runt at the HEAD
    of a page** -- a page number, typically. The greedy grouper below already
    attempts a forward merge and abandons it when
    ``p_end - current[0] > target``, so whether a mirror would succeed depends
    on where the successor's boundary happens to fall. Both outcomes are real,
    measured 1 Jan 2027 on "28" followed by one long paragraph:

    - 5-character words (the real corpus): merged span **803** vs target 800,
      so the mirror is **refused**.
    - 9-character words: merged span **796** vs target 800, so the mirror
      **succeeds**.

    A mirrored merge would therefore fix some runts and silently miss others,
    with nothing in the output telling the two apart. **That unreliability is
    the argument for the floor** -- an earlier version of this docstring claimed
    the merge "cannot be mirrored", and the second case disproves it.

    So a chunk is **dropped** when its stripped text is shorter than ``floor``
    **and looks like a page number** (:data:`_FOLIO`) **and comes first**.

    **Matching the shape is the safety argument, and nothing weaker works.** An
    earlier version dropped any sub-floor chunk that led or that ``overlap``
    appeared to cover, on the reasoning that the loss was "one character of a
    page number". Both halves were false, because step 3 clamps a successor's
    start to ``previous_start + 1`` and then snaps it to a word boundary:

    - ``"Recovery Point Objective"`` before a long paragraph lost the whole word
      ``"Recovery"`` from the index.
    - A long paragraph before a short ``"Appendix B"`` heading deleted
      ``"Appendix"`` outright, at the shipped defaults.

    Of the six chunks the first version dropped from the real corpus, **four
    were alphabetic headings of one or two words.** The next version dropped
    anything without a letter, which deleted dates such as ``2027-01-01``. The
    invariant now is one sentence: **only a page number is ever dropped.**

    ``protect_last`` keeps the only surviving chunk of a call even when it is
    sub-floor. **Pass ``False`` when chunking one page of a larger document**:
    the unit this protects is the *document*, and a page holding nothing but its
    folio is exactly what the floor exists to drop.

    ``on_drop(page, char_start, length)`` is called for every drop -- never the
    text, which may be licensed, and ``page`` is ``None`` for an unpaginated
    document. Pass it to make the drops auditable; this module prints nothing.
    """
    if target <= 0:
        raise ValueError("target must be positive")
    if not 0 <= overlap < target:
        raise ValueError("overlap must be >= 0 and < target")
    if floor < 0:
        raise ValueError("floor must be >= 0")
    if floor >= target:
        raise ValueError("floor must be < target, or every chunk is a runt")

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
    spans: list[tuple[int, int, int, str]] = []
    for index, (start, end) in enumerate(grouped):
        if index > 0 and overlap:
            previous_start = grouped[index - 1][0]
            wanted = max(previous_start + 1, start - overlap)
            start = _snap_forward(body, wanted, start) if wanted < start else start
        piece = body[start:end]
        if piece.strip():
            spans.append((len(spans), start, end, piece))

    # 4. Drop sub-floor runts.
    #
    #    `protect_last` keeps the only survivor, so a short *document* is never
    #    reduced to nothing. It MUST be False for one page of a paginated
    #    document: reviewed 1 Jan 2027, where a per-call guard let
    #    chunk_document("28", page=7) return the very 2-character folio the
    #    floor exists to remove -- and silently, because on_drop was never
    #    reached. When the guard DOES fire nothing is reported, which is
    #    correct: nothing was dropped. A protected chunk is visible as a
    #    one-chunk document in ingest's own per-document counts.
    #    A chunk is dropped only when it is sub-floor AND SHAPED LIKE A PAGE
    #    NUMBER.
    #
    #    That shape is the whole safety argument, and it replaced a
    #    position/overlap test that was wrong in both directions (reviewed
    #    1 Jan 2027, third pass):
    #
    #      * Dropping a LEADING runt does not cost "one character", as an
    #        earlier docstring claimed. The successor's start is clamped to
    #        `previous_start + 1` and then snapped to a word boundary, so
    #        "Recovery Point Objective" + a long paragraph lost the whole word
    #        "Recovery" from the index.
    #      * `overlap > 0` does NOT prove the successor covers an interior
    #        runt, because of that same clamp. A long paragraph followed by a
    #        short heading deleted "Appendix B" outright at shipped defaults.
    #
    #    And it was not hypothetical: of the six chunks this floor dropped from
    #    the real corpus, FOUR were alphabetic headings of one or two words.
    #    Only the two all-digit folios should ever have gone.
    #
    #    So a drop now needs THREE things to be true at once, and the
    #    invariant is simple enough to state and to test:
    #
    #      1. sub-floor             -- shorter than `floor`, stripped
    #      2. matches _FOLIO        -- so a drop can only ever cost one to
    #                                  three digits and their decoration
    #      3. FIRST span of the call -- which is where, and only where, the
    #                                  defect was
    #
    #    Condition 3 was added on the fourth review pass, 1 Jan 2027, after a
    #    measured content loss the letter test alone did not prevent:
    #
    #      (''word ''*161) + "2059" + (''alpha ''*200)
    #
    #    At `overlap=0` -- permitted by the validation above and reachable as
    #    `ingest --overlap 0` -- the chunk "2059" was deleted outright and
    #    appeared in no other chunk; at `overlap=150` it survived. A corpus
    #    carrying numeric reason codes or one-cell table rows would lose them
    #    silently, and which way it went depended on a flag nobody connects to
    #    chunk contents.
    #
    #    A TRAILING folio is usually absorbed by the backward merge in step 2,
    #    but not always: that merge is refused when the result would exceed
    #    `target`. Overlap then gives the tail some preceding text, so at the
    #    default it is not a bare number either. At `overlap=0` it is: 799
    #    characters followed by "12" emits "12" as its own chunk (fifth pass,
    #    1 Jan 2027; this comment used to say that could not happen).
    #
    #    That chunk is KEPT on purpose. A number ending a page may be content,
    #    such as the last cell of a table, and losing content is worse than
    #    indexing noise. Measured on the three corpus PDFs at overlap 150 and 0: no letterless
    #    sub-floor chunk survives in any of them, so the cost today is nil.
    def droppable(sp: tuple[int, int, int, str]) -> bool:
        index, _start, _end, piece = sp
        if index != 0:
            return False
        stripped = piece.strip()
        return len(stripped) < floor and _FOLIO.fullmatch(stripped) is not None

    keep = [sp for sp in spans if not droppable(sp)]
    dropped = [sp for sp in spans if droppable(sp)]
    if not keep and protect_last and spans:
        # Restore ONE span, not every span. Under conditions 1-3 above only
        # the leading span is ever droppable, so `keep` can be empty only for
        # a one-span document and `spans[:1]` is already all of it -- but the
        # earlier `keep = spans` said something much stronger than its own
        # name, and with a hand-tuned floor below target it kept every runt
        # and reported none of them (reviewed 1 Jan 2027, fourth pass:
        # floor=700, target=800 kept chunks of 500 and 650 characters
        # silently). Written this way the guard cannot outgrow its name.
        keep, dropped = spans[:1], spans[1:]
    if on_drop is not None:
        for _index, start, _end, piece in dropped:
            on_drop(page, start, len(piece.strip()))

    chunks: list[Chunk] = []
    for _index, start, end, piece in keep:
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

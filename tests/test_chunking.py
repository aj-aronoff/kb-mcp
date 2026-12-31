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

"""Chunking is the part worth testing hardest: everything downstream trusts its offsets."""

import pytest

from kb_mcp.chunking import Chunk, chunk_document, normalise


def test_normalise_unifies_line_endings_and_collapses_blank_runs():
    assert normalise("a\r\n\r\n\r\n\r\nb") == "a\n\nb"
    assert normalise("trailing   \nnext") == "trailing\nnext"
    assert normalise("non\u00a0breaking") == "non breaking"
    assert normalise("\n\n padded \n\n") == " padded"


def test_empty_input_yields_no_chunks():
    assert chunk_document("", "s") == []
    assert chunk_document("   \n\n  ", "s") == []


def test_offsets_always_reproduce_the_text():
    """The core invariant: text == normalised_body[char_start:char_end]."""
    doc = "\n\n".join(f"Paragraph {i}. It says something about topic {i}." for i in range(40))
    body = normalise(doc)
    for chunk in chunk_document(doc, "s"):
        assert chunk.text == body[chunk.char_start : chunk.char_end]


def test_chunks_cover_the_document_without_gaps():
    doc = "\n\n".join(f"Para {i} with enough words to matter here." for i in range(30))
    chunks = chunk_document(doc, "s")
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(normalise(doc))
    for earlier, later in zip(chunks, chunks[1:]):
        # No gap: the next chunk starts at or before the previous one ends.
        assert later.char_start <= earlier.char_end


def test_overlap_is_applied_and_bounded():
    doc = "\n\n".join(f"Para {i} with enough words to matter here." for i in range(30))
    chunks = chunk_document(doc, "s", target=400, overlap=120)
    assert len(chunks) > 1
    assert any(b.char_start < a.char_end for a, b in zip(chunks, chunks[1:]))
    for earlier, later in zip(chunks, chunks[1:]):
        assert earlier.char_end - later.char_start <= 120


def test_overlapped_chunk_does_not_open_mid_word():
    doc = "\n\n".join(f"Sentence {i} ends here. Another sentence {i} follows." for i in range(25))
    body = normalise(doc)
    for chunk in chunk_document(doc, "s", target=300, overlap=100)[1:]:
        if chunk.char_start > 0:
            preceding = body[chunk.char_start - 1]
            assert preceding.isspace() or not body[chunk.char_start].isalnum()


def test_long_paragraph_is_split_near_the_target():
    doc = " ".join(f"word{i}" for i in range(2000))  # one giant paragraph
    chunks = chunk_document(doc, "s", target=500, overlap=0)
    assert len(chunks) > 3
    assert all(c.char_end - c.char_start <= 500 for c in chunks)


def test_unbroken_run_with_no_spaces_is_hard_split():
    doc = "x" * 2500
    chunks = chunk_document(doc, "s", target=400, overlap=0)
    assert all(c.char_end - c.char_start <= 400 for c in chunks)
    assert sum(c.char_end - c.char_start for c in chunks) == 2500


def test_runt_tail_is_merged_into_its_predecessor():
    doc = "\n\n".join(["A" * 700, "B" * 700, "tiny"])
    chunks = chunk_document(doc, "s", target=800, overlap=0, minimum=200)
    assert chunks[-1].text.endswith("tiny")
    assert len(chunks[-1].text) > len("tiny")


def test_ids_are_deterministic_so_reingest_is_idempotent():
    doc = "\n\n".join(f"Para {i} here with some length to it." for i in range(20))
    first = chunk_document(doc, "s")
    second = chunk_document(doc, "s")
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_ids_differ_across_sources_for_identical_text():
    doc = "Identical body text in two different documents entirely."
    assert chunk_document(doc, "a")[0].chunk_id != chunk_document(doc, "b")[0].chunk_id


def test_ordinals_are_sequential_and_respect_start_ordinal():
    doc = "\n\n".join(f"Para {i} with content." for i in range(12))
    chunks = chunk_document(doc, "s", target=200, start_ordinal=100)
    assert [c.ordinal for c in chunks] == list(range(100, 100 + len(chunks)))


def test_page_is_carried_through():
    chunks = chunk_document("Some page text here.", "s", page=7)
    assert all(c.page == 7 for c in chunks)
    assert chunk_document("Some text.", "s")[0].page is None


@pytest.mark.parametrize("target,overlap", [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_parameters_are_rejected(target, overlap):
    with pytest.raises(ValueError):
        chunk_document("text here", "s", target=target, overlap=overlap)


def test_chunk_is_frozen():
    chunk = chunk_document("Body text goes here.", "s")[0]
    assert isinstance(chunk, Chunk)
    with pytest.raises(Exception):
        chunk.text = "mutated"  # type: ignore[misc]


def test_no_chunk_exceeds_target_plus_overlap():
    """Regression, two bugs in one test.

    1. Merging a runt tail used to ignore the size cap and produce a chunk
       larger than ``target`` even with ``overlap=0``.
    2. The guarantee is ``target + overlap``, not ``target``: overlap pulls
       ``char_start`` backwards, so an overlapped chunk is legitimately longer
       than the span it was grouped from.
    """
    cases = [
        ("x" * 2500, 400, 0),
        (" ".join(f"word{i}" for i in range(2000)), 500, 0),
        ("\n\n".join(["A" * 700, "B" * 700, "tiny"]), 800, 0),
        ("\n\n".join(f"Para {i} text." for i in range(50)), 300, 50),
    ]
    for doc, target, overlap in cases:
        limit = target + overlap
        for chunk in chunk_document(doc, "s", target=target, overlap=overlap):
            assert chunk.char_end - chunk.char_start <= limit, (
                f"{len(chunk.text)} > {limit} for target={target} overlap={overlap}"
            )

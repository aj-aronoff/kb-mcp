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


# ── the floor: sub-minimum LEADING runts (added 1 Jan 2027) ──────────────────
#
# A page number at the head of a page became its own 2-character chunk, which
# would be embedded as a unit vector competing on cosine against real content.
#
# Most tests here use DEFAULT_OVERLAP, because an earlier version used
# overlap=0 throughout and so exercised a configuration ingest never ships.
#
# An earlier version of THIS comment then went further and claimed that every
# test uses DEFAULT_OVERLAP and that the floor "refuses overlap=0 outright".
# Both halves were false -- several tests below parametrize overlap=0 on
# purpose, and no code path ever refused it. The gap that wording papered over
# was real (at overlap=0 a letterless INTERIOR runt was deleted, not covered),
# and it is closed by the drop rule requiring the LEADING span, not by any
# refusal. Tests for that are at the end of this section.

from kb_mcp.chunking import DEFAULT_FLOOR, DEFAULT_OVERLAP  # noqa: E402


def _page_with_leading_runt(word: str = "word") -> str:
    """A 2-char folio, then a paragraph too big for the grouper to absorb it."""
    return "28\n\n" + ((word + " ") * 160).strip()


# ── the premise, stated honestly ─────────────────────────────────────────────

@pytest.mark.parametrize("word,fits", [("word", False), ("wordword", True)])
def test_a_forward_merge_sometimes_fits_and_sometimes_does_not(word, fits):
    """Why the floor exists: mirroring the trailing merge is UNRELIABLE.

    Not "impossible" -- an earlier docstring claimed that and was wrong. The
    merge succeeds or is refused depending on where the successor's boundary
    falls, and nothing in the output distinguishes the two.
    """
    spans = [
        (c.char_start, c.char_end)
        for c in chunk_document(_page_with_leading_runt(word), "s",
                                target=800, overlap=0, floor=0)
    ]
    runt, successor = spans[0], spans[1]
    assert runt[1] - runt[0] < DEFAULT_FLOOR
    assert ((successor[1] - runt[0]) <= 800) is fits


# ── parameter validation ─────────────────────────────────────────────────────

# ── the invariant: no chunk containing a letter is ever dropped ──────────────
#
# This replaced a position/overlap test that was wrong in both directions, and
# that had deleted four real headings from the production index. The earlier
# test here asserted the broken invariant VACUOUSLY -- with DEFAULT_OVERLAP its
# fixture produced zero drops, so both of its assertions held without the drop
# path ever running. A test that cannot fail is worse than no test.

def test_a_leading_heading_is_never_dropped():
    """Dropping a leading runt costs a WORD, not "one character".

    The successor's start is clamped to previous_start + 1 and snapped to a
    word boundary, so this lost "Recovery" from the index entirely.
    """
    text = "Recovery Point Objective\n\n" + ("word " * 160).strip()
    chunks = chunk_document(text, "s", target=800, overlap=DEFAULT_OVERLAP)
    assert any("Recovery" in c.text for c in chunks)


def test_an_interior_heading_is_never_dropped_even_though_overlap_is_set():
    """`overlap > 0` does NOT prove the successor covers an interior runt.

    A long (>target) paragraph followed by a short heading: the successor's
    start lands inside the runt, and "Appendix" was deleted outright at the
    shipped defaults.
    """
    text = (("word " * 161).strip() + "\n\nAppendix B\n\n"
            + ("alpha " * 200).strip())
    chunks = chunk_document(text, "s", target=800, overlap=DEFAULT_OVERLAP)
    assert any("Appendix" in c.text for c in chunks)


@pytest.mark.parametrize("runt", ["28", "7", "340", "-- 12 --", "(3)", "[ 7 ]",
                                  "\u2013 5 \u2013"])
def test_page_numbers_are_dropped(runt):
    chunks = chunk_document(runt + "\n\n" + ("word " * 160).strip(), "s",
                            target=800, overlap=DEFAULT_OVERLAP)
    assert all(c.text.strip() != runt for c in chunks)


@pytest.mark.parametrize("runt", ["A", "B.1", "Note", "Appendix B", "Results",
                                  "iv."])
def test_runts_containing_a_letter_are_kept(runt):
    """Including "iv." -- a roman-numeral folio, which this deliberately keeps.

    The test is "contains a letter", not "looks like a page number", so a
    roman folio survives as a 3-character chunk. That is the intended bias:
    the cost of keeping a little noise is bounded, and the cost of the clever
    version is losing a heading, which is what the previous design did four
    times on the real corpus.
    """
    chunks = chunk_document(runt + "\n\n" + ("word " * 160).strip(), "s",
                            target=800, overlap=DEFAULT_OVERLAP)
    assert any(runt in c.text for c in chunks), f"{runt!r} lost from the index"


@pytest.mark.parametrize("overlap", [0, 50, DEFAULT_OVERLAP])
def test_no_dropped_chunk_ever_contains_a_letter(overlap):
    """The invariant itself, across shapes and every shipped overlap."""
    bodies = [
        "Recovery Point Objective\n\n" + ("word " * 160).strip(),
        ("word " * 161).strip() + "\n\nAppendix B\n\n" + ("alpha " * 200).strip(),
        "28\n\n" + ("word " * 160).strip(),
        "x" * 795 + "\n\nResults\n\n" + "y" * 799,
    ]
    for text in bodies:
        dropped: list[str] = []
        chunk_document(text, "s", target=800, overlap=overlap,
                       on_drop=lambda pg, at, n: dropped.append(
                           text[at:].strip()[:n]))
        for frag in dropped:
            assert not any(c.isalpha() for c in frag), f"dropped {frag!r}"


@pytest.mark.parametrize("floor", [-1, 800, 99999])
def test_invalid_floor_is_rejected(floor):
    with pytest.raises(ValueError, match="floor must be"):
        chunk_document("x" * 900, "s", target=800, overlap=150, floor=floor)


def test_an_oversized_floor_raises_instead_of_keeping_everything():
    """A floor above target once kept every chunk -- the opposite of its name."""
    with pytest.raises(ValueError):
        chunk_document(_page_with_leading_runt(), "s",
                       target=800, overlap=150, floor=5000)


# ── the drop itself, on the production overlap ───────────────────────────────

def test_sub_floor_chunk_is_dropped_at_the_shipped_overlap():
    chunks = chunk_document(_page_with_leading_runt(), "s",
                            target=800, overlap=DEFAULT_OVERLAP)
    assert all(len(c.text.strip()) >= DEFAULT_FLOOR for c in chunks)
    assert not any(c.text.strip() == "28" for c in chunks)


@pytest.mark.parametrize("runt", ["2027-01-01", "1/1/2027", "2059", "2027", "1.2.3",
                                  "$12.50", "50%", "555-0100", "12/31", "9/11", "24/7",
                                  "1/2", "12 / 340", ".5", "-5", "3.", "+12"])
def test_numbers_that_are_not_page_numbers_are_kept(runt):
    """The rule was "contains no letter", which deleted every one of these."""
    chunks = chunk_document(runt + "\n\n" + ("word " * 160).strip(), "s",
                            page=1, overlap=0)
    assert chunks[0].text == runt


def test_floor_zero_keeps_the_runt_so_the_behaviour_is_opt_out():
    chunks = chunk_document(_page_with_leading_runt(), "s",
                            target=800, overlap=DEFAULT_OVERLAP, floor=0)
    assert any(c.text.strip() == "28" for c in chunks)


def test_on_drop_reports_page_offset_and_length_but_never_text():
    seen: list[tuple] = []
    chunk_document(_page_with_leading_runt(), "s", page=28, target=800,
                   overlap=DEFAULT_OVERLAP,
                   on_drop=lambda pg, at, n: seen.append((pg, at, n)))
    assert seen == [(28, 0, 2)]


def test_on_drop_receives_none_for_an_unpaginated_document():
    """The annotation says `int | None` for exactly this case."""
    seen: list[tuple] = []
    chunk_document(_page_with_leading_runt(), "s", target=800,
                   overlap=DEFAULT_OVERLAP,
                   on_drop=lambda pg, at, n: seen.append((pg, at, n)))
    assert seen and seen[0][0] is None


def test_dropping_a_runt_leaves_every_other_chunk_id_untouched():
    """The whole reason this fix was chosen over merging or re-splitting."""
    text = _page_with_leading_runt()
    kept = chunk_document(text, "s", target=800, overlap=DEFAULT_OVERLAP, floor=0)
    dropped = chunk_document(text, "s", target=800, overlap=DEFAULT_OVERLAP)
    assert len(kept) - len(dropped) == 1
    assert [c.chunk_id for c in kept[1:]] == [c.chunk_id for c in dropped]


def test_floor_keeps_short_but_meaningful_content():
    """30 characters may be a real heading. The floor must not eat it."""
    text = "Established Interventions\n\n" + ("word " * 200).strip()
    chunks = chunk_document(text, "s", target=800, overlap=DEFAULT_OVERLAP)
    assert any(c.text.strip().startswith("Established") for c in chunks)


def test_ordinals_stay_contiguous_after_a_drop():
    chunks = chunk_document(_page_with_leading_runt(), "s",
                            target=800, overlap=DEFAULT_OVERLAP)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


# ── protect_last: per DOCUMENT, never per page ───────────────────────────────

def test_protect_last_keeps_a_short_whole_document():
    """A short document is all the content there is."""
    chunks = chunk_document("Body text goes here.", "s")  # 20 chars < floor 25
    assert len(chunks) == 1
    assert chunks[0].text.strip() == "Body text goes here."


def test_protect_last_false_drops_a_folio_only_page():
    """The defect a review caught: a per-CALL guard re-admitted the runt.

    chunk_document("28", page=7) returned the exact 2-character folio the floor
    exists to remove, and on_drop was never called, so it was silent too.
    """
    seen: list[tuple] = []
    chunks = chunk_document("28", "s", page=7, protect_last=False,
                            on_drop=lambda *a: seen.append(a))
    assert chunks == []
    assert seen == [(7, 0, 2)], "a folio-only page must be dropped AND reported"


def test_protect_last_true_reports_nothing_when_it_keeps_the_survivor():
    seen: list[tuple] = []
    chunk_document("Body text goes here.", "s", on_drop=lambda *a: seen.append(a))
    assert seen == [], "nothing was dropped, so nothing should be reported"


# ── the leading-span condition (added 1 Jan 2027, fourth review pass) ────────
#
# The letter test alone still lost content: at overlap=0 a letterless interior
# runt was deleted outright and covered by nothing. The floor now drops only
# the FIRST span of a call, which is the only position the sub-`minimum`
# backward merge cannot reach.

def _doc_with_interior_letterless_runt(runt: str = "2059") -> str:
    """A big paragraph, a letterless runt, then another big paragraph."""
    return ("word " * 161).strip() + f"\n\n{runt}\n\n" + ("alpha " * 200).strip()


@pytest.mark.parametrize("overlap", [0, 50, DEFAULT_OVERLAP])
@pytest.mark.parametrize("runt", ["2059", "28", "1.2.3", "(3)"])
def test_an_interior_letterless_runt_survives_at_every_overlap(overlap, runt):
    """The regression that the leading-span condition closes.

    Before the fix this failed at overlap=0 only -- so whether a numeric
    reason code or a one-cell table row reached the index depended on a flag
    nobody connects to chunk contents.
    """
    chunks = chunk_document(_doc_with_interior_letterless_runt(runt), "s",
                            overlap=overlap, floor=DEFAULT_FLOOR)
    assert any(runt in c.text for c in chunks), (
        f"{runt!r} vanished at overlap={overlap}"
    )


def test_only_the_leading_span_is_ever_dropped():
    """Every drop reported must sit at offset 0."""
    doc = "28\n\n" + ("word " * 161).strip() + "\n\n7\n\n" + ("beta " * 200).strip()
    offsets: list[int] = []
    chunk_document(doc, "s", floor=DEFAULT_FLOOR,
                   on_drop=lambda p, at, n: offsets.append(at))
    assert offsets == [0]


def test_a_trailing_letterless_runt_is_merged_not_dropped():
    """The tail is `minimum`'s job, and it already does it."""
    doc = ("word " * 160).strip() + "\n\n28"
    chunks = chunk_document(doc, "s", floor=DEFAULT_FLOOR)
    assert any(c.text.rstrip().endswith("28") for c in chunks)


def test_a_large_floor_does_not_delete_long_runs_of_digits():
    """The floor bounds length; the page-number shape decides what may go."""
    reported: list[int] = []
    chunks = chunk_document("1" * 500 + "\n\n" + "2" * 500, "s", overlap=0,
                            target=800, floor=700,
                            on_drop=lambda p, at, n: reported.append(n))
    assert [len(c.text) for c in chunks] == [500, 500]
    assert reported == []


def test_the_floor_drops_the_same_two_folios_across_its_whole_useful_range():
    """The constant discriminates nothing on folio-shaped input.

    Pins the measurement quoted in chunking.py's DEFAULT_FLOOR comment, so a
    future retune cannot quietly contradict it.
    """
    doc = "28\n\n" + ("word " * 160).strip()
    for floor in (3, 10, 25, 50, 100, 119):
        dropped: list[int] = []
        chunk_document(doc, "s", floor=floor,
                       on_drop=lambda p, at, n: dropped.append(n))
        assert dropped == [2], f"floor={floor} dropped {dropped}"


# ── a trailing number the merge cannot absorb (1 Jan 2027, pass 5) ───────────

@pytest.mark.parametrize("tail", ["12", "2059"])
def test_a_trailing_number_is_kept_when_the_merge_would_exceed_target(tail):
    """Kept on purpose: a trailing folio and a trailing reason code look alike.

    The drop rule's comment used to claim step 2 always absorbs this tail. It
    does not when the merged span would pass `target`.
    """
    text = ("word " * 160).strip()[:799] + f"\n\n{tail}"
    drops = []

    def chunks(overlap):
        return chunk_document(text, "s", page=1, overlap=overlap, protect_last=False,
                              on_drop=lambda *a: drops.append(a))

    assert chunks(0)[-1].text == tail                 # bare, and not lost
    with_overlap = chunks(DEFAULT_OVERLAP)[-1].text   # default: carries context
    assert with_overlap.endswith(tail) and len(with_overlap) >= DEFAULT_FLOOR
    assert drops == []

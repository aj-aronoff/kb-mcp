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

"""Pages with columns, and pictures, from real PDF files made here."""

import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from types import SimpleNamespace

import pytest

from kb_mcp import extract as ex
from kb_mcp import ingest, pictures
from kb_mcp.columns import read_columns
from kb_mcp.store import Store

poppler = pytest.mark.skipif(not shutil.which("pdftotext"), reason="poppler is not on PATH")
LEFT, RIGHT = 50, 320  # where each column starts on a page 612 wide


def column(x, word, top=700, lines=12):
    """A column of lines, each about 200 points wide, all holding ``word``."""
    return [(x, top - 14 * i, f"{word} line {i} has enough words to fill it up")
            for i in range(lines)]


def make_pdf(path, *pages, figures=(), role_map=True, page_on_content=False):
    """A PDF with text at exact places, and pictures as (page number, description)."""
    objects = {1: "<< /Type /Catalog /Pages 2 0 R >>",
               3: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"}
    for i, items in enumerate(pages):
        text = " ".join(f"BT /F1 10 Tf {x} {y} Td ({line}) Tj ET" for x, y, line in items)
        objects[10 + 2 * i] = (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {11 + 2 * i} 0 R >>")
        objects[11 + 2 * i] = f"<< /Length {len(text)} >>\nstream\n{text}\nendstream"
    kids = " ".join(f"{10 + 2 * i} 0 R" for i in range(len(pages)))
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>"
    if figures:
        objects[1] = "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 4 0 R >>"
        parts = " ".join(f"{100 + i} 0 R" for i in range(len(figures)))
        names = "/RoleMap << /Photo /Figure >>" if role_map else ""
        objects[4] = (f"<< /Type /StructTreeRoot {names} "
                      f"/K [<< /S /Document /K [{parts}] >>] >>")
        for i, (number, description) in enumerate(figures):
            role = "/Photo" if i % 2 else "/Figure"  # a figure by another name
            alt = "" if description is None else f"/Alt ({description})"
            page = f"/Pg {8 + 2 * number} 0 R"
            if page_on_content:
                objects[150 + i] = f"[<< /Type /MCR /MCID 0 {page} >>]"
                page = f"/K {150 + i} 0 R"
            objects[100 + i] = f"<< /S {role} {page} {alt} >>"
    out, offsets = b"%PDF-1.4\n", {}
    for number, body in sorted(objects.items()):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref = len(out)
    out += b"xref\n0 1\n0000000000 65535 f \n"
    for number, offset in sorted(offsets.items()):
        out += b"%d 1\n%010d 00000 n \n" % (number, offset)
    path.write_bytes(out + b"trailer\n<< /Size 200 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref)
    return path


@pytest.fixture()
def pdf(tmp_path):
    return lambda *pages, **more: make_pdf(tmp_path / "doc.pdf", *pages, **more)


# ── columns ──────────────────────────────────────────────────────────────────


@poppler
def test_each_column_is_read_from_top_to_bottom(pdf):
    (page,) = ex.extract(pdf(column(LEFT, "cats") + column(RIGHT, "dogs")))
    assert page.backend == "pdftotext columns"
    lines = page.text.split("\n")
    words = [line.split()[0] for line in lines if line]
    assert words == ["cats"] * 12 + ["dogs"] * 12
    assert [int(line.split()[2]) for line in lines if line] == list(range(12)) * 2


@poppler
def test_a_heading_across_both_columns_divides_the_page(pdf):
    heading = (120, 520, "A heading that reaches across the middle of both of the columns here")
    (page,) = ex.extract(pdf(
        column(LEFT, "one") + column(RIGHT, "two") + [heading]
        + column(LEFT, "three", top=490) + column(RIGHT, "four", top=490)))
    found = [line.split()[0] for line in page.text.split("\n") if line]
    assert list(dict.fromkeys(found)) == ["one", "two", "A", "three", "four"]


@poppler
def test_a_short_title_in_the_centre_is_read_first(pdf):
    """It fits in the space between the columns, so it reaches into neither."""
    (page,) = ex.extract(pdf(
        [(262, 740, "Short Title")] + column(LEFT, "cats") + column(RIGHT + 30, "dogs")))
    assert page.backend == "pdftotext columns"
    assert page.text.startswith("Short Title")


@poppler
def test_a_footer_is_read_last(pdf):
    footer = (LEFT, 20, "Page 2 of the guide")
    (page,) = ex.extract(pdf(column(LEFT, "cats") + column(RIGHT, "dogs") + [footer]))
    assert page.text.rstrip().endswith("Page 2 of the guide")


@poppler
def test_one_column_and_tables_are_left_as_they_were(pdf):
    """A table's rows must stay together, or its numbers lose their names."""
    table = [item for i in range(12) for item in
             ((LEFT, 700 - 14 * i, f"row {i} name"), (RIGHT, 700 - 14 * i, f"is {i * 7} percent"))]
    path = pdf(column(LEFT, "plain"), table)
    assert read_columns(path) == {}
    pages = ex.extract(path)
    assert [page.backend for page in pages] == ["pdftotext", "pdftotext"]
    assert "row 3 name" in next(x for x in pages[1].text.split("\n") if "21 percent" in x)


@poppler
def test_columns_one_after_the_other_are_not_side_by_side(pdf):
    path = pdf(column(LEFT, "upper") + column(RIGHT, "lower", top=400))
    assert read_columns(path) == {}


@poppler
def test_dont_stays_above_its_list(pdf):
    """Without its heading, a list of things to avoid reads as advice."""
    right = ([(RIGHT + 40, 700, "Do")] + column(RIGHT, "good", top=680, lines=6)
             + [(RIGHT + 40, 560, "Never")] + column(RIGHT, "bad", top=540, lines=6)
             + [(RIGHT + 40, 420, "Maybe")] + column(RIGHT, "odd", top=400, lines=6))
    path = pdf(column(LEFT, "cats", lines=24) + right)
    found = [line.split()[0] for line in ex.extract(path)[0].text.split("\n") if line]
    assert list(dict.fromkeys(found)) == ["cats", "Do", "good", "Never", "bad", "Maybe", "odd"]


@poppler
def test_a_short_list_stays_under_the_line_that_introduces_it(pdf):
    right = ([(RIGHT, 700, "Things you should never do with a child")]
             + [(RIGHT + 30, 670 - 30 * i, text)
                for i, text in enumerate(["Yelling loudly", "Grabbing", "Ignoring"])]
             + column(RIGHT, "after", top=560))
    (page,) = ex.extract(pdf(column(LEFT, "cats", lines=24) + right))
    lines = [line for line in page.text.split("\n") if line]
    start = lines.index("Things you should never do with a child")
    assert lines[start + 1:start + 4] == ["Yelling loudly", "Grabbing", "Ignoring"]


@poppler
def test_a_heading_that_sticks_out_of_its_column_stays_in_it(pdf):
    """It starts left of the column but does not reach the other one."""
    right = column(300, "good", lines=6) + [(290, 590, "Never do")] + column(300, "bad", top=570)
    (page,) = ex.extract(pdf(column(LEFT, "cats", lines=24) + right))
    found = [line.split()[0] for line in page.text.split("\n") if line]
    assert list(dict.fromkeys(found)) == ["cats", "good", "Never", "bad"]


@poppler
def test_the_last_line_of_a_column_is_not_taken_for_a_footer(pdf):
    last = (LEFT, 40, "the final sentence of the left column")
    (page,) = ex.extract(pdf(column(LEFT, "cats") + column(RIGHT, "dogs") + [last]))
    assert page.text.index("final sentence") < page.text.index("dogs")


@poppler
def test_a_table_with_sentences_in_it_is_left_alone(pdf):
    table = [item for i in range(6) for item in (
        (LEFT, 700 - 50 * i, f"behaviour {i} is described in this cell here"),
        (LEFT, 688 - 50 * i, "and it goes on for a second line of text"),
        (RIGHT, 700 - 50 * i, f"response {i} is described in this cell here"),
        (RIGHT, 688 - 50 * i, "and it goes on for a second line of text"))]
    path = pdf(table)
    assert read_columns(path) == {}
    (page,) = ex.extract(path)
    assert "response 3" in next(x for x in page.text.split("\n") if "behaviour 3" in x)


@poppler
def test_a_table_with_rows_close_together_is_left_alone(pdf):
    """Poppler gives each side as one block, so only the lines can show the rows."""
    table = [item for i in range(12) for item in (
        (LEFT, 700 - 14 * i, f"Behaviour {i} is described in this wide cell"),
        (RIGHT, 700 - 14 * i, f"Response {i} is described in this wide cell"))]
    assert read_columns(pdf(table)) == {}


@poppler
def test_a_page_with_columns_and_a_table_is_left_alone(pdf):
    table = [(x, 500 - 16 * i, text) for i in range(8) for x, text in
             ((LEFT, f"item {i}"), (200, f"{i * 3}"), (RIGHT, f"{i * 7} pc"), (460, f"{i * 9}"))]
    path = pdf(column(LEFT, "cats") + column(RIGHT, "dogs") + table)
    assert read_columns(path) == {}


@poppler
def test_no_word_is_lost_or_repeated(pdf):
    items = (column(LEFT, "cats", lines=24) + column(RIGHT, "dogs", top=500)
             + [(400, 700, "Sunrise"), (460, 670, "Noon"), (400, 640, "Sunset")]
             + [(LEFT, 20, "Page 2 of the guide"), (RIGHT + 60, 520, "Title")])
    (page,) = ex.extract(pdf(items))
    assert sorted(page.text.split()) == sorted(" ".join(text for _, _, text in items).split())


@poppler
@pytest.mark.parametrize("problem", [
    subprocess.CalledProcessError(99, "pdftotext"), ElementTree.ParseError("bad")])
def test_trouble_with_columns_is_reported_and_the_page_still_read(
        pdf, monkeypatch, capsys, problem):
    def fail(path):
        raise problem

    monkeypatch.setattr(ex, "read_columns", fail)
    (page,) = ex.extract(pdf(column(LEFT, "cats") + column(RIGHT, "dogs")))
    assert page.backend == "pdftotext" and "dogs" in page.text
    assert "doc.pdf" in capsys.readouterr().err


# ── pictures ─────────────────────────────────────────────────────────────────


def test_each_described_picture_is_its_own_page_entry(pdf):
    path = pdf([(50, 700, "hello there")], [(50, 700, "second page")], figures=[
        (2, "A boy washing his hands"), (1, "A red bus"), (1, "background"), (2, None),
        (1, "Vanderbilt logo"), (2, "A red bus"), (1, "   ")])
    found = [(p.number, p.text) for p in ex.extract(path) if p.picture]
    assert found == [(1, "Picture: A red bus"), (2, "Picture: A boy washing his hands")]


@pytest.mark.parametrize("how", [{"role_map": False}, {"page_on_content": True}])
def test_a_picture_is_found_however_the_pdf_records_it(pdf, how):
    path = pdf([(50, 700, "hello there")], [(50, 700, "second page")],
               figures=[(2, "A red bus")], **how)
    assert pictures.picture_descriptions(path) == [(2, "A red bus")]


def test_a_description_pypdf_cannot_decode_is_still_words():
    assert pictures._clean(b"A red \xff bus") == "A red \ufffd bus"


def test_a_pdf_without_descriptions_has_no_pictures(pdf):
    assert [p.picture for p in ex.extract(pdf([(50, 700, "hello there")]))] == [False]


@pytest.mark.parametrize("problem", [ImportError("no pypdf"), ValueError("damaged")])
def test_trouble_with_pictures_is_reported_and_keeps_the_text(pdf, monkeypatch, capsys, problem):
    def fail(path):
        raise problem

    monkeypatch.setattr(ex, "picture_descriptions", fail)
    (page,) = ex.extract(pdf([(50, 700, "hello there")]))
    assert "hello there" in page.text
    assert "doc.pdf" in capsys.readouterr().err


def test_parts_that_contain_each_other_are_read_once(monkeypatch, tmp_path):
    """Otherwise a small hostile PDF could fill the computer's memory."""
    reads = []

    class Reference:
        idnum, generation = 7, 0

        def get_object(self):
            reads.append(1)
            assert len(reads) < 5, "read again and again"
            return [self] * 1000

    root = {"/K": Reference()}
    reader = SimpleNamespace(trailer={"/Root": {"/StructTreeRoot": root}}, pages=[])
    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=lambda _: reader))
    assert pictures.picture_descriptions(tmp_path) == []
    assert len(reads) == 1


@poppler
def test_pictures_reach_search_results_with_their_page(pdf, tmp_path, capsys):
    pdf(column(LEFT, "cats") + column(RIGHT, "dogs"), figures=[(1, "A boy washing his hands")])
    db = tmp_path / "kb.sqlite"
    totals = ingest.ingest_corpus("private", db_path=db, root=tmp_path)
    assert (totals["pages"], totals["pictures"]) == (1, 1)
    assert "1 picture(s)  [pdftotext columns]" in capsys.readouterr().out
    with Store(db) as store:
        (hit,) = store.search("washing")
        assert (hit.text, hit.page) == ("Picture: A boy washing his hands", 1)
        (source,) = store.list_sources()
        assert source["pages"] == 1 and source["extraction_backend"] == "pdftotext columns"


@poppler
def test_a_damaged_pdf_still_raises(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4\nnot really")
    with pytest.raises(subprocess.CalledProcessError):
        ex.extract(tmp_path / "bad.pdf")

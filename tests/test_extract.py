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

"""Text extraction, including which PDF reader was used.

The choice of reader matters: on the real corpus pypdf yields about a third
fewer chunks than poppler, and a run without poppler switches silently.
"""

import os
import shutil
import subprocess
import sys

import pytest
from pypdf.errors import PyPdfError

from kb_mcp import extract as ex
from kb_mcp import ingest
from kb_mcp.store import Store


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF, one string per page, one text line per line."""
    count = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        lines = " T* ".join(f"({line}) Tj" for line in text.split("\n")) if text else ""
        stream = f"BT /F1 12 Tf 14 TL 72 720 Td {lines} ET"
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       "/Resources << /Font << /F1 3 0 R >> >> "
                       f"/Contents {5 + 2 * i} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return out + (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                  f"startxref\n{xref}\n%%EOF\n").encode("ascii")


@pytest.fixture(params=["pdftotext", "pypdf"])
def backend(request, monkeypatch):
    """Run the test once per PDF reader."""
    if request.param == "pypdf":
        monkeypatch.setattr(ex, "_pdftotext_available", lambda: False)
    elif not (shutil.which("pdftotext") and shutil.which("pdfinfo")):
        if os.environ.get("CI"):
            pytest.fail("poppler must be installed in CI, or this is never tested")
        pytest.skip("poppler is not on PATH")
    return request.param


def _pdf(tmp_path, pages, name="doc.pdf"):
    path = tmp_path / name
    path.write_bytes(make_pdf(pages))
    return path


def test_pages_keep_their_real_numbers_and_name_their_reader(tmp_path, backend):
    """Page 2 is blank. Page 3 must still be cited as page 3."""
    pages = ex.extract(_pdf(tmp_path, ["alpha text", "", "gamma text"]))
    assert [(p.number, p.text.strip()) for p in pages] == [(1, "alpha text"),
                                                           (3, "gamma text")]
    assert {p.backend for p in pages} == {backend}


def test_an_uppercase_suffix_is_still_a_pdf(tmp_path, backend):
    assert len(ex.extract(_pdf(tmp_path, ["alpha"], "DOC.PDF"))) == 1


def test_a_corrupt_pdf_raises_instead_of_looking_empty(tmp_path, backend):
    """An empty result would be reported as "skip (no text)" and forgotten."""
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"%PDF-1.4\nnot really a pdf")
    with pytest.raises((subprocess.CalledProcessError, PyPdfError)):
        ex.extract(path)


def test_poppler_is_preferred_and_pypdf_is_the_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "_extract_pdf_poppler", lambda _p: ["poppler"])
    monkeypatch.setattr(ex, "_extract_pdf_pypdf", lambda _p: ["pypdf"])
    monkeypatch.setattr(ex, "_described_pictures", lambda _p: [])
    monkeypatch.setattr(ex.shutil, "which", lambda _name: "/usr/bin/pdftotext")
    assert ex.extract_pdf(tmp_path) == ["poppler"]
    monkeypatch.setattr(ex.shutil, "which", lambda _name: None)
    assert ex.extract_pdf(tmp_path) == ["pypdf"]


def test_no_reader_at_all_says_what_to_install(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "_pdftotext_available", lambda: False)
    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(RuntimeError, match="install poppler-utils"):
        ex.extract(_pdf(tmp_path, ["alpha"]))


def test_an_unknown_page_count_does_not_invent_page_numbers(monkeypatch, tmp_path):
    class Result:
        stdout = "whole document"

    monkeypatch.setattr(ex, "_page_count_poppler", lambda _p: 0)
    monkeypatch.setattr(ex.subprocess, "run", lambda *a, **k: Result())
    pages = ex._extract_pdf_poppler(tmp_path / "doc.pdf")
    assert [(p.number, p.text) for p in pages] == [(None, "whole document")]


@pytest.mark.parametrize("name", ["a.md", "a.markdown", "a.txt", "A.MD"])
def test_text_files_are_one_page_without_a_number(tmp_path, name):
    (tmp_path / name).write_bytes(b"caf\xe9 notes")      # not valid UTF-8
    pages = ex.extract(tmp_path / name)
    assert [(p.number, p.backend) for p in pages] == [(None, "text")]
    assert "notes" in pages[0].text


def test_blank_and_unsupported_files_give_no_pages(tmp_path):
    (tmp_path / "blank.md").write_text(" \n\n ")
    (tmp_path / "image.png").write_bytes(b"x")
    assert ex.extract(tmp_path / "blank.md") == []
    assert ex.extract(tmp_path / "image.png") == []


def test_a_pdf_goes_from_file_to_cited_search_result(tmp_path, backend):
    """The whole path with a real file and no stand-ins."""
    source = tmp_path / "source"
    source.mkdir()
    _pdf(source, ["introduction", "pangolin habitat notes"])
    db = tmp_path / "kb.sqlite"
    assert ingest.main(["--corpus", "private", "--db", str(db),
                        "--path", str(source)]) == 0
    with Store(db) as store:
        hits = store.search("pangolin")
        assert [hit.page for hit in hits] == [2]
        assert store.list_sources()[0]["extraction_backend"] == backend

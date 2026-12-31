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

"""Storage, FTS behaviour and the provenance that must survive a round trip."""

import pytest

from kb_mcp.chunking import chunk_document
from kb_mcp.store import Store, fts_query


@pytest.fixture()
def store(tmp_path):
    with Store(tmp_path / "kb.sqlite") as s:
        s.replace_source(
            source_id="demo:a.md", corpus="public-demo", title="Doc A", path="a.md",
            kind="md", backend="text", attribution="A.J. Aronoff, Doc A.",
            licence_note="Author's own work.", distributable=True,
        )
        s.replace_source(
            source_id="priv:b.pdf", corpus="private", title="Doc B", path="b.pdf",
            kind="pdf", backend="pypdf", attribution="Third party, Doc B, page 2.",
            licence_note="Not redistributable.", distributable=False,
        )
        s.add_chunks(chunk_document(
            "Queue manager replication and failover on Red Hat.", "demo:a.md"))
        s.add_chunks(chunk_document(
            "Visual supports help children follow routines.", "priv:b.pdf",
            page=2, start_ordinal=50))
        yield s


class TestFtsQuery:
    @pytest.mark.parametrize("raw,expected", [
        ("queue manager", '"queue" OR "manager"'),
        ("  spaced   out  ", '"spaced" OR "out"'),
        ("single", '"single"'),
    ])
    def test_tokenises_and_quotes(self, raw, expected):
        assert fts_query(raw) == expected

    @pytest.mark.parametrize("raw", ['NEAR( "unbalanced', "wild*card", "a:b(c)", "-leading"])
    def test_strips_fts_operators_so_match_cannot_raise(self, raw):
        assert '"' in fts_query(raw) or fts_query(raw) == ""
        assert not any(ch in fts_query(raw).replace('"', "") for ch in "*():-")

    @pytest.mark.parametrize("raw", ["", "   ", "!!!", None])
    def test_empty_input_gives_empty_expression(self, raw):
        assert fts_query(raw) == ""


def test_empty_query_returns_nothing_rather_than_everything(store):
    assert store.search("") == []
    assert store.search("!!!") == []


def test_search_finds_the_right_document(store):
    hits = store.search("queue manager")
    assert len(hits) == 1
    assert hits[0].source_id == "demo:a.md"


def test_hit_carries_attribution_and_licence_verbatim(store):
    hit = store.search("visual supports")[0]
    assert hit.attribution == "Third party, Doc B, page 2."
    assert hit.licence_note == "Not redistributable."
    assert hit.page == 2


def test_corpus_filter(store):
    assert store.search("visual", corpus="private")
    assert store.search("visual", corpus="public-demo") == []


def test_source_filter(store):
    assert store.search("visual", source_id="priv:b.pdf")
    assert store.search("visual", source_id="demo:a.md") == []


def test_k_is_clamped_to_a_sane_range(store):
    assert len(store.search("visual", k=0)) <= 1
    assert len(store.search("visual", k=10_000)) <= 50


def test_reindexing_the_same_chunks_adds_nothing(store):
    chunks = chunk_document("Queue manager replication and failover on Red Hat.", "demo:a.md")
    assert store.add_chunks(chunks) == 0


def test_replace_source_clears_old_chunks_from_fts(store):
    """The FTS index is external-content, so stale rows must be deleted explicitly."""
    assert store.search("queue manager")
    store.replace_source(
        source_id="demo:a.md", corpus="public-demo", title="Doc A v2", path="a.md",
        kind="md", backend="text", attribution="A.J. Aronoff, Doc A.",
        licence_note="Author's own work.", distributable=True,
    )
    assert store.search("queue manager") == [], "stale FTS rows survived a source replace"
    assert store.stats()["chunks"] == 1


def test_get_chunk_unknown_id_returns_empty(store):
    assert store.get_chunk("nope") == []


def test_get_chunk_with_neighbours(tmp_path):
    with Store(tmp_path / "kb.sqlite") as s:
        s.replace_source(
            source_id="d", corpus="public-demo", title="D", path="d.md", kind="md",
            backend="text", attribution="A.", licence_note="L.", distributable=True,
        )
        doc = "\n\n".join(f"Paragraph {i} with a reasonable amount of text." for i in range(12))
        chunks = chunk_document(doc, "d", target=200)
        s.add_chunks(chunks)
        middle = chunks[len(chunks) // 2]
        assert len(s.get_chunk(middle.chunk_id, neighbours=0)) == 1
        assert len(s.get_chunk(middle.chunk_id, neighbours=1)) == 3
        ordinals = [c.ordinal for c in s.get_chunk(middle.chunk_id, neighbours=1)]
        assert ordinals == sorted(ordinals)


def test_list_sources_reports_counts_and_policy_without_text(store):
    rows = {r["title"]: r for r in store.list_sources()}
    assert rows["Doc A"]["distributable"] is True
    assert rows["Doc B"]["distributable"] is False
    assert rows["Doc B"]["extraction_backend"] == "pypdf"
    assert all("text" not in r for r in rows.values())


def test_list_sources_corpus_filter(store):
    assert [r["title"] for r in store.list_sources("private")] == ["Doc B"]


def test_stats(store):
    assert store.stats() == {"sources": 2, "chunks": 2}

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

import hashlib
import subprocess
import sys
from dataclasses import replace

import pytest

from kb_mcp import store as store_module
from kb_mcp.chunking import Chunk, chunk_document
from kb_mcp.embed import DIM, DeviceProfile, Embedder
from kb_mcp.store import MAX_K, MAX_NEIGHBOURS, Store, fts_query
from kb_mcp.vectors import VectorsUnavailable, build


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

    @pytest.mark.parametrize("raw,expected", [
        ("How do I fix the Queue?", '"fix" OR "Queue"'),
        ("why don't they work", '"work"'),
        ("why don\u2019t they work", '"work"'),
        ("theory of others", '"theory" OR "others"'),  # whole words only
        ("what is it", ""),
        ("THE", ""),
        ("WHAT IS THE PLAN", '"PLAN"'),
        ("What is the WHO?", '"WHO"'),
        ("What am I to do", ""),
    ])
    def test_common_words_can_be_left_out(self, raw, expected):
        assert fts_query(raw, skip_common=True) == expected


def test_empty_query_returns_nothing_rather_than_everything(store):
    assert store.search("") == []
    assert store.search("!!!") == []


def test_a_common_word_is_not_a_match(store):
    """The documents contain "and" and "on". Neither says anything about the sea."""
    assert store.search("and on") == []
    assert store.search("how does a poem on the sea and sky go") == []
    assert [hit.source_id for hit in store.search("what is on a queue")] == ["demo:a.md"]


def test_common_words_still_count_towards_the_order(store):
    """Each document has one of the two words. Only Doc A has "on"."""
    both = {hit.source_id: hit.score for hit in store.search("visual queue")}
    with_on = {hit.source_id: hit.score for hit in store.search("visual queue on")}
    assert with_on["demo:a.md"] > both["demo:a.md"]
    assert with_on["priv:b.pdf"] == both["priv:b.pdf"]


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


# ── search by meaning (Phase 4, step 5) ──────────────────────────────────────
# Skipped where numpy and faiss are not installed; keyword search needs neither.


class AngleEmbedder:
    """A text is a number of degrees from the question, so "0" is the nearest."""

    def problems(self, texts):
        return {i: "is odd" for i, text in enumerate(texts) if text == "odd"}

    def count_too_long(self, texts):
        return 0

    def encode_chunks(self, texts):
        return at([float(text) for text in texts])


def at(degrees):
    np = pytest.importorskip("numpy")
    angles = np.radians(np.atleast_1d(degrees))
    vectors = np.zeros((len(angles), DIM), dtype=np.float32)
    vectors[:, 0], vectors[:, 1] = np.cos(angles), np.sin(angles)
    return vectors


def put(store, source_id, corpus, texts):
    store.replace_source(
        source_id=source_id, corpus=corpus, title=f"Title of {source_id}", path="p",
        kind="pdf", backend="pypdf", attribution=f"Attribution of {source_id}.",
        licence_note=f"Licence of {source_id}.", distributable=False,
        chunks=[
            Chunk(hashlib.sha256(f"{source_id}/{t}".encode()).hexdigest()[:16],
                  source_id, i, i + 1, i * 10, i * 10 + 5, str(t))
            for i, t in enumerate(texts)
        ],
    )


@pytest.fixture()
def angles(tmp_path):
    """60 chunks close to the question in one document, 3 far from it in others."""
    pytest.importorskip("faiss")
    with Store(tmp_path / "angles.sqlite") as s:
        put(s, "near", "big", range(60))
        put(s, "far", "small", [80, 70])
        put(s, "farther", "small", [85])
        build(s._db, AngleEmbedder())
        yield s


def texts(hits):
    return [hit.text for hit in hits]


def test_semantic_hits_are_best_first_with_cosine_scores(angles):
    hits = angles.search_semantic(at(0)[0], k=3)
    assert texts(hits) == ["0", "1", "2"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[2].score == pytest.approx(0.99939, abs=1e-4)
    assert len(angles.search_semantic(at(0)[0])) == 5


@pytest.mark.parametrize("filters, expected", [
    ({"source_id": "far"}, ["70", "80"]),
    ({"corpus": "small"}, ["70", "80", "85"]),
    ({"corpus": "small", "source_id": "farther"}, ["85"]),
    ({"corpus": "big", "source_id": "far"}, []),
    ({"source_id": "no such document"}, []),
])
def test_a_narrow_filter_still_finds_everything_it_allows(angles, filters, expected):
    """60 nearer chunks are in the way. Fetching k * 5 and then filtering finds none."""
    assert texts(angles.search_semantic(at(0)[0], k=5, **filters)) == expected


def test_a_filtered_search_still_honours_k(angles):
    assert texts(angles.search_semantic(at(0)[0], k=2, corpus="small")) == ["70", "80"]


@pytest.mark.parametrize("k, count", [(-1, 1), (0, 1), (MAX_K, MAX_K), (MAX_K + 1, MAX_K)])
def test_semantic_k_is_clamped_like_keyword_k(angles, k, count):
    assert len(angles.search_semantic(at(0)[0], k=k)) == count


def test_a_semantic_hit_carries_its_source_and_licence(angles):
    (hit,) = angles.search_semantic(at(81)[0], k=1)
    assert hit.as_dict() == {
        "chunk_id": hashlib.sha256(b"far/80").hexdigest()[:16],
        "source_id": "far", "source_title": "Title of far", "corpus": "small",
        "page": 1, "ordinal": 0, "char_span": [0, 5], "score": hit.score, "text": "80",
        "attribution": "Attribution of far.", "licence_note": "Licence of far.",
    }


def test_both_searches_describe_a_chunk_the_same_way(angles):
    (by_word,) = angles.search("70", k=1)
    (by_meaning,) = angles.search_semantic(at(70)[0], k=1)
    assert {**by_word.as_dict(), "score": 0} == {**by_meaning.as_dict(), "score": 0}


def test_semantic_search_without_vectors_raises_and_keyword_still_works(store):
    pytest.importorskip("faiss")
    with pytest.raises(VectorsUnavailable, match="no vectors yet"):
        store.search_semantic(at(0)[0])
    assert store.search("failover")


def test_out_of_date_vectors_are_refused_until_rebuilt(angles):
    put(angles, "new", "small", [5])
    with pytest.raises(VectorsUnavailable, match="have changed"):
        angles.search_semantic(at(0)[0], corpus="small")
    build(angles._db, AngleEmbedder())
    assert texts(angles.search_semantic(at(0)[0], k=1, corpus="small")) == ["5"]


def test_a_chunk_without_a_vector_is_only_found_by_keyword(angles):
    put(angles, "scan", "small", ["odd"])
    build(angles._db, AngleEmbedder())
    assert angles.search_semantic(at(0)[0], source_id="scan") == []
    assert texts(angles.search("odd")) == ["odd"]


def test_an_index_with_no_vectors_at_all_returns_nothing(tmp_path):
    pytest.importorskip("faiss")
    with Store(tmp_path / "odd.sqlite") as s:
        put(s, "scan", "small", ["odd"])
        build(s._db, AngleEmbedder())
        assert s.search_semantic(at(0)[0]) == []


def test_an_ingest_during_a_search_does_not_mix_two_versions(angles, monkeypatch):
    angles._db.execute("PRAGMA journal_mode = WAL")  # lets a second connection write
    real = store_module.VectorIndex.load

    def then_ingest(db):
        index = real(db)
        with Store(angles.path) as other:
            put(other, "near", "big", [40])
        return index

    monkeypatch.setattr(store_module.VectorIndex, "load", then_ingest)
    assert texts(angles.search_semantic(at(0)[0], k=2)) == ["0", "1"]
    assert not angles._db.in_transaction, "the next writer would be locked out"


@pytest.mark.parametrize("neighbours", [MAX_NEIGHBOURS, MAX_NEIGHBOURS + 1, 10**6, 2**63])
def test_one_call_cannot_return_a_whole_document(angles, neighbours):
    (middle,) = angles.search("30", k=1)
    hits = angles.get_chunk(middle.chunk_id, neighbours=neighbours)
    assert texts(hits) == [str(n) for n in range(25, 36)]


def test_an_ingest_during_get_chunk_does_not_return_another_chunk(angles):
    (hit,) = angles.search("7", k=1)
    angles._db.execute("PRAGMA journal_mode = WAL")
    statements = []

    def ingest_before_the_second_query(sql):
        if sql.startswith("SELECT"):
            statements.append(sql)
            if len(statements) == 2:
                with Store(angles.path) as other:
                    put(other, "near", "big", range(100, 160))

    angles._db.set_trace_callback(ingest_before_the_second_query)
    found = angles.get_chunk(hit.chunk_id)
    angles._db.set_trace_callback(None)
    assert len(statements) == 2
    assert [c.chunk_id for c in found] == [hit.chunk_id]
    assert angles.get_chunk(hit.chunk_id) == []
    assert not angles._db.in_transaction


# ── one search, three modes (Phase 4, step 6) ────────────────────────────────

class AngleQuestions(AngleEmbedder):
    """Every question points at 0 degrees, whatever its words are."""

    def problems(self, texts):
        return {i: "is blank" for i, text in enumerate(texts) if not text.strip()}

    def encode_query(self, text):
        return at(0)[0]


@pytest.fixture()
def modes(angles, monkeypatch):
    angles._embedder = AngleQuestions()
    monkeypatch.setattr(store_module, "MIN_SIMILARITY", -1)  # tested on its own below
    return angles


def test_keywords_are_the_default_and_need_no_model(angles):
    angles._embedder = object()  # would fail if it were touched
    assert texts(angles.search("70")) == texts(angles.search("70", mode="lexical")) == ["70"]


def test_semantic_mode_is_the_search_by_meaning(modes):
    assert modes.search("70", mode="semantic", k=3) == modes.search_semantic(at(0)[0], k=3)


def test_hybrid_puts_a_chunk_in_both_lists_first(modes):
    hits = modes.search("3", mode="hybrid", k=3)
    assert texts(hits) == ["3", "0", "1"]
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 64)  # first by word, 4th by meaning
    assert hits[1].score == pytest.approx(1 / 61)


def test_hybrid_keeps_what_only_one_search_found(modes):
    """Equal scores: the keyword result goes first."""
    assert texts(modes.search("70", mode="hybrid", k=3)) == ["70", "0", "1"]


def test_being_in_both_lists_beats_being_first_in_one(angles):
    def ranking(*names):
        return [replace(angles.search("1", k=1)[0], chunk_id=n) for n in names]

    one = ranking("a", *"bcdefghi", "both")
    two = ranking("z", *"yxwvutsr", "both")
    fused = store_module._fuse([one, two], 3)
    assert [hit.chunk_id for hit in fused] == ["both", "a", "z"]
    assert fused[0].score == pytest.approx(2 / 70)


def test_a_smaller_k_is_the_start_of_the_same_hybrid_list(modes):
    everything = modes.search("58", mode="hybrid", k=MAX_K)
    assert len(everything) == MAX_K and everything[0].text == "58"
    assert modes.search("58", mode="hybrid", k=4) == everything[:4]
    assert modes.search("58", mode="hybrid", k=0) == everything[:1]


def test_hybrid_looks_past_k_in_the_keyword_list(modes):
    """The winner is 2nd by word and 1st by meaning, so k=1 must not hide its place."""
    class LastWord(AngleQuestions):
        def encode_chunks(self, texts):
            return super().encode_chunks([text.split()[-1] for text in texts])

    modes._embedder = LastWord()
    put(modes, "words", "words", ["tree 80", "tree with more words 0", "other 10"])
    build(modes._db, modes._embedder)
    assert texts(modes.search("tree", corpus="words")) == ["tree 80", "tree with more words 0"]
    assert texts(modes.search("tree", corpus="words", mode="hybrid", k=1)) == [
        "tree with more words 0"
    ]


@pytest.mark.parametrize("mode, expected", [
    ("lexical", ["80"]), ("semantic", ["70", "80", "85"]), ("hybrid", ["80", "70", "85"]),
])
def test_every_mode_honours_filters(modes, mode, expected):
    assert texts(modes.search("80", mode=mode, corpus="small")) == expected
    assert modes.search("80", mode=mode, corpus="small", source_id="near") == []


@pytest.mark.parametrize("mode", ["lexical", "semantic", "hybrid"])
@pytest.mark.parametrize("question", ["", "   ", None])
def test_a_blank_question_finds_nothing_in_any_mode(modes, mode, question):
    assert modes.search(question, mode=mode) == []


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_without_vectors_no_mode_falls_back_to_keywords(modes, mode):
    put(modes, "new", "small", [5])
    with pytest.raises(VectorsUnavailable):
        modes.search("70", mode=mode)


def test_a_question_the_model_cannot_read(modes):
    """It matches nothing by meaning, but must not hide that the vectors are stale."""
    modes._embedder.problems = lambda questions: {0: "is unreadable"}
    assert modes.search("70", mode="semantic") == []
    assert texts(modes.search("70", mode="hybrid")) == ["70"]
    put(modes, "new", "small", [5])
    for mode in ("semantic", "hybrid"):
        with pytest.raises(VectorsUnavailable, match="have changed"):
            modes.search("70", mode=mode)


def test_hybrid_leaves_out_what_is_not_close_in_meaning(modes, monkeypatch):
    """cos 70 is 0.342 and cos 80 is 0.174."""
    monkeypatch.undo()
    assert store_module.MIN_SIMILARITY == 0.30
    assert texts(modes.search("nothing", mode="hybrid", corpus="small")) == ["70"]
    assert modes.search("nothing", mode="hybrid", source_id="farther") == []
    assert texts(modes.search("85", mode="hybrid", source_id="farther")) == ["85"]


def test_an_unknown_mode_is_an_error(angles):
    with pytest.raises(ValueError, match="lexical, semantic, hybrid"):
        angles.search("70", mode="Hybrid")


def test_an_ingest_between_the_two_halves_of_a_hybrid_search(modes, monkeypatch):
    modes._db.execute("PRAGMA journal_mode = WAL")
    real = store_module.VectorIndex.load

    def ingest_first(db):
        with Store(modes.path) as other:
            put(other, "near", "big", [40])
        return real(db)

    monkeypatch.setattr(store_module.VectorIndex, "load", ingest_first)
    assert texts(modes.search("3", mode="hybrid", k=2)) == ["3", "0"]
    assert not modes._db.in_transaction


def test_the_model_is_made_once_on_first_need(angles, monkeypatch):
    made = []
    monkeypatch.setattr(store_module, "Embedder",
                        lambda profile: made.append(profile.device) or AngleQuestions())
    monkeypatch.delenv("KB_GPU", raising=False)
    angles.search("70")
    assert made == []
    angles.search("70", mode="semantic")
    angles.search("70", mode="hybrid")
    assert made == ["cpu"]


def test_keyword_search_does_not_load_the_semantic_packages(tmp_path):
    """They take up to a minute to import, and a normal install does not have them."""
    code = (
        "import sys; from kb_mcp.store import Store; "
        f"Store({str(tmp_path / 'x.sqlite')!r}).search('word'); "
        "print([m for m in ('numpy', 'faiss', 'torch') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.strip() == "[]", done.stderr


@pytest.mark.model
def test_real_model_finds_what_keywords_miss(tmp_path):
    with Store(tmp_path / "real.sqlite") as s:
        put(s, "a", "c", ["The physician prescribed medicine.", "Trains leave every hour."])
        embedder = Embedder(DeviceProfile.resolve(False))
        build(s._db, embedder)
        question = "Which doctor gave out drugs?"
        assert s.search(question) == []
        assert texts(s.search_semantic(embedder.encode_query(question), k=1)) == [
            "The physician prescribed medicine."
        ]

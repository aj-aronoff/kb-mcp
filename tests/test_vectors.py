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

"""Fast tests use a fake embedder. The one marked `model` uses the real one."""

import hashlib
import sqlite3
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("faiss")

from kb_mcp import vectors  # noqa: E402
from kb_mcp.chunking import Chunk  # noqa: E402
from kb_mcp.embed import DIM, DeviceProfile, Embedder, EmbeddingUnavailable  # noqa: E402
from kb_mcp.store import Store  # noqa: E402
from kb_mcp.vectors import VectorIndex, VectorsUnavailable, build  # noqa: E402

WORDS = ["apple", "banana", "cherry", "date"]


def direction(*axes):
    vector = np.zeros(DIM, dtype=np.float32)
    vector[list(axes)] = 1
    return vector / np.linalg.norm(vector)


class FakeEmbedder:
    """Each word points along its own axis. "bad" cannot be embedded."""

    def __init__(self, during=lambda: None):
        self.during = during

    def problems(self, texts):
        return {i: "is bad" for i, text in enumerate(texts) if text == "bad"}

    def count_too_long(self, texts):
        return sum(text == "date" for text in texts)

    def encode_chunks(self, texts):
        assert "bad" not in texts
        self.during()
        rows = [direction(WORDS.index(t) if t in WORDS else 9) for t in texts]
        return np.array(rows, dtype=np.float32).reshape(-1, DIM)


def chunk_id(source_id, text):
    return hashlib.sha256(f"{source_id}/{text}".encode()).hexdigest()[:16]


def put(store, source_id, *texts):
    """Index one document, with one chunk per text."""
    store.replace_source(
        source_id=source_id, corpus="c", title="t", path="p", kind="md", backend="text",
        attribution="a", licence_note="l", distributable=True,
        chunks=[
            Chunk(chunk_id(source_id, t), source_id, i, None, i, i + 1, t)
            for i, t in enumerate(texts)
        ],
    )  # fmt: skip


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "kb.sqlite") as store:
        put(store, "fruit", *WORDS)
        yield store


@pytest.fixture
def db(store):
    return store._db


def test_each_chunk_is_found_by_its_own_vector(db):
    report = build(db, FakeEmbedder())
    assert (report.indexed, report.too_long, report.left_out) == (4, 1, {})
    index = VectorIndex.load(db)
    assert len(index) == 4
    for axis, word in enumerate(WORDS):
        ((found, score),) = index.search(direction(axis), 1)
        assert found == chunk_id("fruit", word)
        assert score == pytest.approx(1.0)


def test_results_are_best_first_with_cosine_scores(db):
    build(db, FakeEmbedder())
    query = np.zeros(DIM, dtype=np.float32)
    query[[2, 0]] = 0.8, 0.6
    hits = VectorIndex.load(db).search(query, 2)
    assert [found for found, _ in hits] == [chunk_id("fruit", w) for w in ("cherry", "apple")]
    assert [score for _, score in hits] == pytest.approx([0.8, 0.6])
    assert all(type(score) is float for _, score in hits)


def test_asking_for_more_than_there_are(db):
    build(db, FakeEmbedder())
    hits = VectorIndex.load(db).search(direction(0), 50)
    assert len({found for found, _ in hits}) == len(hits) == 4


def test_unusable_chunks_are_left_out_and_reported(store, db):
    put(store, "mixed", "bad", "egg")
    put(store, "late", "fig")
    report = build(db, FakeEmbedder())
    assert report.indexed == 6
    assert report.left_out == {chunk_id("mixed", "bad"): "is bad"}
    index = VectorIndex.load(db)
    hits = index.search(direction(9), 2)  # the chunks after the gap keep their own ids
    assert {found for found, _ in hits} == {chunk_id("mixed", "egg"), chunk_id("late", "fig")}
    assert index.search(direction(3), 1)[0][0] == chunk_id("fruit", "date")


def test_an_index_of_only_unusable_chunks(store, db):
    put(store, "fruit", "bad")
    assert build(db, FakeEmbedder()).indexed == 0
    assert VectorIndex.load(db).search(direction(0), 5) == []


def test_nothing_to_build_from(tmp_path):
    with Store(tmp_path / "empty.sqlite") as store:
        with pytest.raises(ValueError, match="no chunks"):
            build(store._db, FakeEmbedder())


def test_no_vectors_yet_says_how_to_build_them(db):
    with pytest.raises(VectorsUnavailable, match="no vectors yet.*--embed"):
        VectorIndex.load(db)


@pytest.mark.parametrize(
    "texts", [["apple"], [*WORDS, "egg"], [*WORDS[:3], "egg"], []],
    ids=["fewer", "more", "one changed", "none"],
)  # fmt: skip
def test_changed_documents_are_refused(store, db, texts):
    build(db, FakeEmbedder())
    index = VectorIndex.load(db)
    assert index.is_current(db)
    put(store, "fruit", *texts)
    assert not index.is_current(db)
    with pytest.raises(VectorsUnavailable, match="have changed"):
        VectorIndex.load(db)
    if texts:
        build(db, FakeEmbedder())
        assert len(VectorIndex.load(db)) == len(texts)


def test_indexing_unchanged_documents_again_keeps_the_vectors(store, db):
    build(db, FakeEmbedder())
    put(store, "other", "egg")
    build(db, FakeEmbedder())
    put(store, "fruit", *WORDS)  # now last in the table, in a different order
    index = VectorIndex.load(db)
    assert len(index) == 5
    assert index.search(direction(2), 1)[0][0] == chunk_id("fruit", "cherry")


@pytest.mark.parametrize("column", ["model", "revision"])
def test_vectors_from_another_model_are_refused(db, column):
    build(db, FakeEmbedder())
    db.execute(f"UPDATE embeddings_info SET {column} = 'other'")
    with pytest.raises(VectorsUnavailable, match="another model"):
        VectorIndex.load(db)


@pytest.mark.parametrize(
    "damage",
    [
        "DELETE FROM embeddings WHERE rowid = 1",
        "UPDATE embeddings SET vector = x'00' WHERE rowid = 1",
        "UPDATE embeddings SET vector = zeroblob(3072) WHERE rowid = 1",
    ],
)
def test_damaged_vectors_are_refused(db, damage):
    build(db, FakeEmbedder())
    db.execute(damage)
    with pytest.raises(VectorsUnavailable, match="damaged"):
        VectorIndex.load(db)


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e30, 0.5, 0])
def test_damaged_numbers_are_refused(db, value):
    build(db, FakeEmbedder())
    wrong = (direction(0) * 0 + value).astype("<f4") if value != 0.5 else direction(0) / 2
    db.execute("UPDATE embeddings SET vector = ? WHERE rowid = 1", (wrong.tobytes(),))
    with pytest.raises(VectorsUnavailable, match="damaged"):
        VectorIndex.load(db)


def test_a_failed_build_keeps_the_previous_vectors(db, monkeypatch):
    build(db, FakeEmbedder())

    class Short(FakeEmbedder):
        def encode_chunks(self, texts):
            return super().encode_chunks(texts)[:-1]

    with pytest.raises(ValueError):
        build(db, Short())
    assert not db.in_transaction
    assert len(VectorIndex.load(db)) == 4


def test_an_ingest_during_the_build_is_noticed(store, db, tmp_path):
    build(db, FakeEmbedder())

    def ingest():
        with Store(store.path) as other:
            put(other, "fruit", "egg")

    with pytest.raises(RuntimeError, match="changed during the build"):
        build(db, FakeEmbedder(during=ingest))
    with pytest.raises(VectorsUnavailable, match="have changed"):
        VectorIndex.load(db)


def test_loading_sees_one_version_of_the_database(store, db, monkeypatch):
    """A build that lands halfway through loading must not be half read."""
    build(db, FakeEmbedder())
    db.execute("PRAGMA journal_mode = WAL")  # lets another connection write meanwhile
    real = vectors._fingerprint

    def then_rebuild(connection):
        result = real(connection)
        monkeypatch.setattr(vectors, "_fingerprint", real)
        with Store(store.path) as other:
            put(other, "fruit", "egg", *WORDS[1:])
            build(other._db, FakeEmbedder())
        return result

    monkeypatch.setattr(vectors, "_fingerprint", then_rebuild)
    index = VectorIndex.load(db)
    assert index.search(direction(0), 1)[0][0] == chunk_id("fruit", "apple")
    assert not db.in_transaction
    assert not index.is_current(db)


def test_loading_from_a_read_only_connection(store, db):
    build(db, FakeEmbedder())
    reader = sqlite3.connect(f"file:{store.path}?mode=ro", uri=True)
    assert len(VectorIndex.load(reader)) == 4
    reader.close()


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(db, k):
    build(db, FakeEmbedder())
    with pytest.raises(ValueError, match="at least 1"):
        VectorIndex.load(db).search(direction(0), k)


@pytest.mark.parametrize(
    "vector", [np.ones(3), np.ones((1, DIM)), np.full(DIM, np.nan), np.full(DIM, np.inf)]
)
def test_a_wrong_query_vector_raises(db, vector):
    build(db, FakeEmbedder())
    with pytest.raises(ValueError, match="finite numbers"):
        VectorIndex.load(db).search(vector, 1)


def test_missing_faiss_says_how_to_install_it(db, monkeypatch):
    build(db, FakeEmbedder())
    monkeypatch.setitem(sys.modules, "faiss", None)
    with pytest.raises(EmbeddingUnavailable, match="semantic"):
        VectorIndex.load(db)


def test_messages_and_reports_hold_no_document_text(store, db):
    put(store, "fruit", "bad", "apple")
    report = build(db, FakeEmbedder())
    assert "apple" not in repr(report)
    db.execute("DELETE FROM embeddings")
    with pytest.raises(VectorsUnavailable) as caught:
        VectorIndex.load(db)
    assert "apple" not in str(caught.value)


@pytest.mark.model
def test_real_model_finds_a_paraphrase(store, db):
    put(
        store, "fruit",
        "The queue manager fails over to a standby node.",
        "Bread is baked from flour, water and yeast.",
        "\U0001f680",
    )  # fmt: skip
    embedder = Embedder(DeviceProfile.resolve(False))
    report = build(db, embedder)
    assert report.indexed == 2 and len(report.left_out) == 1
    query = embedder.encode_query("How do I make a loaf?")
    ((found, score), (_, other)) = VectorIndex.load(db).search(query, 5)
    assert found == chunk_id("fruit", "Bread is baked from flour, water and yeast.")
    assert 1 > score > other

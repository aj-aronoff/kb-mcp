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

"""SQLite storage, and search by words, by meaning, or by both.

Schema
------
``sources`` holds one row per document, including the ``attribution`` and
``licence_note`` strings taken from :mod:`kb_mcp.sources`. Keeping them in the
database — rather than assembling them at query time — is what makes a citation
*code-assembled*: the server reads a stored string and returns it unchanged.

``chunks`` holds the retrievable spans. ``chunks_fts`` is an FTS5 external-content
index over ``chunks.text``; external content means the text is stored once, not
twice, and the index refers back by rowid.

Two more tables hold the vectors for searching by meaning. ``vectors.py`` owns them.

Search modes
------------
``lexical`` matches words (FTS5 and bm25), ``semantic`` matches meaning (the vectors
from ``vectors.py``), and ``hybrid`` fuses the two lists by rank. See ``Store.search``.
The sections below are about ``lexical``.

Ranking
-------
SQLite's ``bm25()`` returns a value where *more negative is more relevant*. This
module negates it so that callers can treat a higher ``score`` as better, which
is the convention every client expects.

The absolute magnitude is not meaningful and must not be rounded for display.
bm25 weights each term by inverse document frequency, so on a small corpus where
most chunks match the query the scores are correct but tiny — of the order of
1e-6 — and they grow as the corpus does. Only the *ordering* carries meaning,
which is why the server also returns a 1-based ``rank``. An early version of this
module rounded the score to four decimal places and reported every hit as 0.0.

Query handling
--------------
FTS5's MATCH grammar will raise on unbalanced quotes, bare operators and
punctuation. User text is therefore tokenised to word characters, each token
quoted, and the tokens combined with ``OR``. A chunk must also share a
word that is not very common, or "the" would be enough to match almost any chunk. OR rather than AND is a deliberate
recall choice for a small corpus: bm25 already pushes documents matching more of
the query to the top, so AND would mostly just discard usable answers. See
``docs/corpus/CHUNKING.md``.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from .chunking import Chunk
from .embed import DeviceProfile, Embedder
from .vectors import VectorIndex, _one_moment

__all__ = ["Store", "SearchHit", "fts_query"]

_TOKEN = re.compile(r"\w+", re.UNICODE)

# Words too common to be evidence of anything. A chunk sharing only these with the
# question is not a match; they still count towards the order of chunks that are.
# This is the Snowball project's English list, not one fitted to this corpus.
_COMMON = frozenset("""
    i me my myself we our ours ourselves you your yours yourself yourselves
    he him his himself she her hers herself it its itself
    they them their theirs themselves
    what which who whom this that these those
    am is are was were be been being have has had having do does did doing
    would should could ought cannot
    a an the and but if or because as until while
    of at by for with about against between into through during before after
    above below to from up down in out on off over under
    again further then once here there when where why how
    all any both each few more most other some such no nor not only own same
    so than too very
    m re ve ll d s t isn aren wasn weren hasn haven hadn doesn don didn
    wouldn shan shouldn can couldn mustn let
""".split())  # The last two lines are "don't", "I'm" and so on, as _TOKEN splits them.

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id     TEXT PRIMARY KEY,
    corpus        TEXT NOT NULL,
    title         TEXT NOT NULL,
    path          TEXT NOT NULL,
    kind          TEXT NOT NULL,
    backend       TEXT NOT NULL,
    attribution   TEXT NOT NULL,
    licence_note  TEXT NOT NULL,
    distributable INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY,
    chunk_id   TEXT NOT NULL UNIQUE,
    source_id  TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    ordinal    INTEGER NOT NULL,
    page       INTEGER,
    char_start INTEGER NOT NULL,
    char_end   INTEGER NOT NULL,
    text       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_by_source ON chunks(source_id, ordinal);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
"""


# Ceiling on `k` in Store.search, which clamps silently. Public so a caller that
# REPORTS k can refuse a larger value instead of mislabelling its output.
MAX_K = 50

# What Store.search accepts as `mode`.
MODES = ("lexical", "semantic", "hybrid")

# Reciprocal-rank fusion: a chunk scores 1 / (60 + rank) in each list it is in. The
# 60 is the constant from the paper that introduced the method (Cormack, Clarke and
# Buettcher, 2009). It makes places near the top close in value, so being in both
# lists beats being first in one. It was not tuned on this corpus.
RRF_CONSTANT = 60

# `hybrid` ignores chunks less similar than this. Something is always nearest, even
# to a question the corpus does not cover, and returning it would pass for evidence.
# Measured 1 Jan 2027 on the real index: the best chunk for 15 off-topic questions
# scored 0.13 to 0.295, and for 13 of the 15 test questions 0.329 or more. Keyword
# search finds the other two. It belongs to this model; measure again for another.
MIN_SIMILARITY = 0.30

# Ceiling on `neighbours` in Store.get_chunk, each side. Also clamps.
MAX_NEIGHBOURS = 5


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One retrieval result, carrying its own provenance."""

    chunk_id: str
    source_id: str
    source_title: str
    corpus: str
    page: int | None
    ordinal: int
    char_start: int
    char_end: int
    score: float
    text: str
    attribution: str
    licence_note: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "source_title": self.source_title,
            "corpus": self.corpus,
            "page": self.page,
            "ordinal": self.ordinal,
            "char_span": [self.char_start, self.char_end],
            "score": self.score,
            "text": self.text,
            "attribution": self.attribution,
            "licence_note": self.licence_note,
        }


def fts_query(raw: str, *, skip_common: bool = False) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH expression.

    Returns an empty string when the input contains no usable tokens, which the
    caller must treat as "no results" rather than as a query for everything.
    ``skip_common`` leaves out very common words such as "the", but keeps one that
    stands out in capitals, as in "What is the WHO?".
    """
    raw = raw or ""
    tokens = _TOKEN.findall(raw)
    if skip_common:
        shouting = raw.isupper()  # then capitals say nothing
        tokens = [
            token for token in tokens
            if token.lower() not in _COMMON
            or (token.isupper() and len(token) > 1 and not shouting)
        ]
    return " OR ".join(f'"{token}"' for token in tokens)


def _fuse(rankings: Sequence[Sequence[SearchHit]], k: int) -> list[SearchHit]:
    """One ranking from several, by reciprocal-rank fusion. ``score`` is the sum.

    Uses places, not scores: bm25 and cosine similarity are on different scales.
    Equal sums keep the order of the earlier ranking.
    """
    hits: dict[str, SearchHit] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            hits.setdefault(hit.chunk_id, hit)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (RRF_CONSTANT + rank)
    best = sorted(scores, key=lambda chunk_id: -scores[chunk_id])[:k]
    return [replace(hits[chunk_id], score=scores[chunk_id]) for chunk_id in best]


class Store:
    """Read/write access to the index. Open once, reuse.

    ``embedder`` is only needed to search by meaning. Without one, the first such
    search makes its own, which loads the model; pass one to share it.
    """

    def __init__(self, path: Path | str, *, embedder: Embedder | None = None):
        self._embedder = embedder
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    # ── lifecycle ────────────────────────────────────────────────────────────

    def close(self) -> None:
        """Close the database."""
        self._db.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ── writing ──────────────────────────────────────────────────────────────

    def replace_source(
        self,
        *,
        source_id: str,
        corpus: str,
        title: str,
        path: str,
        kind: str,
        backend: str,
        attribution: str,
        licence_note: str,
        distributable: bool,
        chunks: Iterable[Chunk] = (),
    ) -> int:
        """Insert or replace a source and its chunks. Returns the chunk count.

        One transaction: an interruption leaves the previous version whole
        rather than a source row with no chunks.
        """
        with self._db:
            self._delete_chunks_for(source_id)
            self._db.execute("DELETE FROM sources WHERE source_id = ?", (source_id,))
            self._db.execute(
                "INSERT INTO sources (source_id, corpus, title, path, kind, backend,"
                " attribution, licence_note, distributable)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    source_id, corpus, title, path, kind, backend,
                    attribution, licence_note, int(distributable),
                ),
            )
            return self._insert_chunks(chunks)

    def _delete_chunks_for(self, source_id: str) -> None:
        """Remove a document's chunks and their FTS rows. The caller owns the transaction."""
        rows = self._db.execute(
            "SELECT id, text FROM chunks WHERE source_id = ?", (source_id,)
        ).fetchall()
        for row in rows:
            # External-content FTS5 requires an explicit 'delete' row.
            self._db.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', ?, ?)",
                (row["id"], row["text"]),
            )
        self._db.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))

    def add_chunks(self, chunks: Iterable[Chunk]) -> int:
        """Insert chunks and mirror them into the FTS index. Returns the count."""
        with self._db:
            return self._insert_chunks(chunks)

    def _insert_chunks(self, chunks: Iterable[Chunk]) -> int:
        """The inserts alone. The caller owns the transaction."""
        added = 0
        for chunk in chunks:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO chunks"
                " (chunk_id, source_id, ordinal, page, char_start, char_end, text)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    chunk.chunk_id, chunk.source_id, chunk.ordinal, chunk.page,
                    chunk.char_start, chunk.char_end, chunk.text,
                ),
            )
            if cursor.rowcount:
                self._db.execute(
                    "INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)",
                    (cursor.lastrowid, chunk.text),
                )
                added += 1
        return added

    # ── reading ──────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        corpus: str | None = None,
        source_id: str | None = None,
        mode: str = "lexical",
    ) -> list[SearchHit]:
        """The best ``k`` chunks for a question. An empty query returns nothing.

        ``lexical`` matches words, ``semantic`` matches meaning, and ``hybrid``
        fuses the two, leaving out chunks that are not close in meaning.

        The last two raise VectorsUnavailable or EmbeddingUnavailable when they
        cannot run. They never fall back to ``lexical``, which would pass one kind of
        result off as another. A question the model cannot read matches nothing by
        meaning, so ``hybrid`` then has only the keyword matches.

        Scores are only comparable within one search.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
        k = max(1, min(int(k), MAX_K))
        where = {"corpus": corpus, "source_id": source_id}
        if mode == "lexical":
            return self._search_lexical(query, k=k, **where)
        if not (query or "").strip():
            return []

        if self._embedder is None:
            self._embedder = Embedder(DeviceProfile.resolve())
        if self._embedder.problems([query]):
            vector = None  # nothing the model knows, such as one emoji
            VectorIndex.load(self._db)  # still raise if there are no usable vectors
        else:
            vector = self._embedder.encode_query(query)
        if mode == "semantic":
            return [] if vector is None else self.search_semantic(vector, k=k, **where)

        # As deep as each search goes, whatever k is, so a smaller k gives the start
        # of the same list. One version of the database for both.
        with _one_moment(self._db):
            rankings = [self._search_lexical(query, k=MAX_K, **where)]
            if vector is not None:
                rankings.append([
                    hit for hit in self.search_semantic(vector, k=MAX_K, **where)
                    if hit.score >= MIN_SIMILARITY
                ])
        return _fuse(rankings, k)

    def _search_lexical(
        self, query: str, *, k: int, corpus: str | None, source_id: str | None
    ) -> list[SearchHit]:
        """The chunks sharing words with the question, best bm25 score first.

        Every word counts towards the order, but a chunk must share at least one that
        is not very common.
        """
        telling = fts_query(query, skip_common=True)
        if not telling:
            return []

        sql = [
            "SELECT c.chunk_id, c.source_id, s.title AS source_title, s.corpus,",
            "       c.page, c.ordinal, c.char_start, c.char_end, c.text,",
            "       s.attribution, s.licence_note,",
            "       -bm25(chunks_fts) AS score",
            "  FROM chunks_fts",
            "  JOIN chunks  c ON c.id = chunks_fts.rowid",
            "  JOIN sources s ON s.source_id = c.source_id",
            " WHERE chunks_fts MATCH ?",
            "   AND c.id IN (SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?)",
        ]
        params: list[Any] = [fts_query(query), telling]
        if corpus:
            sql.append("   AND s.corpus = ?")
            params.append(corpus)
        if source_id:
            sql.append("   AND c.source_id = ?")
            params.append(source_id)
        sql.append(" ORDER BY score DESC LIMIT ?")
        params.append(max(1, min(int(k), MAX_K)))

        rows = self._db.execute("\n".join(sql), params).fetchall()
        return [self._hit(row) for row in rows]

    def search_semantic(
        self,
        vector,
        *,
        k: int = 5,
        corpus: str | None = None,
        source_id: str | None = None,
    ) -> list[SearchHit]:
        """The chunks nearest in meaning, best first. ``score`` is cosine similarity.

        ``vector`` is the question, from ``Embedder.encode_query``. Raises
        VectorsUnavailable if the index has no vectors or they are out of date.
        """
        k = max(1, min(int(k), MAX_K))
        where, params = ["1"], []
        if corpus:
            where.append("s.corpus = ?")
            params.append(corpus)
        if source_id:
            where.append("c.source_id = ?")
            params.append(source_id)
        # One version of the database throughout, or an ingest halfway through could
        # remove a chunk between ranking it and reading it.
        with _one_moment(self._db):
            index = VectorIndex.load(self._db)
            allowed = {
                row["chunk_id"]: row
                for row in self._db.execute(
                    "SELECT c.chunk_id, c.source_id, s.title AS source_title, s.corpus,"
                    "       c.page, c.ordinal, c.char_start, c.char_end, c.text,"
                    "       s.attribution, s.licence_note"
                    "  FROM chunks c JOIN sources s ON s.source_id = c.source_id"
                    " WHERE " + " AND ".join(where),
                    params,
                )
            }
        # FAISS cannot filter, so rank everything and then filter. Ranking only the
        # best few would lose the matches of a narrow filter without saying so.
        ranked = index.search(vector, max(1, len(index)))
        best = [(allowed[i], score) for i, score in ranked if i in allowed][:k]
        return [self._hit({**dict(row), "score": score}) for row, score in best]

    def get_chunk(self, chunk_id: str, *, neighbours: int = 0) -> list[SearchHit]:
        """One chunk, optionally with adjacent chunks from the same source.

        ``neighbours`` is clamped to MAX_NEIGHBOURS each side, so that one call
        cannot hand out a whole licensed document.
        """
        span = max(0, min(int(neighbours), MAX_NEIGHBOURS))
        # Found by id, then read by position: an ingest in between could put another
        # chunk in that position.
        with _one_moment(self._db):
            row = self._db.execute(
                "SELECT source_id, ordinal FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            if row is None:
                return []
            rows = self._db.execute(
                "SELECT c.chunk_id, c.source_id, s.title AS source_title, s.corpus,"
                "       c.page, c.ordinal, c.char_start, c.char_end, c.text,"
                "       s.attribution, s.licence_note, 0.0 AS score"
                "  FROM chunks c JOIN sources s ON s.source_id = c.source_id"
                " WHERE c.source_id = ? AND c.ordinal BETWEEN ? AND ?"
                " ORDER BY c.ordinal",
                (row["source_id"], row["ordinal"] - span, row["ordinal"] + span),
            ).fetchall()
        return [self._hit(r) for r in rows]

    def list_sources(self, corpus: str | None = None) -> list[dict[str, Any]]:
        """Indexed documents with counts and provenance. No document text."""
        sql = (
            "SELECT s.source_id, s.corpus, s.title, s.kind, s.backend,"
            "       s.attribution, s.licence_note, s.distributable,"
            "       COUNT(c.id) AS chunk_count,"
            "       COUNT(DISTINCT c.page) AS page_count"
            "  FROM sources s LEFT JOIN chunks c ON c.source_id = s.source_id"
        )
        params: Sequence[Any] = ()
        if corpus:
            sql += " WHERE s.corpus = ?"
            params = (corpus,)
        sql += " GROUP BY s.source_id ORDER BY s.corpus, s.title"
        return [
            {
                "source_id": r["source_id"],
                "corpus": r["corpus"],
                "title": r["title"],
                "kind": r["kind"],
                "extraction_backend": r["backend"],
                "chunks": r["chunk_count"],
                "pages": r["page_count"] or None,
                "attribution": r["attribution"],
                "licence_note": r["licence_note"],
                "distributable": bool(r["distributable"]),
            }
            for r in self._db.execute(sql, params).fetchall()
        ]

    def stats(self) -> dict[str, int]:
        """How many sources and chunks are indexed."""
        sources = self._db.execute("SELECT COUNT(*) AS n FROM sources").fetchone()["n"]
        chunks = self._db.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        return {"sources": sources, "chunks": chunks}

    @staticmethod
    def _hit(row: sqlite3.Row | dict[str, Any]) -> SearchHit:
        """A SearchHit from a row that has all of its columns."""
        return SearchHit(
            chunk_id=row["chunk_id"],
            source_id=row["source_id"],
            source_title=row["source_title"],
            corpus=row["corpus"],
            page=row["page"],
            ordinal=row["ordinal"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            score=float(row["score"]),
            text=row["text"],
            attribution=row["attribution"],
            licence_note=row["licence_note"],
        )

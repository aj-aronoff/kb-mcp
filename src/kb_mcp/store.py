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

"""SQLite storage and full-text retrieval.

Schema
------
``sources`` holds one row per document, including the ``attribution`` and
``licence_note`` strings taken from :mod:`kb_mcp.sources`. Keeping them in the
database — rather than assembling them at query time — is what makes a citation
*code-assembled*: the server reads a stored string and returns it unchanged.

``chunks`` holds the retrievable spans. ``chunks_fts`` is an FTS5 external-content
index over ``chunks.text``; external content means the text is stored once, not
twice, and the index refers back by rowid.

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
quoted, and the tokens combined with ``OR``. OR rather than AND is a deliberate
recall choice for a small corpus: bm25 already pushes documents matching more of
the query to the top, so AND would mostly just discard usable answers. See
``docs/CHUNKING.md``.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .chunking import Chunk

__all__ = ["Store", "SearchHit", "fts_query"]

_TOKEN = re.compile(r"\w+", re.UNICODE)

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


def fts_query(raw: str) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH expression.

    Returns an empty string when the input contains no usable tokens, which the
    caller must treat as "no results" rather than as a query for everything.
    """
    tokens = _TOKEN.findall(raw or "")
    return " OR ".join(f'"{token}"' for token in tokens)


class Store:
    """Read/write access to the index. Open once, reuse."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)

    # ── lifecycle ────────────────────────────────────────────────────────────

    def close(self) -> None:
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
    ) -> None:
        """Insert or replace a source, dropping any chunks it already had."""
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

    def _delete_chunks_for(self, source_id: str) -> None:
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
        added = 0
        with self._db:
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
    ) -> list[SearchHit]:
        """Full-text search, most relevant first. Empty query returns nothing."""
        expression = fts_query(query)
        if not expression:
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
        ]
        params: list[Any] = [expression]
        if corpus:
            sql.append("   AND s.corpus = ?")
            params.append(corpus)
        if source_id:
            sql.append("   AND c.source_id = ?")
            params.append(source_id)
        sql.append(" ORDER BY score DESC LIMIT ?")
        params.append(max(1, min(int(k), 50)))

        rows = self._db.execute("\n".join(sql), params).fetchall()
        return [self._hit(row) for row in rows]

    def get_chunk(self, chunk_id: str, *, neighbours: int = 0) -> list[SearchHit]:
        """One chunk, optionally with adjacent chunks from the same source."""
        row = self._db.execute(
            "SELECT source_id, ordinal FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            return []
        span = max(0, int(neighbours))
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
        sources = self._db.execute("SELECT COUNT(*) AS n FROM sources").fetchone()["n"]
        chunks = self._db.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        return {"sources": sources, "chunks": chunks}

    @staticmethod
    def _hit(row: sqlite3.Row) -> SearchHit:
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

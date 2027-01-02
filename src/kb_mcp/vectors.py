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

"""Build, store and search the vectors for every chunk in an index.

The vectors live in the same SQLite file as the chunks, and FAISS searches a copy
in memory. One file means one transaction: a build that is interrupted leaves the
previous vectors whole, and the two can never come from different builds. At a few
hundred chunks, loading them takes milliseconds.

Vectors are derived from licensed text, so they fall under the same rule as the
database: never committed.

**Out-of-date vectors are refused, not used.** Every build records which chunks it
was made from. If the chunks have changed since, loading raises, because a search
would otherwise miss new text without saying so.
"""

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass

from .embed import _BROKEN_INSTALL, DIM, MODEL, REVISION, EmbeddingUnavailable, _missing

_SCHEMA = (
    # No foreign key: indexing an unchanged document deletes its chunks and inserts
    # them again with the same ids, and the vectors are still right for those.
    """CREATE TABLE IF NOT EXISTS embeddings (
        chunk_id TEXT PRIMARY KEY,
        vector   BLOB NOT NULL
    )""",
    # At most one row: what the vectors were made with, and from.
    """CREATE TABLE IF NOT EXISTS embeddings_info (
        only_row INTEGER PRIMARY KEY CHECK (only_row = 1),
        model    TEXT NOT NULL,
        revision TEXT NOT NULL,
        chunks   TEXT NOT NULL,
        vectors  INTEGER NOT NULL
    )""",
)
_STORED = "<f4"  # little-endian float32, on any machine
_REBUILD = (
    "To build them: python -m kb_mcp.ingest --embed"
    "\n(add --db PATH if the index is not the default one)"
)


class VectorsUnavailable(EmbeddingUnavailable):
    """The index has no vectors that can be trusted; the message says why."""


@dataclass(frozen=True)
class BuildReport:
    """What a build did. Holds ids and counts, never text."""

    indexed: int
    too_long: int  # indexed, but the model did not read to the end
    left_out: dict[str, str]  # chunk_id: why it has no vector


def build(db, embedder) -> BuildReport:
    """Make a vector for every chunk, replacing any already there.

    Chunks that cannot be searched by meaning are left out and reported. Keyword
    search still finds them.

    **Hold the ingest lock (``ingest._only_ingest``) for the whole call.** An
    ``ingest --rebuild`` swaps in a new database file, and without the lock the
    vectors could be written to the old one, and lost, with success reported.
    """
    made_from = _fingerprint(db)
    chunks = db.execute("SELECT chunk_id, text FROM chunks ORDER BY id").fetchall()
    if not chunks:
        raise ValueError("there are no chunks to build vectors for")

    problems = embedder.problems([text for _, text in chunks])
    usable = [chunk for i, chunk in enumerate(chunks) if i not in problems]
    texts = [text for _, text in usable]
    too_long = embedder.count_too_long(texts)
    vectors = embedder.encode_chunks(texts)

    for statement in _SCHEMA:
        db.execute(statement)
    with db:
        db.execute("DELETE FROM embeddings")
        # That took the write lock, so nothing can change from here on. Encoding
        # took a while, and an ingest may have run in the meantime.
        if _fingerprint(db) != made_from:
            raise RuntimeError("the chunks changed during the build; run it again")
        db.executemany(
            "INSERT INTO embeddings VALUES (?, ?)",
            [
                (chunk_id, vector.astype(_STORED).tobytes())
                for (chunk_id, _), vector in zip(usable, vectors, strict=True)
            ],
        )
        db.execute(
            "INSERT OR REPLACE INTO embeddings_info VALUES (1, ?, ?, ?, ?)",
            (MODEL, REVISION, made_from, len(usable)),
        )
    return BuildReport(
        indexed=len(usable),
        too_long=too_long,
        left_out={chunks[i][0]: reason for i, reason in problems.items()},
    )


class VectorIndex:
    """The vectors of one build, ready to search. Make one with ``load``."""

    def __init__(self, faiss_index, chunk_ids, made_from):
        self._index = faiss_index
        self._chunk_ids = chunk_ids  # FAISS knows a vector only by its position
        self._made_from = made_from

    def __len__(self) -> int:
        return len(self._chunk_ids)

    @classmethod
    def load(cls, db) -> "VectorIndex":
        """Read the vectors into memory, or raise VectorsUnavailable."""
        try:
            import faiss
            import numpy as np
        except _BROKEN_INSTALL as exc:
            raise _missing(exc) from exc

        with _one_moment(db):
            made = db.execute(
                "SELECT name FROM sqlite_master WHERE name = 'embeddings_info'"
            ).fetchone()
            info = made and db.execute(
                "SELECT model, revision, chunks, vectors FROM embeddings_info"
            ).fetchone()
            if not info:
                raise VectorsUnavailable(f"This index has no vectors yet. {_REBUILD}")
            model, revision, made_from, count = info
            if (model, revision) != (MODEL, REVISION):
                raise VectorsUnavailable(
                    f"These vectors came from another model ({model}). {_REBUILD}"
                )
            if made_from != _fingerprint(db):
                raise VectorsUnavailable(
                    f"The documents have changed since these vectors were made. {_REBUILD}"
                )
            rows = db.execute("SELECT chunk_id, vector FROM embeddings ORDER BY rowid").fetchall()

        damaged = VectorsUnavailable(f"The stored vectors are damaged. {_REBUILD}")
        size = DIM * np.dtype(_STORED).itemsize
        if len(rows) != count or any(len(vector) != size for _, vector in rows):
            raise damaged
        vectors = np.frombuffer(b"".join(v for _, v in rows), dtype=_STORED)
        vectors = vectors.reshape(-1, DIM).astype(np.float32)
        # Every vector was stored with length 1. This also refuses NaN and infinity,
        # which FAISS would rank wrongly without complaint.
        with np.errstate(over="ignore", invalid="ignore"):
            lengths = (vectors * vectors).sum(axis=1)
        if not (abs(lengths - 1) < 0.001).all():
            raise damaged
        # Inner product on unit vectors is cosine similarity. Exact search: at this
        # size an approximate index would lose accuracy and save nothing.
        index = faiss.IndexFlatIP(DIM)
        index.add(vectors)
        return cls(index, [chunk_id for chunk_id, _ in rows], made_from)

    def is_current(self, db) -> bool:
        """Was this made from exactly the chunks now in ``db``?"""
        return self._made_from == _fingerprint(db)

    def search(self, vector, k: int) -> list[tuple[str, float]]:
        """The ``k`` nearest chunks as (chunk_id, cosine similarity), best first.

        ``vector`` is what ``Embedder.encode_query`` returns. Gives fewer than
        ``k`` only when there are fewer vectors.
        """
        import numpy as np

        if k < 1:
            raise ValueError(f"k must be at least 1, not {k}")
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (DIM,) or not np.isfinite(vector).all():
            raise ValueError(f"expected {DIM} finite numbers, got shape {vector.shape}")
        k = min(k, len(self))  # FAISS fills the places it cannot with position -1
        if k == 0:
            return []
        scores, positions = self._index.search(vector.reshape(1, DIM), k)
        return [
            (self._chunk_ids[position], float(score))
            for position, score in zip(positions[0], scores[0])
        ]


def _fingerprint(db) -> str:
    """A hash of which chunks are in the index.

    The ids are enough: each is itself a hash of its chunk's source, place and text.
    """
    digest = hashlib.sha256()
    for (chunk_id,) in db.execute("SELECT chunk_id FROM chunks ORDER BY chunk_id"):
        digest.update(chunk_id.encode() + b"\n")
    return digest.hexdigest()


@contextmanager
def _one_moment(db):
    """Make several reads see the same version of the database."""
    if db.in_transaction:
        yield
        return
    db.execute("BEGIN")
    try:
        yield
    finally:
        db.rollback()

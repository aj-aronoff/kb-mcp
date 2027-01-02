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

"""Build the index from a corpus directory.

Usage::

    python -m kb_mcp.ingest --corpus public-demo
    python -m kb_mcp.ingest --corpus private --rebuild
    python -m kb_mcp.ingest --corpus private --path /some/other/dir
    python -m kb_mcp.ingest --corpus fetched --fetch
    python -m kb_mcp.ingest --embed

``--fetch`` downloads a corpus's documents from their publishers first, verifying
a pinned SHA-256 for each. That is how a document which may be read but not
redistributed gets indexed without this project reproducing it: the repository
ships a URL, not the file. See ``kb_mcp.fetch``.

``--embed`` makes the vectors that search by meaning needs, for every chunk already
in the index. It runs on its own and never reads a document, so it cannot change
what is indexed. Run it again after indexing. See ``kb_mcp.vectors``.

``--path`` indexes a directory **in place** instead of the corpus's default
location. That exists so material can be indexed without being copied into this
repository — relevant both for third-party documents that must not be
redistributed, and for the author's own working notes, which are not public
merely because they are his.

Output is counts and filenames only. Document text is never printed, because
this command is routinely run against material whose text must not be
reproduced.
"""

from __future__ import annotations

import argparse
import contextlib
import sqlite3
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

from .chunking import (
    DEFAULT_FLOOR,
    DEFAULT_MIN,
    DEFAULT_OVERLAP,
    DEFAULT_TARGET,
    Chunk,
    chunk_document,
)
from .embed import DeviceProfile, Embedder
from .extract import SUPPORTED_SUFFIXES, extract
from .fetch import FETCHABLE, FetchError, fetch_corpus
from .sources import CORPORA, corpus_root
from .store import Store
from .vectors import VectorIndex, build

DEFAULT_DB = Path(__file__).resolve().parent.parent.parent / "data" / "kb.sqlite"


def iter_documents(root: Path) -> list[Path]:
    """Every supported document under ``root``, sorted for deterministic runs."""
    if not root.exists():
        return []
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def ingest_corpus(
    corpus: str,
    *,
    db_path: Path = DEFAULT_DB,
    root: Path | None = None,
    target: int = DEFAULT_TARGET,
    overlap: int = DEFAULT_OVERLAP,
    minimum: int = DEFAULT_MIN,
    floor: int = DEFAULT_FLOOR,
) -> dict[str, int]:
    """Index one corpus. Re-running is idempotent: chunk ids are content hashes."""
    spec = CORPORA[corpus]
    directory = root or corpus_root(corpus)
    documents = iter_documents(directory)

    totals = {"documents": 0, "pages": 0, "chunks": 0, "skipped": 0, "dropped": 0,
              "pictures": 0}
    with Store(db_path) as store:
        for path in documents:
            pages = extract(path)
            if not pages:
                totals["skipped"] += 1
                print(f"  skip (no text)  {path.name}", file=sys.stderr)
                continue

            backend = " + ".join(sorted({page.backend for page in pages if not page.picture}
                                        or {page.backend for page in pages}))
            page_count = len({page.number for page in pages})
            pictures = sum(page.picture for page in pages)
            relative = path.relative_to(directory).as_posix()
            source_id = f"{corpus}:{relative}"
            file_spec = spec.spec_for(path.name)

            def chunk_pages(page_floor: int) -> tuple[list[Chunk], list[tuple]]:
                chunks: list[Chunk] = []
                drops: list[tuple] = []
                for page in pages:
                    chunks.extend(chunk_document(
                        page.text,
                        source_id,
                        page=page.number,
                        target=target,
                        overlap=overlap,
                        minimum=minimum,
                        # Only paginated text has page numbers to remove.
                        floor=0 if page.number is None or page.picture else page_floor,
                        normalised=True,
                        start_ordinal=len(chunks),
                        # The document is protected below, not each page of it.
                        protect_last=False,
                        on_drop=lambda *drop: drops.append(drop),
                    ))
                return chunks, drops

            chunks, drops = chunk_pages(floor)
            if not chunks:
                # Every page was only a number. Dropping them all would leave a
                # document that is listed but can never be found.
                chunks, drops = chunk_pages(0)

            for page_number, offset, length in drops:
                # Never silent: a dropped chunk is reported with its file, page
                # and offset. Never its text - the corpus is licensed.
                totals["dropped"] += 1
                print(
                    f"    dropped sub-floor chunk: {path.name} page {page_number} "
                    f"offset {offset} ({length} chars < floor {floor})",
                    file=sys.stderr,
                )

            chunk_total = store.replace_source(
                source_id=source_id,
                corpus=corpus,
                title=file_spec.title,
                path=relative,
                kind=path.suffix.lower().lstrip("."),
                backend=backend,
                attribution=file_spec.attribution,
                licence_note=file_spec.licence_note,
                distributable=spec.distributable,
                chunks=chunks,
            )

            totals["documents"] += 1
            totals["pages"] += page_count
            totals["pictures"] += pictures
            totals["chunks"] += chunk_total
            print(
                f"  {path.name:<46} {page_count:>3} page(s)  {chunk_total:>4} chunk(s)"
                f"  {pictures:>3} picture(s)  [{backend}]"
            )
    return totals


# How long to wait for another process to finish with the index.
BUSY_SECONDS = 5.0

_SIDECARS = ("-journal", "-wal", "-shm")


class IndexBusy(RuntimeError):
    """Another ingest holds this index."""


@contextlib.contextmanager
def _only_ingest(db: Path) -> Iterator[None]:
    """Hold ``<db>.lock`` so that one ingest at a time touches this index.

    An ingest holds no lock on the index itself while it extracts, so without
    this a --rebuild could swap the file out from under it, and two rebuilds
    would delete each other's work. The lock is an SQLite one because that is
    portable and is released when the process dies. The empty file stays behind:
    deleting it would let two processes lock two different files.
    """
    db.parent.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(str(db.with_name(db.name + ".lock")),
                           isolation_level=None, timeout=BUSY_SECONDS)
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise IndexBusy(str(exc)) from exc
        yield
    finally:
        lock.close()


def _when_free(db: Path, run: Callable[[], int]) -> int:
    """``run()``, or exit code 1 with a message if another ingest has the index."""
    try:
        return run()
    except IndexBusy as exc:
        print(f"  another ingest is using {db} ({exc}) - nothing was changed",
              file=sys.stderr)
        return 1


def _remove_sidecars(db: Path) -> None:
    """Delete the extra files SQLite keeps beside a database."""
    for suffix in _SIDECARS:
        db.with_name(db.name + suffix).unlink(missing_ok=True)


def _remove_database(db: Path) -> None:
    """Delete a database and the files beside it."""
    db.unlink(missing_ok=True)
    _remove_sidecars(db)


def _swap_in(new: Path, live: Path) -> None:
    """Replace ``live`` with ``new``.

    SQLite matches a journal to a database by NAME alone. One left beside
    ``live`` by a killed ingest would be replayed into the new file on its next
    open and corrupt it, so it has to be dealt with before the swap.
    """
    if live.exists():
        old = sqlite3.connect(str(live), isolation_level=None, timeout=BUSY_SECONDS)
        try:
            # Taking the write lock makes SQLite finish its own recovery, which
            # keeps the old index sound if the swap then fails. It raises
            # OperationalError when another process is still writing.
            old.execute("BEGIN IMMEDIATE")
            old.execute("ROLLBACK")
        except sqlite3.OperationalError:
            raise
        except sqlite3.DatabaseError:
            pass  # unreadable, which is a reason to rebuild, not to refuse
        finally:
            old.close()
    _remove_sidecars(live)
    new.replace(live)


def _build(args: argparse.Namespace) -> int:
    """Index the corpus. The caller has checked ``args`` and holds the lock."""
    # --rebuild builds beside the old index and swaps it in only on success.
    # Deleting first, however late, still lost a good index to one corrupt PDF.
    build_db = args.db
    if args.rebuild:
        build_db = args.db.with_name(args.db.name + ".rebuilding")
        _remove_database(build_db)   # left by a run that was killed
    try:
        totals = ingest_corpus(
            args.corpus, db_path=build_db, root=args.path,
            target=args.target, overlap=args.overlap,
            minimum=args.minimum, floor=args.floor,
        )
        if args.rebuild:
            if not totals["chunks"]:
                print("  no text was indexed - the existing index is unchanged",
                      file=sys.stderr)
                return 1
            try:
                _swap_in(build_db, args.db)
            except (sqlite3.OperationalError, OSError) as exc:
                print(f"  cannot replace {args.db}: {exc} - it is unchanged",
                      file=sys.stderr)
                return 1
            print(f"replaced {args.db}")
    finally:
        if args.rebuild:
            _remove_database(build_db)   # already gone after a swap
    print(
        f"\nindexed {totals['documents']} document(s), {totals['pages']} page(s), "
        f"{totals['chunks']} new chunk(s), {totals['skipped']} skipped, "
        f"{totals['dropped']} sub-floor chunk(s) dropped"
    )
    with Store(args.db) as store:
        print(f"index now holds {store.stats()}")
    return 0


def _embed(path: Path, want_gpu: bool | None) -> int:
    """Make vectors for the chunks already in ``path``. Reads no documents."""
    if not path.is_file():
        print(f"  no index at {path} - index a corpus first", file=sys.stderr)
        return 1
    try:
        profile = DeviceProfile.resolve(want_gpu)
        print(f"device={profile.device}", flush=True)  # loading can take a minute
        with _only_ingest(path), contextlib.closing(sqlite3.connect(str(path))) as db:
            report = build(db, Embedder(profile))
            for chunk_id, reason in report.left_out.items():
                # Where it is, never its text - the corpus is licensed.
                source_id, page = db.execute(
                    "SELECT source_id, page FROM chunks WHERE chunk_id = ?", (chunk_id,)
                ).fetchone()
                print(f"    no vector: {source_id} page {page} chunk {chunk_id} {reason}",
                      file=sys.stderr)
            loaded = len(VectorIndex.load(db))  # read back what was written
    except IndexBusy:
        raise
    except (ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"  no vectors were made: {exc}", file=sys.stderr)
        return 1
    print(f"{loaded} chunk(s) have vectors, {len(report.left_out)} left out, "
          f"{report.too_long} longer than the model reads")
    return 0


def main(argv: list[str] | None = None) -> int:
    """The command line. Returns 0 if everything asked for was done."""
    parser = argparse.ArgumentParser(
        prog="kb-mcp-ingest", description="Build the kb-mcp search index."
    )
    parser.add_argument("--corpus", choices=sorted(CORPORA),
                        help="what to index; required unless --embed is given")
    parser.add_argument("--embed", action="store_true",
                        help="make vectors for the chunks already in the index; "
                             "goes with --db and --gpu only")
    parser.add_argument("--gpu", action="store_true",
                        help="with --embed: use the GPU, and fail if there is none "
                             "(default: KB_GPU, else the CPU)")
    parser.add_argument("--path", type=Path, default=None,
                        help="index this directory instead of the corpus default")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--rebuild", action="store_true",
                        help="replace the whole database, every corpus in it; the "
                             "old one is kept if the run fails")
    parser.add_argument("--fetch", action="store_true",
                        help="download this corpus's documents from their "
                             "publishers first, verifying each pinned SHA-256")
    parser.add_argument("--force-fetch", action="store_true",
                        help="refetch even if a verified copy is already present")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--minimum", type=int, default=DEFAULT_MIN,
                        help="merge a trailing chunk shorter than this into its "
                             "predecessor, when the merge still fits in --target")
    parser.add_argument("--floor", type=int, default=DEFAULT_FLOOR,
                        help="drop a page's leading chunk when it is shorter than "
                             "this and is only a page number "
                             "(0 disables the floor)")
    args = parser.parse_args(argv)

    if args.embed:
        for name, value in vars(args).items():
            if name not in ("embed", "gpu", "db") and value != parser.get_default(name):
                parser.error(f"--embed does not index, so it cannot be combined with "
                             f"--{name.replace('_', '-')}; index first, then run it alone")
        return _when_free(args.db, lambda: _embed(args.db, args.gpu or None))
    if args.gpu:
        parser.error("--gpu only applies to --embed")
    if not args.corpus:
        parser.error("the following arguments are required: --corpus (or --embed)")

    # Validate EVERY chunking argument BEFORE any side effect: before --rebuild
    # replaces the index, before --fetch uses the network, before the store opens.
    #
    # chunk_document raises on a bad value, which would end the run in a
    # traceback. Reviewed 1 Jan 2027; the first version of this block covered only
    # --floor and --minimum, so `--target 100` (with the default overlap of
    # 150) still left {'sources': 1, 'chunks': 0} behind. The rule is that
    # nothing chunk_document can reject may reach it from the CLI. The fifth
    # pass found the block sitting below --rebuild and --fetch, so a bad flag
    # deleted a good index and only then reported the error.
    if args.target < 1:
        parser.error("--target must be >= 1")
    if args.overlap < 0 or args.overlap >= args.target:
        parser.error(
            f"--overlap {args.overlap} must be >= 0 and < --target "
            f"{args.target}"
        )
    if args.floor < 0:
        parser.error("--floor must be >= 0")
    if args.floor >= args.target:
        parser.error(
            f"--floor {args.floor} must be < --target {args.target}, "
            f"or every chunk is a runt"
        )
    if args.minimum < 0:
        parser.error("--minimum must be >= 0")

    directory = args.path or corpus_root(args.corpus)

    if args.fetch or args.force_fetch:
        if args.corpus not in FETCHABLE:
            print(
                f"corpus '{args.corpus}' has no fetchable documents; "
                f"fetchable: {', '.join(sorted(FETCHABLE)) or '(none)'}",
                file=sys.stderr,
            )
            return 2
        print(f"fetching corpus '{args.corpus}' from publishers")
        try:
            fetch_corpus(args.corpus, directory, force=args.force_fetch)
        except FetchError as exc:
            print(f"  FETCH FAILED: {exc}", file=sys.stderr)
            return 1
        print()

    print(f"corpus '{args.corpus}' from {directory}")
    if not directory.exists():
        print(f"  directory does not exist - nothing to do", file=sys.stderr)
        return 1

    if not iter_documents(directory):
        print("  no supported documents there - nothing to do", file=sys.stderr)
        return 1

    def locked_build() -> int:
        with _only_ingest(args.db):
            return _build(args)

    return _when_free(args.db, locked_build)


if __name__ == "__main__":
    raise SystemExit(main())

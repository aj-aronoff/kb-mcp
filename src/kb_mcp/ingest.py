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

``--fetch`` downloads a corpus's documents from their publishers first, verifying
a pinned SHA-256 for each. That is how a document which may be read but not
redistributed gets indexed without this project reproducing it: the repository
ships a URL, not the file. See ``kb_mcp.fetch``.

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
import sys
from pathlib import Path

from .chunking import DEFAULT_MIN, DEFAULT_OVERLAP, DEFAULT_TARGET, chunk_document
from .extract import SUPPORTED_SUFFIXES, extract
from .fetch import FETCHABLE, FetchError, fetch_corpus
from .sources import CORPORA, corpus_root
from .store import Store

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
) -> dict[str, int]:
    """Index one corpus. Re-running is idempotent: chunk ids are content hashes."""
    spec = CORPORA[corpus]
    directory = root or corpus_root(corpus)
    documents = iter_documents(directory)

    totals = {"documents": 0, "pages": 0, "chunks": 0, "skipped": 0}
    with Store(db_path) as store:
        for path in documents:
            pages = extract(path)
            if not pages:
                totals["skipped"] += 1
                print(f"  skip (no text)  {path.name}", file=sys.stderr)
                continue

            relative = path.relative_to(directory).as_posix()
            source_id = f"{corpus}:{relative}"
            file_spec = spec.spec_for(path.name)

            store.replace_source(
                source_id=source_id,
                corpus=corpus,
                title=file_spec.title,
                path=relative,
                kind=path.suffix.lower().lstrip("."),
                backend=pages[0].backend,
                attribution=file_spec.attribution,
                licence_note=file_spec.licence_note,
                distributable=spec.distributable,
            )

            ordinal = 0
            chunk_total = 0
            for page in pages:
                chunks = chunk_document(
                    page.text,
                    source_id,
                    page=page.number,
                    target=target,
                    overlap=overlap,
                    minimum=minimum,
                    normalised=True,
                    start_ordinal=ordinal,
                )
                ordinal += len(chunks)
                chunk_total += store.add_chunks(chunks)

            totals["documents"] += 1
            totals["pages"] += len(pages)
            totals["chunks"] += chunk_total
            print(
                f"  {path.name:<46} {len(pages):>3} page(s)  {chunk_total:>4} chunk(s)"
                f"  [{pages[0].backend}]"
            )
    return totals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kb-mcp-ingest", description="Build the kb-mcp search index."
    )
    parser.add_argument("--corpus", required=True, choices=sorted(CORPORA))
    parser.add_argument("--path", type=Path, default=None,
                        help="index this directory instead of the corpus default")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--rebuild", action="store_true",
                        help="delete the database first")
    parser.add_argument("--fetch", action="store_true",
                        help="download this corpus's documents from their "
                             "publishers first, verifying each pinned SHA-256")
    parser.add_argument("--force-fetch", action="store_true",
                        help="refetch even if a verified copy is already present")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args(argv)

    if args.rebuild and args.db.exists():
        args.db.unlink()
        print(f"removed {args.db}")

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

    totals = ingest_corpus(
        args.corpus, db_path=args.db, root=args.path,
        target=args.target, overlap=args.overlap,
    )
    print(
        f"\nindexed {totals['documents']} document(s), {totals['pages']} page(s), "
        f"{totals['chunks']} new chunk(s), {totals['skipped']} skipped"
    )
    with Store(args.db) as store:
        print(f"index now holds {store.stats()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

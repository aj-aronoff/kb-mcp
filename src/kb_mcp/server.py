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

"""The MCP server: read-only retrieval over the local index.

Three tools, one resource, one prompt. The server never generates prose — it
returns stored chunks and the stored attribution that belongs to each one. That
division is the point of the design: **the citation is assembled in code and the
model only passes it through.**

Grounding is enforced in the tool layer, not only in the prompt. ``search_corpus``
returns an explicit ``grounded: false`` and a refusal instruction when nothing
matches, so a client that ignores the prompt still cannot mistake "no evidence"
for "answer freely". A rule in a prompt is a request; a rule in code is a rule.

Run it::

    python -m kb_mcp.server              # stdio, the default
    KB_MCP_DB=/path/to/kb.sqlite python -m kb_mcp.server
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from .ingest import DEFAULT_DB
from .sources import describe
from .store import Store
from .timing import timed

__all__ = ["server", "main", "database_path"]

INSTRUCTIONS = """\
A searchable knowledge base over a local document corpus.

Call search_corpus to find evidence before answering a question about the
corpus. Every hit carries an `attribution` string: quote or cite it verbatim and
do not paraphrase a source into a different name. When search_corpus reports
`grounded: false`, say that the corpus does not cover the question instead of
answering from general knowledge.

Some indexed documents are third-party material that may be read here but not
redistributed; each hit's `licence_note` states the terms. Read the kb://licence
resource for the full position.
"""

server = MCPServer(
    name="kb-mcp",
    title="Knowledge base (local corpus)",
    instructions=INSTRUCTIONS,
)


def database_path() -> Path:
    """Index location: ``KB_MCP_DB`` if set, otherwise the packaged default."""
    override = os.environ.get("KB_MCP_DB")
    return Path(override) if override else DEFAULT_DB


def _open() -> Store:
    return Store(database_path())


@server.tool(
    title="Search the corpus",
    description=(
        "Full-text search over the indexed corpus. Returns ranked chunks, each "
        "with its source, page, and a verbatim attribution string. Use this "
        "before answering any question about the corpus."
    ),
)

@timed("search_corpus")
def search_corpus(
    query: str,
    k: int = 5,
    corpus: str | None = None,
    source_id: str | None = None,
) -> dict[str, Any]:
    """Search for passages relevant to ``query``.

    Args:
        query: Natural-language text or keywords. Punctuation and operators are
            stripped; the words are matched independently and ranked by bm25.
        k: Maximum number of chunks to return (1-50).
        corpus: Restrict to one corpus, e.g. "public-demo" or "private".
        source_id: Restrict to a single document, as reported by list_sources.

    Returns:
        A mapping with ``grounded`` (whether any evidence was found), ``hits``
        (ranked chunks with attribution), and, when nothing matched, an
        explicit instruction not to answer from general knowledge.
    """
    with _open() as store:
        hits = store.search(query, k=k, corpus=corpus, source_id=source_id)

    if not hits:
        return {
            "grounded": False,
            "query": query,
            "hits": [],
            "instruction": (
                "No passage in the corpus matched this query. Tell the user the "
                "corpus does not cover it. Do not answer from general knowledge "
                "and do not invent a citation."
            ),
        }

    return {
        "grounded": True,
        "query": query,
        "count": len(hits),
        "hits": [{"rank": i, **hit.as_dict()} for i, hit in enumerate(hits, start=1)],
        "instruction": (
            "Answer only from these passages. Cite each claim with the "
            "`attribution` string exactly as given, plus the page where present."
        ),
    }


@server.tool(
    title="Fetch a chunk with context",
    description=(
        "Retrieve one chunk by id, optionally with the chunks either side of it "
        "from the same document, for when a search hit is cut off mid-thought."
    ),
)
@timed("get_chunk")
def get_chunk(chunk_id: str, neighbours: int = 1) -> dict[str, Any]:
    """Fetch a chunk and its neighbours.

    Args:
        chunk_id: The ``chunk_id`` from a search_corpus hit.
        neighbours: How many chunks to include on each side (0 for none).

    Returns:
        A mapping with ``found`` and the chunks in document order.
    """
    with _open() as store:
        chunks = store.get_chunk(chunk_id, neighbours=neighbours)

    if not chunks:
        return {
            "found": False,
            "chunk_id": chunk_id,
            "instruction": (
                "No chunk with that id is in the index. Do not guess its "
                "contents; search again instead."
            ),
        }
    return {
        "found": True,
        "chunk_id": chunk_id,
        "count": len(chunks),
        "chunks": [chunk.as_dict() for chunk in chunks],
    }


@server.tool(
    title="List indexed documents",
    description=(
        "What is in the index: documents, their page and chunk counts, how their "
        "text was extracted, and their attribution and licence terms. Returns no "
        "document text."
    ),
)
@timed("list_sources")
def list_sources(corpus: str | None = None) -> dict[str, Any]:
    """Describe the indexed corpus without returning any of its content.

    Args:
        corpus: Restrict to one corpus name.

    Returns:
        A mapping with ``corpora`` (configured corpora and their distribution
        policy), ``sources`` (indexed documents) and ``totals``.
    """
    with _open() as store:
        sources = store.list_sources(corpus)
        totals = store.stats()
    return {
        "database": str(database_path()),
        "corpora": describe(),
        "sources": sources,
        "totals": totals,
    }


@server.resource(
    "kb://licence",
    name="Corpus licence position",
    description="The distribution terms this index operates under.",
    mime_type="text/markdown",
)
def licence_resource() -> str:
    """Serve docs/LICENCE-ANALYSIS.md, or a summary if it is absent."""
    doc = Path(__file__).resolve().parent.parent.parent / "docs" / "LICENCE-ANALYSIS.md"
    if doc.exists():
        return doc.read_text(encoding="utf-8")
    lines = ["# Corpus licence position", ""]
    for entry in describe():
        lines += [
            f"## {entry['corpus']}",
            "",
            entry["description"],
            "",
            f"- Redistributable: **{'yes' if entry['distributable'] else 'no'}**",
            f"- Terms: {entry['licence_note']}",
            "",
        ]
    return "\n".join(lines)


@server.prompt(
    title="Answer strictly from the corpus",
    description="Ask a question that may only be answered from retrieved passages.",
)
def grounded_answer(question: str) -> str:
    """Build a prompt that requires retrieval before an answer.

    Args:
        question: The user's question about the corpus.
    """
    return (
        f"Answer this question using only the indexed corpus: {question}\n\n"
        "Procedure, in order:\n"
        "1. Call search_corpus with the key terms of the question.\n"
        "2. If the result has `grounded: false`, reply that the corpus does not "
        "cover the question. Stop there. Do not answer from general knowledge.\n"
        "3. Otherwise answer only from the returned passages, and cite each claim "
        "with that hit's `attribution` string verbatim, including the page.\n"
        "4. If the passages are insufficient or contradictory, say so rather than "
        "filling the gap.\n\n"
        "Do not reword an attribution, and do not cite a source that did not "
        "appear in the search results."
    )


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()

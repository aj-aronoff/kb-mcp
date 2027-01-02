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
    KB_MCP_SEARCH=lexical python -m kb_mcp.server   # words only, no model

Search is by words and by meaning together (``hybrid``). The model that needs is
loaded once, in the background, because it can take minutes. Until it is ready, or
if it cannot be used, search is by words alone and every result says so.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from .embed import DeviceProfile, Embedder
from .ingest import DEFAULT_DB
from .sources import describe
from .store import MAX_NEIGHBOURS, Store
from .timing import timed

__all__ = ["server", "main", "database_path"]

INSTRUCTIONS = """\
A searchable knowledge base over a local document corpus.

Call search_corpus to find evidence before answering a question about the
corpus. Every hit carries an `attribution` string: quote or cite it verbatim and
do not paraphrase a source into a different name. When search_corpus reports
`grounded: false`, tell the user what that result's `instruction` says instead of
answering from general knowledge.

`search_mode` says how the search was done: `hybrid` is by words and meaning,
`lexical` is by words only. When there is a `search_note`, tell the user what it says.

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


class _Model:
    """The model for searching by meaning: loaded once, shared by every request."""

    def __init__(self) -> None:
        self.embedder: Embedder | None = None  # set only when it is ready
        self.why_not = "it is turned off"

    def start_loading(self) -> None:
        """Load the model in the background, so the server can answer at once."""
        self.why_not = "the model is still loading; search again in a minute or two"
        threading.Thread(target=self._load, name="load-model", daemon=True).start()

    def _load(self) -> None:
        """Runs in its own thread. Sets ``embedder``, or else ``why_not``."""
        try:
            embedder = Embedder(DeviceProfile.resolve())
            embedder.encode_query("load the model now")
        except Exception as exc:  # nothing would see it if it left this thread
            self.why_not = f"{exc}\nAfter fixing that, restart the server."
            print(f"search by meaning is unavailable: {exc}", file=sys.stderr, flush=True)
        else:
            self.embedder = embedder
            print("search by meaning is ready", file=sys.stderr, flush=True)


_model = _Model()


def _open() -> Store:
    """The index, for the tools that do not search by meaning."""
    return Store(database_path())


@server.tool(
    title="Search the corpus",
    description=(
        "Search the indexed corpus by words and by meaning. Returns ranked chunks, each "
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
        query: Natural-language text or keywords.
        k: Maximum number of chunks to return (1-50).
        corpus: Restrict to one corpus, e.g. "public-demo" or "private".
        source_id: Restrict to a single document, as reported by list_sources.

    Returns:
        A mapping with ``grounded`` (whether any evidence was found), ``hits``
        (ranked chunks with attribution), ``search_mode`` (and ``search_note`` when
        meaning could not be used), and, when nothing matched, an explicit
        instruction not to answer from general knowledge.
    """
    where = {"k": k, "corpus": corpus, "source_id": source_id}
    embedder, why_not = _model.embedder, _model.why_not
    with Store(database_path(), embedder=embedder) as store:
        if embedder is not None:
            try:
                # The store would use the words alone here, without saying so.
                if problem := embedder.problems([query]):
                    raise ValueError(f"the question {problem[0]}")
                hits = store.search(query, mode="hybrid", **where)
            # No usable vectors, a question the model cannot read, or a model that
            # failed or gave a bad vector.
            except (RuntimeError, ValueError) as exc:
                embedder, why_not = None, str(exc)
        if embedder is None:
            hits = store.search(query, mode="lexical", **where)

    if embedder is not None:
        used = {"search_mode": "hybrid"}
        no_match = "Tell the user the corpus does not cover it."
    else:
        used = {
            "search_mode": "lexical",
            "search_note": f"Searched by words only, not by meaning: {why_not}",
        }
        no_match = (
            "Only words were searched, not meaning (see `search_note`), so tell the "
            "user that nothing matched and that the corpus may still cover it."
        )

    if not hits:
        return {
            "grounded": False,
            "query": query,
            **used,
            "hits": [],
            "instruction": (
                f"No passage in the corpus matched this query. {no_match} Do not "
                "answer from general knowledge and do not invent a citation."
            ),
        }

    return {
        "grounded": True,
        "query": query,
        **used,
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
        "from the same document, for when a search hit is cut off mid-thought. "
        f"At most {MAX_NEIGHBOURS} either side; asking for more gives "
        f"{MAX_NEIGHBOURS}, so chunks further away may exist."
    ),
)
@timed("get_chunk")
def get_chunk(chunk_id: str, neighbours: int = 1) -> dict[str, Any]:
    """Fetch a chunk and its neighbours.

    Args:
        chunk_id: The ``chunk_id`` from a search_corpus hit.
        neighbours: How many chunks to include on each side, 0 to 5. More than 5
            gives 5, so chunks further away may exist.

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
    """Serve docs/corpus/LICENCE-ANALYSIS.md, or a summary if it is absent."""
    # docs/corpus/, not docs/ -- the file moved on 1 Jan 2027 when the
    # public-demo corpus root was narrowed. A stale path here does NOT raise:
    # doc.exists() is False and this resource silently serves the thinner
    # generated summary instead. On a licensed corpus that is the worst place
    # for a silent downgrade, so the path is asserted by a test.
    doc = (
        Path(__file__).resolve().parent.parent.parent
        / "docs" / "corpus" / "LICENCE-ANALYSIS.md"
    )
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
        "2. If the result has `grounded: false`, tell the user what its "
        "`instruction` says. Stop there. Do not answer from general knowledge.\n"
        "3. Otherwise answer only from the returned passages, and cite each claim "
        "with that hit's `attribution` string verbatim, including the page.\n"
        "4. If the passages are insufficient or contradictory, say so rather than "
        "filling the gap.\n\n"
        "Do not reword an attribution, and do not cite a source that did not "
        "appear in the search results."
    )


def main() -> None:
    """Start the server. KB_MCP_SEARCH=lexical leaves the model out."""
    mode = os.environ.get("KB_MCP_SEARCH") or "hybrid"
    if mode not in ("hybrid", "lexical"):
        raise SystemExit(f"KB_MCP_SEARCH must be hybrid or lexical, not {mode!r}")
    if mode == "hybrid":
        _model.start_loading()
    server.run("stdio")


if __name__ == "__main__":
    main()

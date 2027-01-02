# kb-mcp — a searchable knowledge base as an MCP server

A read-only [Model Context Protocol](https://modelcontextprotocol.io) server in
Python that exposes a chunked document corpus to any MCP client, where **every
result carries a citation assembled in code rather than written by a model**.

```
corpus (PDF / md / txt)
      │  ingest.py   ── extract → normalise → paragraph-aware chunker
      ▼
  data/kb.sqlite    ── chunks table + FTS5 index
      ▲
      │  server.py   ── MCP stdio server, read-only
      ▼
  MCP client (Claude Code, Cursor, anything that speaks MCP)
```

Ingestion and serving are deliberately separate halves: ingestion is a batch
script that writes, the server only reads.

## Why the citation is the point

Attribution and licence text are stored in the `sources` table at ingest time and
returned verbatim with every hit. The server never composes prose. A model using
this server copies a citation string; it does not author one, and therefore
cannot invent one.

Grounding is enforced in the **tool layer**, not only in the prompt. When nothing
matches, `search_corpus` returns `grounded: false` together with an explicit
instruction not to answer from general knowledge — so a client that ignores the
prompt still cannot mistake "no evidence" for "answer freely". A rule in a prompt
is a request; a rule in code is a rule.

## Common words are not evidence

Keyword search joins the words of a question with `OR`, so one shared word is enough
to match. That used to include words like "the" and "how", and almost any English
question found something. Now a chunk must share at least one word that is **not**
very common. Every word still counts towards the order of the results.

Measured on the author's index of 553 chunks:

| | before | after |
|---|---|---|
| questions the documents do not cover, correctly finding nothing | 0 of 25 | 8 of 25 |
| 15 fixed questions, keyword search | 13 answered, MRR 0.689 | the same |

The other 17 still share an ordinary word, such as "time", with some chunk, so a
result is a passage to check and not proof that the question is covered. The list of
common words is the Snowball project's English one. One in capitals still counts, as
in "What is the WHO?".

## What it exposes

| Surface | Name | Purpose |
|---|---|---|
| tool | `search_corpus(query, k, corpus, source_id)` | Ranked chunks with source, page, score, rank and attribution |
| tool | `get_chunk(chunk_id, neighbours)` | One chunk plus its neighbours, for context expansion |
| tool | `list_sources(corpus)` | Indexed documents, counts, extraction backend, licence terms — no text |
| resource | `kb://licence` | The licence position the index operates under |
| prompt | `grounded_answer(question)` | Requires retrieval first and refusal without evidence |

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'

# Build an index from the shipped corpus (this project's own docs)
.venv/bin/python -m kb_mcp.ingest --corpus public-demo

# Optional, after the semantic install below: vectors for searching by meaning.
# The server then searches by words and meaning together. The model loads in the
# background; KB_MCP_SEARCH=lexical turns it off.
.venv/bin/python -m kb_mcp.ingest --embed

# Serve it over stdio
.venv/bin/python -m kb_mcp.server
```

Register with Claude Code at project scope:

```bash
claude mcp add kb-mcp -s project -- \
  /path/to/kb-mcp/.venv/bin/python -m kb_mcp.server
```

The packages for searching by meaning are separate because they are large. Without
them the server searches by words alone, and says so. Install the CPU build of torch
first, or pip fetches several GB of GPU libraries:

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[semantic]'
.venv/bin/python -m pytest -m model    # tests against the real model; about 2 minutes
```

The index location can be overridden with `KB_MCP_DB`, which is how the tests
point the server at a temporary index.

## The two corpora

**`public-demo`** points at this repository's `docs/corpus/` directory — the
project's own documentation, written by its author and committed. It is
deliberately **not** rooted at `docs/`: working notes live there, and a corpus
rooted one level up swallows them (see `CLAUDE.md` §1). A fresh clone can build
an index and query it immediately, with no third-party material involved. The
server answers questions about its own design.

**`private`** ships empty. It is where a clone may index its own lawfully-held
indexing but **not** for redistribution. The directory is gitignored and will be
absent from any clone. `.gitignore` was committed *before* any corpus file was
copied in, so no commit in this repository's history ever had a corpus file
stageable. Read [`docs/corpus/LICENCE-ANALYSIS.md`](docs/corpus/LICENCE-ANALYSIS.md) — the
permission is quoted, its three limits are named, and one document's terms are
recorded as unestablished rather than assumed.

Ingestion prints counts and filenames only, never passages.

## Design notes

[`docs/corpus/CHUNKING.md`](docs/corpus/CHUNKING.md) covers the chunking strategy, the offset
invariant the whole system rests on, the size guarantee, the two bugs the tests
caught, and why retrieval uses `OR` rather than `AND`.

The invariant worth stating here: a chunk is a half-open span into the normalised
document text, so

```python
chunk.text == normalise(document)[chunk.char_start:chunk.char_end]
```

always holds. Provenance is checkable by re-derivation, not asserted. Chunk ids
are content hashes, so re-ingesting is idempotent.

PDF extraction prefers poppler's `pdftotext` and falls back to `pypdf` when poppler is
not on `PATH`. **Which backend ran is recorded per document and reported by
`list_sources`**, because extraction quality is part of provenance.

**Pages with columns are read one column at a time** (`columns.py`, poppler only).
`pdftotext -layout` copies the look of the page, so each line ran across both columns
and mixed two subjects. Tables also have text side by side, and their rows must stay
together, so a page is only read this way if both sides have wide lines and nothing looks like
a table. Any other page is read with `-layout`, as before.

**A picture is a chunk of its own** (`pictures.py`), made from the description the
publisher put in the PDF for screen readers. That needs the `pdf` extra. Nothing looks
at the picture itself, so one without a description is not indexed, and none is ever
made up.

To apply either to an existing index, run the ingest again and then `--embed`.

## Tests

```bash
.venv/bin/python -m pytest -q
```

`tests/test_server.py` does not import the server's functions and call them
directly — it launches `python -m kb_mcp.server` as a subprocess, completes the
MCP handshake, and exercises the tools, resource and prompt the way a real client
does, including the case where the corpus cannot answer.

## Status and honest scope

Built December 2026. Lexical retrieval (SQLite FTS5 with bm25) is complete and
tested. A semantic layer sits behind the same `store.py` interface and is not yet
implemented; hybrid ranking with reciprocal-rank fusion is the intended next
step.

This is the author's own work rather than a course exercise. It is a working MCP
server with a tested retrieval layer — not a claim to expertise in the protocol.

## Licence

Copyright (C) 2026 Avram (A.J.) Aronoff.

Licensed under the **GNU Affero General Public License, version 3 or later**
([`LICENSE`](LICENSE), or <https://www.gnu.org/licenses/agpl-3.0.html>). You may
read, run, study and modify this code freely. If you distribute it, or make a
modified version available to users over a network, section 13 requires you to
offer those users the corresponding source under the same licence.

**The corpus is not covered by this licence and is not in this repository.** The
code is the author's; the documents it indexes are not. `corpus/private/`, the
built index and any extracted text are gitignored and have never been committed.
See [`docs/corpus/LICENCE-ANALYSIS.md`](docs/corpus/LICENCE-ANALYSIS.md) for the terms each
source document carries and why the private corpus is indexed locally but never
redistributed.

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

"""End-to-end: start the server as a subprocess and speak MCP to it over stdio.

These tests do not import the server's functions and call them directly -- that
would prove only that Python works. They launch ``python -m kb_mcp.server``,
complete the protocol handshake, and exercise the tools, resource and prompt the
way a real client does.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from kb_mcp.chunking import chunk_document
from kb_mcp.store import Store

SRC = Path(__file__).resolve().parent.parent / "src"

DOC_A = (
    "Visual supports help children follow daily routines at home and at school.\n\n"
    "A first-then board shows one activity followed by a preferred activity.\n\n"
    "Timers paired with a schedule make transitions easier to predict."
)


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    """A small index built only from the author's own demo text."""
    path = tmp_path_factory.mktemp("kb") / "kb.sqlite"
    with Store(path) as store:
        store.replace_source(
            source_id="public-demo:guide.md", corpus="public-demo",
            title="Demo Guide", path="guide.md", kind="md", backend="text",
            attribution="Avram (A.J.) Aronoff, Demo Guide.",
            licence_note="Author's own work, distributed with this repository.",
            distributable=True,
        )
        store.add_chunks(chunk_document(DOC_A, "public-demo:guide.md", target=200))
    return path


def run_session(index_path, coroutine):
    """Launch the server over stdio and run ``coroutine(session)`` against it."""

    async def driver():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kb_mcp.server"],
            env={
                "KB_MCP_DB": str(index_path),
                "PYTHONPATH": str(SRC),
                "PATH": "/usr/bin:/bin",
            },
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await coroutine(session)

    return asyncio.run(asyncio.wait_for(driver(), timeout=60))


def payload(result):
    """The JSON a tool returned, whichever content shape the SDK used."""
    if getattr(result, "structuredContent", None):
        inner = result.structuredContent
        return inner.get("result", inner)
    return json.loads(result.content[0].text)


def test_handshake_and_tool_listing(index):
    tools = run_session(index, lambda s: s.list_tools())
    names = {t.name for t in tools.tools}
    assert {"search_corpus", "get_chunk", "list_sources"} <= names


def test_every_tool_publishes_a_description_and_schema(index):
    tools = run_session(index, lambda s: s.list_tools())
    for tool in tools.tools:
        assert tool.description and tool.description.strip(), tool.name
        # mcp 2.x exposes snake_case `input_schema`; v1 used `inputSchema`.
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema")
        assert schema.get("type") == "object", tool.name


def test_search_returns_hits_with_code_assembled_attribution(index):
    result = run_session(
        index, lambda s: s.call_tool("search_corpus", {"query": "first-then board", "k": 3})
    )
    data = payload(result)
    assert data["grounded"] is True
    assert data["hits"], "expected at least one hit"
    top = data["hits"][0]
    assert top["rank"] == 1
    assert top["attribution"] == "Avram (A.J.) Aronoff, Demo Guide."
    assert top["licence_note"]
    assert top["chunk_id"] and top["char_span"]


def test_search_without_a_match_refuses_instead_of_answering(index):
    result = run_session(
        index, lambda s: s.call_tool("search_corpus", {"query": "kubernetes helm chart"})
    )
    data = payload(result)
    assert data["grounded"] is False
    assert data["hits"] == []
    assert "not answer from general knowledge" in data["instruction"]


def test_search_with_unparseable_query_does_not_crash_the_server(index):
    result = run_session(
        index, lambda s: s.call_tool("search_corpus", {"query": 'NEAR( "unbalanced *'})
    )
    assert payload(result)["grounded"] is False


def test_get_chunk_round_trips_from_a_search_hit(index):
    async def search_then_fetch(session):
        hits = payload(await session.call_tool(
            "search_corpus", {"query": "visual supports routines"}))
        chunk_id = hits["hits"][0]["chunk_id"]
        return payload(await session.call_tool(
            "get_chunk", {"chunk_id": chunk_id, "neighbours": 1}))

    data = run_session(index, search_then_fetch)
    assert data["found"] is True
    assert 1 <= data["count"] <= 3
    assert all(c["attribution"] for c in data["chunks"])


def test_get_chunk_with_unknown_id_reports_not_found(index):
    data = payload(run_session(
        index, lambda s: s.call_tool("get_chunk", {"chunk_id": "deadbeef"})))
    assert data["found"] is False
    assert "do not guess" in data["instruction"].lower()


def test_list_sources_returns_provenance_and_no_document_text(index):
    data = payload(run_session(index, lambda s: s.call_tool("list_sources", {})))
    assert data["totals"]["sources"] == 1
    source = data["sources"][0]
    assert source["title"] == "Demo Guide"
    assert source["distributable"] is True
    assert "text" not in source
    assert any(c["corpus"] == "private" for c in data["corpora"])


def test_licence_resource_is_served(index):
    async def read_licence(session):
        resources = await session.list_resources()
        assert any(str(r.uri) == "kb://licence" for r in resources.resources)
        return await session.read_resource("kb://licence")

    contents = run_session(index, read_licence)
    body = contents.contents[0].text
    assert "licence" in body.lower() or "redistribut" in body.lower()


def test_grounded_answer_prompt_requires_retrieval_first(index):
    async def get_prompt(session):
        prompts = await session.list_prompts()
        assert any(p.name == "grounded_answer" for p in prompts.prompts)
        return await session.get_prompt(
            "grounded_answer", {"question": "What is a first-then board?"})

    result = run_session(index, get_prompt)
    text = " ".join(
        m.content.text for m in result.messages if hasattr(m.content, "text")
    )
    assert "search_corpus" in text
    assert "grounded: false" in text.lower()
    assert "What is a first-then board?" in text

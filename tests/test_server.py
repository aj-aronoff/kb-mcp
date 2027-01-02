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
import shutil
import sys
import threading
from pathlib import Path

import pytest

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

import kb_mcp.server as srv
from kb_mcp.chunking import chunk_document
from kb_mcp.embed import DeviceProfile, Embedder, EmbeddingUnavailable
from kb_mcp.store import Store
from kb_mcp.vectors import build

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


def run_session(index_path, coroutine, search="lexical", timeout=60):
    """Launch the server over stdio and run ``coroutine(session)`` against it.

    By words only unless asked: loading the model in every test would take minutes.
    """

    async def driver():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kb_mcp.server"],
            env={
                "KB_MCP_DB": str(index_path),
                "PYTHONPATH": str(SRC),
                "PATH": "/usr/bin:/bin",
                "KB_MCP_SEARCH": search,
            },
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await coroutine(session)

    return asyncio.run(asyncio.wait_for(driver(), timeout=timeout))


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


# ── the licence resource must serve the REAL file (added 1 Jan 2027) ─────────
#
# The path in server.py broke when LICENCE-ANALYSIS.md moved to docs/corpus/,
# and NOTHING failed: doc.exists() is False, so the resource silently fell back
# to the generated summary. test_licence_resource_is_served above could not
# catch it, because the fallback also contains "redistribut". On a licensed
# corpus a silent downgrade of the licence statement is the worst such failure,
# so the path is now asserted directly rather than inferred from the body.


def _licence_doc_path() -> Path:
    """The exact path server.licence_resource() builds, derived the same way."""
    import kb_mcp.server as srv

    return (
        Path(srv.__file__).resolve().parent.parent.parent
        / "docs" / "corpus" / "LICENCE-ANALYSIS.md"
    )


def test_licence_document_exists_where_the_server_looks_for_it():
    doc = _licence_doc_path()
    assert doc.exists(), (
        f"{doc} is missing, so kb://licence silently serves a generated "
        f"summary instead of the real licence analysis"
    )


def test_licence_resource_serves_the_file_and_not_the_fallback(index):
    async def read_licence(session):
        return await session.read_resource("kb://licence")

    body = run_session(index, read_licence).contents[0].text
    # A heading only the real document has. The generated fallback is built
    # from describe() and contains corpus names, never a document number.
    assert "# Corpus licence analysis" in body
    assert "quoted from the document itself" in body


def test_clients_are_told_the_neighbour_limit():
    """Clients see the tool's description, not the function's docstring."""
    import asyncio

    from kb_mcp.server import server
    from kb_mcp.store import MAX_NEIGHBOURS

    (tool,) = [t for t in asyncio.run(server.list_tools()) if t.name == "get_chunk"]
    assert f"At most {MAX_NEIGHBOURS} either side" in tool.description


# ── which search was used (Phase 4, step 8) ──────────────────────────────────

class FakeEmbedder:
    """Everything means the same as the demo guide, except "unrelated"."""

    def __init__(self, profile=None):
        self.questions = []

    def problems(self, texts):
        return {}

    def count_too_long(self, texts):
        return 0

    def encode_chunks(self, texts):
        np = pytest.importorskip("numpy")
        rows = np.zeros((len(texts), 384), dtype=np.float32)
        for row, text in zip(rows, texts):
            row[1 if "unrelated" in text else 0] = 1
        return rows

    def encode_query(self, text):
        self.questions.append(text)
        return self.encode_chunks([text])[0]


@pytest.fixture()
def in_process(index, tmp_path, monkeypatch):
    """The server module on a copy of the index that has vectors."""
    pytest.importorskip("faiss")
    db = tmp_path / "kb.sqlite"
    shutil.copy(index, db)
    with Store(db) as store:
        build(store._db, FakeEmbedder())
    monkeypatch.setenv("KB_MCP_DB", str(db))
    monkeypatch.setattr(srv, "_model", srv._Model())
    return srv


def test_combined_search_is_used_and_named_once_the_model_is_ready(in_process):
    in_process._model.embedder = FakeEmbedder()
    data = in_process.search_corpus("picture schedules")  # shares no word with the guide
    assert data["grounded"] is True and data["search_mode"] == "hybrid"
    assert "search_note" not in data


def test_combined_search_still_refuses_what_the_corpus_does_not_cover(in_process):
    in_process._model.embedder = FakeEmbedder()
    data = in_process.search_corpus("unrelated")
    assert data["grounded"] is False and data["search_mode"] == "hybrid"
    assert "corpus does not cover it" in data["instruction"]


def test_words_only_while_the_model_loads_and_says_so(in_process, monkeypatch):
    release = threading.Event()

    class Slow(FakeEmbedder):
        def encode_query(self, text):
            release.wait(10)
            return super().encode_query(text)

    monkeypatch.setattr(in_process, "Embedder", Slow)
    in_process._model.start_loading()
    try:
        data = in_process.search_corpus("timers")
        missed = in_process.search_corpus("picture schedules")
    finally:
        release.set()
    assert data["grounded"] is True and data["search_mode"] == "lexical"
    assert "still loading" in data["search_note"]
    assert missed["grounded"] is False
    assert "may still cover it" in missed["instruction"]
    assert "not answer from general knowledge" in missed["instruction"].replace("\n", " ")


def _wait_for_load():
    for thread in threading.enumerate():
        if thread.name == "load-model":
            thread.join(10)


def test_the_model_is_loaded_once_for_every_search(in_process, monkeypatch, capsys):
    made = []

    class Counted(FakeEmbedder):
        def __init__(self, profile):
            super().__init__()
            made.append(self)

    monkeypatch.setattr(in_process, "Embedder", Counted)
    in_process._model.start_loading()
    _wait_for_load()
    for _ in range(3):
        assert in_process.search_corpus("timers")["search_mode"] == "hybrid"
    assert len(made) == 1 and made[0].questions[1:] == ["timers"] * 3
    printed = capsys.readouterr()
    assert printed.out == "" and "is ready" in printed.err  # stdout belongs to MCP


@pytest.mark.parametrize("error", [EmbeddingUnavailable, ValueError])
def test_a_model_that_cannot_load_is_reported_in_every_result(in_process, monkeypatch, error):
    def broken(profile):
        raise error("the packages are not installed")

    monkeypatch.setattr(in_process, "Embedder", broken)
    in_process._model.start_loading()
    _wait_for_load()
    for _ in range(2):
        data = in_process.search_corpus("timers")
        assert data["grounded"] is True and data["search_mode"] == "lexical"
        assert "packages are not installed" in data["search_note"]
        assert "restart the server" in data["search_note"]  # it is only tried once


def test_out_of_date_vectors_mean_words_only_and_say_how_to_fix_it(in_process):
    in_process._model.embedder = FakeEmbedder()
    with Store(in_process.database_path()) as store:
        store.add_chunks(chunk_document("A new passage.", "public-demo:guide.md",
                                        start_ordinal=90))
    data = in_process.search_corpus("timers")
    assert data["hits"] and data["search_mode"] == "lexical"
    assert "have changed" in data["search_note"] and "--embed" in data["search_note"]


def test_a_question_the_model_cannot_read_is_not_called_combined(in_process):
    embedder = in_process._model.embedder = FakeEmbedder()
    embedder.problems = lambda questions: {0: "has nothing in it that the model knows"}
    data = in_process.search_corpus("timers")
    assert data["hits"] and data["search_mode"] == "lexical"
    assert "the question has nothing in it that the model knows" in data["search_note"]


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_a_model_that_fails_on_a_question_still_gets_keyword_results(in_process, error):
    def fail(question):
        raise error("gave a bad vector")

    in_process._model.embedder = FakeEmbedder()
    in_process._model.embedder.encode_query = fail
    data = in_process.search_corpus("timers")
    assert data["hits"] and data["search_mode"] == "lexical"
    assert "gave a bad vector" in data["search_note"]


def test_no_standing_rule_contradicts_a_words_only_result():
    """They used to order "the corpus does not cover it" for every empty result."""
    for rules in (srv.INSTRUCTIONS, srv.grounded_answer("question")):
        assert "does not cover" not in " ".join(rules.split())
        assert "`instruction`" in rules


def test_filters_and_k_reach_both_kinds_of_search(in_process):
    for embedder in (None, FakeEmbedder()):
        in_process._model.embedder = embedder
        assert in_process.search_corpus("activity schedule routines", k=1)["count"] == 1
        question = "activity schedule routines"
        assert in_process.search_corpus(question, corpus="private")["hits"] == []
        assert in_process.search_corpus(question, source_id="no such")["hits"] == []


def test_words_only_by_setting_says_it_is_turned_off(index):
    data = payload(run_session(
        index, lambda s: s.call_tool("search_corpus", {"query": "timers"})))
    assert data["search_mode"] == "lexical" and "turned off" in data["search_note"]


@pytest.mark.parametrize("setting, loads", [(None, 1), ("", 1), ("hybrid", 1), ("lexical", 0)])
def test_combined_is_the_default(monkeypatch, setting, loads):
    started = []
    monkeypatch.setattr(srv._Model, "start_loading", lambda self: started.append(1))
    monkeypatch.setattr(srv.server, "run", lambda transport: None)
    monkeypatch.delenv("KB_MCP_SEARCH", raising=False)
    if setting is not None:
        monkeypatch.setenv("KB_MCP_SEARCH", setting)
    srv.main()
    assert len(started) == loads


def test_an_unknown_search_setting_stops_the_server(monkeypatch):
    monkeypatch.setenv("KB_MCP_SEARCH", "semantic")
    with pytest.raises(SystemExit, match="hybrid or lexical"):
        srv.main()


@pytest.mark.model
def test_real_server_answers_at_once_then_switches_to_combined(index, tmp_path):
    db = tmp_path / "kb.sqlite"
    shutil.copy(index, db)
    with Store(db) as store:
        build(store._db, Embedder(DeviceProfile.resolve(False)))

    async def until_ready(session):
        async def ask(question):
            return payload(await session.call_tool("search_corpus", {"query": question}))

        first = await ask("timers")
        while (data := await ask("images that assist kids"))["search_mode"] == "lexical":
            assert "still loading" in data["search_note"]
            await asyncio.sleep(1)
        return first, data

    first, data = run_session(db, until_ready, search="hybrid", timeout=400)
    assert first["hits"] and first["search_mode"] == "lexical"
    assert data["grounded"] is True and data["search_mode"] == "hybrid"

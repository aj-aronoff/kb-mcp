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

"""The retrieval-measurement harness.

The test that matters most here is ``test_no_corpus_text_in_output``: the corpus
is licensed, and this tool's whole right to exist depends on it reporting ranks
without reporting passages.
"""

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import compare_retrieval as cr  # noqa: E402

from kb_mcp.chunking import chunk_document  # noqa: E402
from kb_mcp.embed import EmbeddingUnavailable  # noqa: E402
from kb_mcp.store import MAX_K, Store  # noqa: E402
from kb_mcp.vectors import build  # noqa: E402

# A phrase that exists ONLY inside the fixture corpus, so finding it anywhere in
# the output proves a passage leaked.
SECRET = "pangolins orchestrate the quarterly harpsichord audit"


@pytest.fixture()
def indexed(tmp_path):
    """A two-source index plus a matching query file. Returns (db, queries)."""
    db = tmp_path / "kb.sqlite"
    with Store(db) as store:
        store.replace_source(
            source_id="public-demo:a.md", corpus="public-demo", title="Doc A",
            path="a.md", kind="md", backend="text",
            attribution="A.J. Aronoff, Doc A.", licence_note="Author's own work.",
            distributable=True,
        )
        store.replace_source(
            source_id="licensed:b.pdf", corpus="licensed", title="Doc B",
            path="b.pdf", kind="pdf", backend="pypdf",
            attribution="Third party, Doc B, page 2.",
            licence_note="Not redistributable.", distributable=False,
        )
        store.add_chunks(chunk_document(
            f"Chunking strategy and overlap. {SECRET}.", "public-demo:a.md"))
        store.add_chunks(chunk_document(
            "Visual supports help children follow routines.", "licensed:b.pdf",
            page=2, start_ordinal=50))

    queries = tmp_path / "queries.json"
    queries.write_text(json.dumps({
        "k": 5,
        "queries": [
            {"id": "chunking", "q": "chunking strategy overlap",
             "expected": ["public-demo:a.md"]},
            {"id": "visual", "q": "visual supports routines",
             "expected": ["licensed:b.pdf"]},
        ],
    }), encoding="utf-8")
    return db, queries


def _run(args, capsys):
    code = cr.main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ── the licence control ──────────────────────────────────────────────────────

def test_no_corpus_text_in_output(indexed, capsys):
    """Ranks and ids may be reported. Passages may not."""
    db, queries = indexed
    for argv in ([f"--db={db}", f"--queries={queries}"],
                 [f"--db={db}", f"--queries={queries}", "--json"]):
        code, out, err = _run(argv, capsys)
        assert code == 0
        assert SECRET not in out, f"corpus passage leaked into stdout: {argv}"
        assert SECRET not in err, f"corpus passage leaked into stderr: {argv}"
        assert "Visual supports help children" not in out


def test_reportable_fields_exclude_text():
    """The whitelist is the control; this test is what keeps it one."""
    assert "text" not in cr.REPORTABLE_FIELDS
    assert set(cr.REPORTABLE_FIELDS) == {"chunk_id", "source_id", "score"}


# ── scoring ──────────────────────────────────────────────────────────────────

class _Hit:
    def __init__(self, source_id):
        self.source_id = source_id


@pytest.mark.parametrize("sources,expected,want", [
    (["a", "b", "c"], ["a"], 1),
    (["a", "b", "c"], ["c"], 3),
    (["a", "b", "c"], ["z"], None),
    ([], ["a"], None),
    (["a", "b"], ["b", "a"], 1),          # first acceptable wins, not best-listed
])
def test_rank_of(sources, expected, want):
    assert cr.rank_of([_Hit(s) for s in sources], expected) == want


def test_summarise_on_an_empty_run_has_every_key():
    """as_markdown reads these unconditionally; a partial dict crashed it."""
    summary = cr.summarise([], [], k=5)
    for key in ("queries", "answered", "k", "hit_at_1", "hit_at_k", "mrr",
                "ms_median", "ms_mean", "ms_max"):
        assert key in summary
    assert summary["queries"] == 0
    assert summary["mrr"] == 0.0


def test_unanswered_queries_cost_mrr():
    assert cr.summarise([1, 1], [0.1, 0.1], k=5)["mrr"] == 1.0
    assert cr.summarise([1, None], [0.1, 0.1], k=5)["mrr"] == 0.5


def test_hit_at_k_is_answered_as_a_rate():
    """One fact, two forms: a hit ranked below k is never returned at all.

    The old version passed rank 4 at k=3, which run_mode cannot produce.
    """
    summary = cr.summarise([1, 4, None, None], [0.1] * 4, k=5)
    assert summary["hit_at_k"] == summary["answered"] / summary["queries"] == 0.5
    assert summary["k"] == 5


def test_markdown_header_names_the_real_k(indexed, capsys):
    db, queries = indexed
    _, out, _ = _run([f"--db={db}", f"--queries={queries}", "--k=3"], capsys)
    assert "hit@3" in out
    assert "hit@5" not in out


# ── fixture validation ───────────────────────────────────────────────────────

def _write(tmp_path, spec):
    path = tmp_path / "q.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_expected_as_a_bare_string_is_rejected(tmp_path):
    """A string is iterable, so set("a:b") would match nothing and score a miss."""
    path = _write(tmp_path, {"queries": [
        {"id": "x", "q": "q", "expected": "public-demo:a.md"}]})
    with pytest.raises(cr.FixtureError, match="must be a list"):
        cr.load_fixture(path)


def test_duplicate_ids_are_rejected(tmp_path):
    path = _write(tmp_path, {"queries": [
        {"id": "x", "q": "one", "expected": ["a"]},
        {"id": "x", "q": "two", "expected": ["a"]}]})
    with pytest.raises(cr.FixtureError, match="duplicate id"):
        cr.load_fixture(path)


@pytest.mark.parametrize("spec,match", [
    ({}, "no top-level 'queries'"),
    ({"queries": []}, "non-empty list"),
    ({"queries": [{"id": "x", "q": "q"}]}, "expected"),
    ({"queries": [{"id": "x", "q": "q", "expected": []}]}, "empty"),
])
def test_malformed_fixtures_give_a_reason_not_a_traceback(tmp_path, spec, match):
    with pytest.raises(cr.FixtureError, match=match):
        cr.load_fixture(_write(tmp_path, spec))


@pytest.mark.parametrize("q", ["", "...", None, 5])
def test_a_query_with_nothing_to_search_for_is_rejected(tmp_path, q):
    """It would return nothing and be scored as a retrieval miss."""
    path = _write(tmp_path, {"queries": [{"id": "x", "q": q, "expected": ["a"]}]})
    with pytest.raises(cr.FixtureError, match="searchable word"):
        cr.load_fixture(path)


@pytest.mark.parametrize("item,match", [
    ({"id": "", "q": "word", "expected": ["a"]}, "'id'"),
    ({"id": ["x"], "q": "word", "expected": ["a"]}, "'id'"),
    ({"id": "x", "q": "word", "expected": [""]}, "non-empty source ids"),
    ({"id": "x", "q": "word", "expected": [7]}, "non-empty source ids"),
])
def test_ids_must_be_non_empty_strings(tmp_path, item, match):
    with pytest.raises(cr.FixtureError, match=match):
        cr.load_fixture(_write(tmp_path, {"queries": [item]}))


def test_a_source_with_no_chunks_counts_as_missing(tmp_path):
    """What an ingest interrupted between its two commits leaves behind."""
    with Store(tmp_path / "kb.sqlite") as store:
        store.replace_source(
            source_id="s", corpus="c", title="S", path="s.md", kind="md",
            backend="text", attribution="A", licence_note="L", distributable=True)
        with pytest.raises(cr.FixtureError, match="have no chunks"):
            cr.check_fixture(store, [{"id": "x", "q": "q", "expected": ["s"]}])


def test_lexical_names_its_mode_once_search_accepts_one():
    """Phase 4 plans hybrid as the default; lexical must not inherit it."""
    class HybridByDefault:
        def search(self, query, *, k=5, mode="hybrid"):
            return [mode]

    assert cr.MODES["lexical"](HybridByDefault(), "q", 5) == ["lexical"]


def test_bad_json_gives_a_reason(tmp_path):
    path = tmp_path / "q.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(cr.FixtureError, match="not valid JSON"):
        cr.load_fixture(path)


def test_missing_file_gives_a_reason(tmp_path):
    with pytest.raises(cr.FixtureError, match="cannot read"):
        cr.load_fixture(tmp_path / "nope.json")


def test_expected_source_absent_from_index_raises_rather_than_scoring_zero(indexed):
    """A broken fixture must not look like a retrieval failure."""
    db, _ = indexed
    with Store(db) as store:
        with pytest.raises(cr.FixtureError, match="not in the index"):
            cr.check_fixture(store, [{"id": "x", "q": "q",
                                      "expected": ["public-demo:renamed.md"]}])


def test_unexpected_index_sources_raise(indexed):
    """An index broader than the query set invalidates the baseline.

    Changed from warn to raise on 1 Jan 2027: the module docstring always
    claimed it "fails loudly" and `--allow-extra-sources` was parsed and never
    read, so the promise and the escape hatch were both fiction. A baseline
    that can move because the index grew is not a retrieval result.
    """
    db, _ = indexed
    with Store(db) as store:
        with pytest.raises(cr.FixtureError, match="licensed:b.pdf"):
            cr.check_fixture(store, [{"id": "x", "q": "q",
                                      "expected": ["public-demo:a.md"]}])


def test_allow_extra_downgrades_the_raise_to_a_warning(indexed):
    """The flag must actually do something -- it was a no-op until now."""
    db, _ = indexed
    with Store(db) as store:
        warnings = cr.check_fixture(store,
                                    [{"id": "x", "q": "q",
                                      "expected": ["public-demo:a.md"]}],
                                    allow_extra=True)
    assert any("licensed:b.pdf" in w for w in warnings)


def test_allow_extra_sources_flag_is_wired_to_the_check(indexed):
    """End to end: without the flag main() exits, with it main() succeeds."""
    db, _ = indexed
    narrow = Path(db).parent / "narrow.json"
    narrow.write_text(json.dumps({"queries": [
        {"id": "x", "q": "alpha", "expected": ["public-demo:a.md"]}]}))
    with pytest.raises(SystemExit):
        cr.main([f"--db={db}", f"--queries={narrow}"])
    assert cr.main([f"--db={db}", f"--queries={narrow}",
                    "--allow-extra-sources"]) == 0


# ── CLI guards ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("k", ["0", "-1", str(MAX_K + 1)])
def test_k_the_store_would_clamp_is_an_error_not_a_measurement(indexed, k):
    """--k 100 used to print a hit@100 column measured over 50 hits."""
    db, queries = indexed
    with pytest.raises(SystemExit):
        cr.main([f"--db={db}", f"--queries={queries}", f"--k={k}"])


def test_the_largest_honoured_k_is_accepted(indexed):
    db, queries = indexed
    assert cr.main([f"--db={db}", f"--queries={queries}", f"--k={MAX_K}"]) == 0


def test_max_k_is_the_ceiling_the_store_applies(tmp_path):
    with Store(tmp_path / "kb.sqlite") as store:
        store.replace_source(
            source_id="s", corpus="c", title="S", path="s.md", kind="md",
            backend="text", attribution="A", licence_note="L", distributable=True)
        store.add_chunks(chunk_document("\n\n".join(["alpha " * 20] * 60), "s",
                                        target=130, overlap=0, minimum=0))
        assert len(store.search("alpha", k=MAX_K)) == MAX_K
        assert len(store.search("alpha", k=MAX_K + 1)) == MAX_K


def test_missing_db_is_an_error(tmp_path, indexed):
    _, queries = indexed
    with pytest.raises(SystemExit):
        cr.main([f"--db={tmp_path / 'absent.sqlite'}", f"--queries={queries}"])


def test_repeated_mode_is_collapsed(indexed, capsys):
    """--mode lexical --mode lexical must not print two identical columns."""
    db, queries = indexed
    _, out, _ = _run([f"--db={db}", f"--queries={queries}",
                      "--mode=lexical", "--mode=lexical"], capsys)
    assert out.count("lexical rank") == 1


@pytest.fixture()
def embedder(monkeypatch):
    """Stands in for the model. Everything about visual aids points one way."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("faiss")

    class FakeEmbedder:
        def __init__(self, profile=None):
            pass

        def problems(self, texts):
            return {}

        def count_too_long(self, texts):
            return 0

        def encode_chunks(self, texts):
            rows = np.zeros((len(texts), 384), dtype=np.float32)
            for row, text in zip(rows, texts):
                row[0 if "isual" in text or "picture" in text else 1] = 1
            return rows

        def encode_query(self, text):
            return self.encode_chunks([text])[0]

    monkeypatch.setattr("kb_mcp.store.Embedder", FakeEmbedder)
    return FakeEmbedder()


ALL_MODES = ["--mode=lexical", "--mode=semantic", "--mode=hybrid"]


def test_all_three_modes_are_measured_and_told_apart(indexed, embedder, tmp_path, capsys):
    db, _ = indexed
    with Store(db) as store:
        build(store._db, embedder)
    queries = _write(tmp_path, {"queries": [
        {"id": "both", "q": "visual supports", "expected": ["licensed:b.pdf"]},
        {"id": "meaning", "q": "picture schedules", "expected": ["licensed:b.pdf"]}]})
    _, out, _ = _run([f"--db={db}", f"--queries={queries}", "--json",
                      "--allow-extra-sources", *ALL_MODES], capsys)
    ranks = {r["mode"]: [row["rank"] for row in r["rows"]]
             for r in json.loads(out)["results"]}
    assert ranks == {"lexical": [1, None], "semantic": [1, 1], "hybrid": [1, 1]}
    _, out, _ = _run([f"--db={db}", f"--queries={queries}",
                      "--allow-extra-sources", *ALL_MODES], capsys)
    assert "| `meaning` | **miss** | 1 | 1 |" in out


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_no_corpus_text_in_the_output_of_any_mode(indexed, embedder, capsys, extra):
    db, queries = indexed
    with Store(db) as store:
        build(store._db, embedder)
    _, out, err = _run([f"--db={db}", f"--queries={queries}", *ALL_MODES, *extra], capsys)
    assert SECRET not in out + err and "help children" not in out + err


def test_missing_vectors_stop_the_run_before_anything_is_measured(
    indexed, embedder, monkeypatch, capsys
):
    """Lexical used to run in full and then be thrown away."""
    db, queries = indexed
    calls = []
    monkeypatch.setitem(cr.MODES, "lexical", lambda *a: calls.append(a) or [])
    with pytest.raises(SystemExit):
        cr.main([f"--db={db}", f"--queries={queries}", *ALL_MODES])
    assert "no vectors yet" in capsys.readouterr().err
    assert calls == []


def test_a_missing_model_is_explained(indexed, embedder, monkeypatch, capsys):
    db, queries = indexed
    with Store(db) as store:
        build(store._db, embedder)

    def missing(self, text):
        raise EmbeddingUnavailable("the model is not downloaded")

    monkeypatch.setattr(type(embedder), "encode_query", missing)
    with pytest.raises(SystemExit):
        cr.main([f"--db={db}", f"--queries={queries}", "--mode=semantic"])
    assert "not downloaded" in capsys.readouterr().err


def _skip_file(tmp_path, *, skip_both=False):
    return _write(tmp_path, {"queries": [
        {"id": "a", "q": "chunking", "expected": ["public-demo:a.md"],
         "skip": skip_both},
        {"id": "b", "q": "anything", "expected": ["fetched:absent.pdf"],
         "skip": True, "why": "corpus not fetched"}]})


def test_a_skipped_query_does_not_need_its_source_indexed(indexed, tmp_path):
    db, _ = indexed
    assert cr.main([f"--db={db}", f"--queries={_skip_file(tmp_path)}",
                    "--allow-extra-sources"]) == 0


def test_a_skipped_querys_source_is_still_a_known_source(indexed):
    db, _ = indexed
    with Store(db) as store:
        assert cr.check_fixture(store, [
            {"id": "a", "q": "q", "expected": ["public-demo:a.md"]},
            {"id": "b", "q": "q", "expected": ["licensed:b.pdf"], "skip": True},
        ]) == []


def test_skipping_every_query_is_an_error_not_a_zero_score(indexed, tmp_path, capsys):
    db, _ = indexed
    with pytest.raises(SystemExit):
        cr.main([f"--db={db}", f"--queries={_skip_file(tmp_path, skip_both=True)}",
                 "--allow-extra-sources"])
    assert "marked skip" in capsys.readouterr().err


def test_json_output_parses_and_carries_the_summary(indexed, capsys):
    db, queries = indexed
    _, out, _ = _run([f"--db={db}", f"--queries={queries}", "--json"], capsys)
    payload = json.loads(out)
    assert payload["index"]["sources"] == 2
    assert payload["results"][0]["summary"]["queries"] == 2

"""Tests for the ingest CLI.

The file existed and was empty before 1 Jan 2027; the argument validation
below is its first content.
"""

import shutil
import sqlite3
import sys
from fnmatch import fnmatch
from pathlib import Path
from types import SimpleNamespace

import pytest

from kb_mcp import ingest
from kb_mcp.extract import Page
from kb_mcp.ingest import main as ingest_main
from kb_mcp.store import Store
from kb_mcp.vectors import VectorIndex, VectorsUnavailable


# ── CLI validation happens before the store is touched (1 Jan 2027, pass 4) ──

@pytest.mark.parametrize("flags,expect", [
    (["--target", "100"], "--overlap 150 must be"),          # overlap >= target
    (["--target", "0"], "--target must be >= 1"),
    (["--overlap", "-1"], "--overlap -1 must be"),
    (["--floor", "-1"], "--floor must be >= 0"),
    (["--floor", "900"], "must be < --target"),
    (["--minimum", "-5"], "--minimum must be >= 0"),
])
def test_bad_chunking_arguments_exit_before_any_database_is_written(
    tmp_path, capsys, flags, expect
):
    """A late ValueError left a half-built index behind.

    The first version of this guard covered only --floor and --minimum, so
    `--target 100` still reached chunk_document and died there -- after
    replace_source had deleted the first document's chunks, leaving
    {'sources': 1, 'chunks': 0}. Every value chunk_document can reject must be
    rejected by the parser first.
    """
    db = tmp_path / "kb.sqlite"
    with pytest.raises(SystemExit) as exc:
        ingest_main(["--corpus", "public-demo", "--db", str(db), *flags])
    assert exc.value.code == 2
    assert expect in capsys.readouterr().err
    assert not db.exists(), "a database was created despite invalid arguments"


# ── nothing destructive happens before the run is certain (pass 5) ───────────

def _existing_db(tmp_path):
    db = tmp_path / "kb.sqlite"
    db.write_bytes(b"an index worth keeping")
    return db


def test_rebuild_with_a_bad_argument_keeps_the_existing_index(tmp_path):
    """--rebuild used to delete the index and only then reject --floor 900."""
    db = _existing_db(tmp_path)
    with pytest.raises(SystemExit):
        ingest_main(["--corpus", "public-demo", "--db", str(db),
                     "--rebuild", "--floor", "900"])
    assert db.read_bytes() == b"an index worth keeping"


def test_rebuild_with_a_missing_directory_keeps_the_existing_index(tmp_path):
    db = _existing_db(tmp_path)
    assert ingest_main(["--corpus", "public-demo", "--db", str(db), "--rebuild",
                        "--path", str(tmp_path / "absent")]) == 1
    assert db.read_bytes() == b"an index worth keeping"


def test_rebuild_with_a_failed_fetch_keeps_the_existing_index(tmp_path, monkeypatch):
    db = _existing_db(tmp_path)

    def fail(*_args, **_kwargs):
        raise ingest.FetchError("publisher unreachable")

    monkeypatch.setattr(ingest, "fetch_corpus", fail)
    assert ingest_main(["--corpus", sorted(ingest.FETCHABLE)[0], "--db", str(db),
                        "--path", str(tmp_path), "--rebuild", "--fetch"]) == 1
    assert db.read_bytes() == b"an index worth keeping"


def test_a_bad_argument_is_rejected_before_any_download(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ingest, "fetch_corpus", lambda *a, **k: calls.append(a))
    with pytest.raises(SystemExit):
        ingest_main(["--corpus", sorted(ingest.FETCHABLE)[0],
                     "--db", str(tmp_path / "kb.sqlite"),
                     "--path", str(tmp_path), "--fetch", "--target", "0"])
    assert calls == []


def test_a_successful_rebuild_still_replaces_the_index(tmp_path):
    """The delete moved; it must still happen. Junk bytes would fail to open."""
    db = _existing_db(tmp_path)
    assert ingest_main(["--corpus", "public-demo", "--db", str(db), "--rebuild"]) == 0
    assert db.read_bytes().startswith(b"SQLite format 3")


def test_a_reported_drop_names_its_file(tmp_path, monkeypatch, capsys):
    """Page and offset alone cannot be traced in a multi-document corpus."""
    page = Page(number=28, text="28\n\n" + "word " * 159 + "tail", backend="text")
    monkeypatch.setattr(ingest, "extract", lambda _path: [page])
    assert ingest_main(["--corpus", "public-demo",
                        "--db", str(tmp_path / "kb.sqlite")]) == 0
    dropped = [line for line in capsys.readouterr().err.splitlines()
               if "dropped sub-floor" in line]
    assert dropped
    assert any("CHUNKING.md page 28 offset 0" in line for line in dropped)


# ── --rebuild swaps, it does not delete first (pass 6) ───────────────────────

def _run_rebuild(db, *extra):
    return ingest_main(["--corpus", "public-demo", "--db", str(db), "--rebuild", *extra])


def _only_the_old_index_remains(tmp_path, db):
    assert db.read_bytes() == b"an index worth keeping"
    assert [p for p in tmp_path.iterdir() if "rebuilding" in p.name] == []


@pytest.mark.parametrize("kind", ["empty-dir", "a-file"])
def test_rebuild_with_nothing_to_index_keeps_the_existing_index(tmp_path, kind):
    db = _existing_db(tmp_path)
    source = tmp_path / "source"
    source.mkdir() if kind == "empty-dir" else source.write_text("x")
    assert _run_rebuild(db, "--path", str(source)) == 1
    _only_the_old_index_remains(tmp_path, db)


def test_rebuild_with_a_corrupt_document_keeps_the_existing_index(tmp_path, monkeypatch):
    """Fails on the SECOND document, so a partial build exists to clean up."""
    db = _existing_db(tmp_path)
    real, seen = ingest.extract, []

    def extract(path):
        seen.append(path)
        if len(seen) == 2:
            raise RuntimeError("corrupt")
        return real(path)

    monkeypatch.setattr(ingest, "extract", extract)
    with pytest.raises(RuntimeError):
        _run_rebuild(db)
    _only_the_old_index_remains(tmp_path, db)


def test_rebuild_where_no_document_has_text_keeps_the_existing_index(tmp_path, monkeypatch):
    db = _existing_db(tmp_path)
    monkeypatch.setattr(ingest, "extract", lambda _path: [])
    assert _run_rebuild(db) == 1
    _only_the_old_index_remains(tmp_path, db)


# ── which documents the floor applies to (pass 6) ────────────────────────────

def _index(tmp_path, monkeypatch, pages):
    source = tmp_path / "source"
    source.mkdir()
    (source / "note.md").write_text("x")
    monkeypatch.setattr(ingest, "extract", lambda _path: pages)
    db = tmp_path / "kb.sqlite"
    assert ingest_main(["--corpus", "private", "--db", str(db),
                        "--path", str(source)]) == 0
    return Store(db)


def test_a_one_page_pdf_holding_only_a_number_is_searchable(tmp_path, monkeypatch):
    with _index(tmp_path, monkeypatch, [Page(1, "2059", "pdftotext")]) as store:
        assert len(store.search("2059")) == 1


def test_a_page_number_alone_on_one_page_of_several_is_still_dropped(tmp_path, monkeypatch):
    pages = [Page(1, "real content here", "pdftotext"), Page(2, "28", "pdftotext")]
    with _index(tmp_path, monkeypatch, pages) as store:
        assert store.stats()["chunks"] == 1
        assert store.search("28") == []


def test_a_note_opening_with_a_date_keeps_the_date(tmp_path, monkeypatch):
    note = "2027-01-01\n\n" + "word " * 159 + "tail"
    with _index(tmp_path, monkeypatch, [Page(None, note, "text")]) as store:
        assert store.search("2027")


def test_a_document_of_nothing_but_numbers_is_still_searchable(tmp_path, monkeypatch):
    pages = [Page(1, "28", "pdftotext"), Page(2, "30", "pdftotext")]
    with _index(tmp_path, monkeypatch, pages) as store:
        assert len(store.search("28")) == len(store.search("30")) == 1


def test_a_pdf_page_opening_with_a_date_keeps_the_date(tmp_path, monkeypatch):
    pages = [Page(1, "2027-01-01\n\n" + "word " * 159 + "tail", "pdftotext"),
             Page(2, "more text", "pdftotext")]
    with _index(tmp_path, monkeypatch, pages) as store:
        assert store.search("2027")


# ── whatever fails, and whenever, the old index survives (pass 7) ────────────
#
# Earlier rounds fixed these one at a time. This fails each step in turn.

def _rows(db):
    with Store(db) as store:
        return store._db.execute(
            "SELECT source_id, ordinal, chunk_id, text FROM chunks"
            " ORDER BY source_id, ordinal").fetchall()


STEPS = {
    "extract": (ingest, "extract"),
    "chunk": (ingest, "chunk_document"),
    "write-source": (Store, "replace_source"),
    "write-chunks": (Store, "_insert_chunks"),
    "swap": (ingest, "_swap_in"),
}


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("step,rebuild,nth", [
    (step, rebuild, nth) for step in STEPS for rebuild in (True, False)
    for nth in (1, 2)
    if step != "swap" or (rebuild and nth == 1)])   # --rebuild swaps, once
def test_a_failure_at_any_step_keeps_the_old_index(
    tmp_path, monkeypatch, step, rebuild, nth, error
):
    db = tmp_path / "kb.sqlite"
    command = ["--corpus", "public-demo", "--db", str(db)]
    assert ingest_main(command) == 0
    before = [tuple(r) for r in _rows(db)]
    assert before

    owner, name = STEPS[step]
    real, calls = getattr(owner, name), []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) < nth:
            return real(*args, **kwargs)
        if step == "write-chunks":          # fail with half of it written
            real(args[0], list(args[1])[:1])
        raise error("injected")

    monkeypatch.setattr(owner, name, failing)
    try:
        code = ingest_main(command + (["--rebuild"] if rebuild else []))
    except (OSError, KeyboardInterrupt):
        code = "raised"
    monkeypatch.undo()

    assert len(calls) == nth, "the failure was never reached"
    assert code != 0, "a failed run reported success"
    assert [tuple(r) for r in _rows(db)] == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kb.sqlite", "kb.sqlite.lock"]


def _killed_mid_write(tmp_path, db):
    """Leave ``db`` as a killed process would: half-written, with its journal."""
    live = tmp_path / "live.sqlite"
    conn = sqlite3.connect(live, isolation_level=None)
    conn.execute("CREATE TABLE t (x)")
    conn.executemany("INSERT INTO t VALUES (?)", [("old" * 300,)] * 3000)
    conn.execute("PRAGMA cache_size = 5")     # forces pages out before commit
    conn.execute("BEGIN")
    conn.execute("UPDATE t SET x = 'new' || x")
    shutil.copy(live, db)
    shutil.copy(f"{live}-journal", f"{db}-journal")
    conn.execute("ROLLBACK")
    conn.close()


def test_rebuild_is_not_corrupted_by_a_journal_from_a_killed_ingest(tmp_path):
    db = tmp_path / "kb.sqlite"
    _killed_mid_write(tmp_path, db)
    assert _run_rebuild(db) == 0
    with Store(db) as store:
        assert store._db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert store.stats()["sources"] == 3


def test_rebuild_refuses_while_another_process_is_writing(tmp_path, monkeypatch, capsys):
    db = tmp_path / "kb.sqlite"
    assert ingest_main(["--corpus", "public-demo", "--db", str(db)]) == 0
    before = db.read_bytes()
    monkeypatch.setattr(ingest, "BUSY_SECONDS", 0.05)
    writer = sqlite3.connect(db, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        assert _run_rebuild(db) == 1
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    assert "unchanged" in capsys.readouterr().err
    assert db.read_bytes() == before


# ── one ingest at a time (pass 8) ────────────────────────────────────────────

@pytest.mark.parametrize("first", [[], ["--rebuild"]])
@pytest.mark.parametrize("second", [[], ["--rebuild"]])
def test_a_second_ingest_is_refused_while_one_is_running(
    tmp_path, monkeypatch, capsys, first, second
):
    """Start the second from inside the first, between two documents."""
    db = tmp_path / "kb.sqlite"
    command = ["--corpus", "public-demo", "--db", str(db)]
    monkeypatch.setattr(ingest, "BUSY_SECONDS", 0.05)
    real, codes = ingest.extract, []

    def extract(path):
        if not codes:
            codes.append(None)
            codes[0] = ingest_main(command + second)
        return real(path)

    monkeypatch.setattr(ingest, "extract", extract)
    assert ingest_main(command + first) == 0
    assert codes == [1]
    assert "another ingest is using" in capsys.readouterr().err
    with Store(db) as store:
        assert store.stats()["sources"] == 3
    assert ingest_main(command + second) == 0, "the lock was not released"


@pytest.mark.parametrize("name", ["x.sqlite", "x.sqlite-journal", "x.sqlite.lock",
                                  "x.sqlite.rebuilding", "x.sqlite.rebuilding-journal"])
def test_every_file_ingest_can_leave_behind_is_gitignored(name):
    """A killed --rebuild leaves licensed text on disk; git must not see it."""
    rules = (Path(__file__).parent.parent / ".gitignore").read_text().splitlines()
    assert any(fnmatch(name, rule) for rule in rules if rule and rule[0] != "#")


# ── --embed (Phase 4, step 4) ────────────────────────────────────────────────

@pytest.fixture
def embedder(monkeypatch):
    """Stands in for the model. Records the device each one was made for."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    monkeypatch.delenv("KB_GPU", raising=False)

    class FakeEmbedder:
        devices, bad, during = [], set(), staticmethod(lambda: None)

        def __init__(self, profile):
            self.devices.append(profile.device)

        def problems(self, texts):
            return {i: "is odd" for i in self.bad}

        def count_too_long(self, texts):
            return 2

        def encode_chunks(self, texts):
            self.during()
            return np.eye(len(texts), 384, dtype=np.float32)

    monkeypatch.setattr(ingest, "Embedder", FakeEmbedder)
    return FakeEmbedder


@pytest.fixture
def indexed(tmp_path):
    db = tmp_path / "kb.sqlite"
    assert ingest_main(["--corpus", "public-demo", "--db", str(db)]) == 0
    return db


def _chunks(db):
    connection = sqlite3.connect(db)
    rows = connection.execute("SELECT * FROM chunks ORDER BY id").fetchall()
    connection.close()
    return rows


def _vector_count(db):
    connection = sqlite3.connect(db)
    try:
        return len(VectorIndex.load(connection))
    finally:
        connection.close()


def test_embed_reads_no_documents_and_changes_no_chunks(indexed, embedder, monkeypatch, capsys):
    before = _chunks(indexed)
    monkeypatch.setattr(ingest, "extract", lambda path: pytest.fail("read a document"))
    monkeypatch.setattr(ingest, "iter_documents", lambda root: pytest.fail("looked for documents"))
    capsys.readouterr()
    assert ingest_main(["--embed", "--db", str(indexed)]) == 0
    assert _chunks(indexed) == before
    assert _vector_count(indexed) == len(before)
    out = capsys.readouterr().out
    assert "device=cpu" in out
    assert f"{len(before)} chunk(s) have vectors, 0 left out, 2 longer" in out


def test_the_command_in_the_error_messages_works(indexed, embedder, monkeypatch):
    """vectors.py tells people to run this, word for word."""
    with pytest.raises(VectorsUnavailable) as caught:
        _vector_count(indexed)
    command = str(caught.value).split("python -m kb_mcp.ingest ")[1].splitlines()[0]
    monkeypatch.setattr(ingest, "DEFAULT_DB", indexed)
    assert ingest_main(command.split()) == 0
    assert _vector_count(indexed) == len(_chunks(indexed))


def test_embed_reports_what_it_left_out_without_its_text(indexed, embedder, capsys):
    embedder.bad = {1}
    chunks = _chunks(indexed)
    capsys.readouterr()
    assert ingest_main(["--embed", "--db", str(indexed)]) == 0
    printed = capsys.readouterr()
    _, chunk_id, source_id, *_, text = chunks[1]
    (line,) = [x for x in printed.err.splitlines() if "no vector" in x]
    assert chunk_id in line and source_id in line and "is odd" in line
    assert text[:20] not in printed.err + printed.out
    assert f"{len(chunks) - 1} chunk(s) have vectors, 1 left out" in printed.out


@pytest.mark.parametrize("extra", [
    ["--corpus", "public-demo"], ["--rebuild"], ["--fetch"], ["--force-fetch"],
    ["--path", "."], ["--target", "500"], ["--floor", "0"],
])
def test_embed_refuses_to_be_combined_with_indexing(indexed, embedder, capsys, extra):
    before = indexed.read_bytes()
    with pytest.raises(SystemExit) as caught:
        ingest_main(["--embed", "--db", str(indexed), *extra])
    assert caught.value.code == 2
    assert extra[0] in capsys.readouterr().err
    assert indexed.read_bytes() == before and embedder.devices == []


@pytest.mark.parametrize("arguments", [[], ["--gpu", "--corpus", "public-demo"]])
def test_neither_indexing_nor_embedding_is_an_error(tmp_path, arguments):
    db = tmp_path / "kb.sqlite"
    with pytest.raises(SystemExit):
        ingest_main([*arguments, "--db", str(db)])
    assert not db.exists()


def test_gpu_is_used_or_refused_never_replaced(indexed, embedder, monkeypatch, capsys):
    def torch(available):
        cuda = SimpleNamespace(is_available=lambda: available)
        return SimpleNamespace(cuda=cuda, __version__="0")

    before = indexed.read_bytes()
    monkeypatch.setitem(sys.modules, "torch", torch(False))
    assert ingest_main(["--embed", "--gpu", "--db", str(indexed)]) == 1
    assert "GPU requested" in capsys.readouterr().err
    assert indexed.read_bytes() == before and embedder.devices == []
    monkeypatch.setitem(sys.modules, "torch", torch(True))
    assert ingest_main(["--embed", "--gpu", "--db", str(indexed)]) == 0
    monkeypatch.setenv("KB_GPU", "1")  # without the flag, the setting decides
    assert ingest_main(["--embed", "--db", str(indexed)]) == 0
    assert embedder.devices == ["cuda", "cuda"]


def test_embed_without_an_index_creates_nothing(tmp_path, embedder, capsys):
    assert ingest_main(["--embed", "--db", str(tmp_path / "no" / "kb.sqlite")]) == 1
    assert "index a corpus first" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content", [b"", b"this is not a database, whatever it says"])
def test_embed_on_something_else_is_explained(tmp_path, embedder, capsys, content):
    db = tmp_path / "kb.sqlite"
    db.write_bytes(content)
    assert ingest_main(["--embed", "--db", str(db)]) == 1
    assert "no vectors were made" in capsys.readouterr().err
    assert db.read_bytes() == content


def test_a_failed_embed_keeps_the_previous_vectors(indexed, embedder, capsys):
    assert ingest_main(["--embed", "--db", str(indexed)]) == 0

    def fail():
        raise RuntimeError("the model broke")

    embedder.during = staticmethod(fail)
    assert ingest_main(["--embed", "--db", str(indexed)]) == 1
    assert "the model broke" in capsys.readouterr().err
    assert _vector_count(indexed) == len(_chunks(indexed))


@pytest.mark.parametrize("other", [["--corpus", "public-demo", "--rebuild"], ["--embed"]])
def test_nothing_else_may_touch_the_index_during_an_embed(
    indexed, embedder, monkeypatch, capsys, other
):
    """A --rebuild here would swap the file, and the new vectors would be lost."""
    monkeypatch.setattr(ingest, "BUSY_SECONDS", 0.05)
    codes = []

    def second():
        if not codes:
            codes.append(None)
            codes[0] = ingest_main([*other, "--db", str(indexed)])

    embedder.during = staticmethod(second)
    assert ingest_main(["--embed", "--db", str(indexed)]) == 0
    assert codes == [1]
    assert "another ingest is using" in capsys.readouterr().err
    assert _vector_count(indexed) == len(_chunks(indexed))


def test_embed_is_refused_during_an_ingest(indexed, embedder, monkeypatch, capsys):
    monkeypatch.setattr(ingest, "BUSY_SECONDS", 0.05)
    with ingest._only_ingest(indexed):
        assert ingest_main(["--embed", "--db", str(indexed)]) == 1
    assert "nothing was changed" in capsys.readouterr().err

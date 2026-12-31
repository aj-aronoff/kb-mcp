"""Tests for the fetch-at-ingest path.

These never touch the network. What needs proving here is the *policy*: that a
document whose bytes do not match the pin is refused, that nothing partial
survives a refusal, and that a gate is reported as a gate. The live fetch is
exercised by running ``--fetch`` by hand; a test suite that depends on a third
party's uptime is a test suite that fails for the wrong reasons.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import pytest

from kb_mcp.fetch import (
    FETCHABLE,
    FetchError,
    FetchSpec,
    fetch_corpus,
    fetch_source,
)
from kb_mcp.sources import CORPORA


def _spec(body: bytes, *, filename: str = "doc.pdf") -> FetchSpec:
    return FetchSpec(
        filename=filename,
        url="https://example.invalid/doc.pdf",
        sha256=hashlib.sha256(body).hexdigest(),
        size=len(body),
    )


def test_verify_accepts_matching_bytes(tmp_path: Path) -> None:
    body = b"%PDF-1.7 pinned"
    path = tmp_path / "doc.pdf"
    path.write_bytes(body)
    _spec(body).verify(path)  # must not raise


def test_verify_rejects_wrong_size(tmp_path: Path) -> None:
    body = b"%PDF-1.7 pinned"
    path = tmp_path / "doc.pdf"
    path.write_bytes(body + b"extra")
    with pytest.raises(FetchError, match="expected .* bytes"):
        _spec(body).verify(path)


def test_verify_rejects_wrong_digest_at_same_size(tmp_path: Path) -> None:
    """Size alone is not integrity: same length, different bytes, must fail."""
    body = b"%PDF-1.7 pinned"
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.7 PINNED")
    assert path.stat().st_size == len(body)
    with pytest.raises(FetchError, match="SHA-256 mismatch"):
        _spec(body).verify(path)


def test_unknown_corpus_names_what_is_fetchable(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="no fetchable documents"):
        fetch_corpus("public-demo", tmp_path)


def test_every_fetchable_corpus_exists_and_is_not_distributable() -> None:
    """A fetched document is fetched *because* it cannot be redistributed."""
    for corpus in FETCHABLE:
        assert corpus in CORPORA, f"{corpus!r} is fetchable but not a known corpus"
        assert CORPORA[corpus].distributable is False, (
            f"{corpus!r} is marked distributable; fetching exists for material "
            "this project must not redistribute"
        )


def test_every_fetchable_document_is_pinned_and_described() -> None:
    for corpus, specs in FETCHABLE.items():
        assert specs, f"{corpus!r} declares no documents"
        for spec in specs:
            assert len(spec.sha256) == 64, f"{spec.filename}: digest must be SHA-256"
            assert set(spec.sha256) <= set("0123456789abcdef")
            assert spec.size > 0, f"{spec.filename}: byte count must be pinned"
            assert spec.url.startswith("https://"), (
                f"{spec.filename}: fetch over HTTPS only"
            )
            assert spec.note.strip(), f"{spec.filename}: must say why it is fetched"


def test_fetchable_documents_have_a_source_spec_with_attribution() -> None:
    """A fetched document still carries a code-assembled citation."""
    for corpus, specs in FETCHABLE.items():
        spec_for = CORPORA[corpus].spec_for
        for fetch_spec in specs:
            source = spec_for(fetch_spec.filename)
            assert source.attribution.strip()
            assert source.licence_note.strip()
            assert source.title.strip()


def test_fetched_corpus_directory_is_gitignored() -> None:
    """The whole point: the URL ships, the document does not."""
    root = Path(__file__).resolve().parent.parent
    ignored = (root / ".gitignore").read_text(encoding="utf8")
    for corpus in FETCHABLE:
        directory = CORPORA[corpus].directory.rstrip("/")
        assert f"{directory}/" in ignored, (
            f"{directory}/ must be gitignored so fetched documents are never "
            "committed"
        )


# --- the pin must bound the download, not merely judge it afterwards --------


class _FakeResponse:
    """Minimal stand-in for urlopen's context manager."""

    def __init__(self, body: bytes, headers: dict[str, str], *, endless: bool = False):
        self._body = body
        self._pos = 0
        self._endless = endless
        self.headers = headers

    def read(self, n: int = -1) -> bytes:
        if self._endless:
            return b"\0" * (n if n and n > 0 else 1024)
        block = self._body[self._pos : self._pos + n]
        self._pos += len(block)
        return block

    # fetch_source must use read1, not read: read() loops over several recv
    # calls internally, so a slow server keeps it blocked and a deadline checked
    # between reads never fires. Raising here proves read is not on the path.
    def read1(self, n: int = -1) -> bytes:
        return self.read(n)

    def __enter__(self): return self
    def __exit__(self, *exc): return False


def _patch(monkeypatch, response):
    monkeypatch.setattr(
        "kb_mcp.fetch.urllib.request.urlopen", lambda *a, **k: response
    )


def test_endless_response_is_abandoned_and_nothing_is_kept(monkeypatch, tmp_path):
    """An unbounded body must not be written to disk while awaiting a digest."""
    spec = _spec(b"%PDF-1.7 pinned")
    _patch(monkeypatch, _FakeResponse(b"", {"Content-Type": "application/pdf"},
                                      endless=True))
    with pytest.raises(FetchError, match="ran past the pinned size"):
        fetch_source(spec, tmp_path)
    assert list(tmp_path.iterdir()) == [], "a partial download survived"


def test_content_length_disagreeing_with_the_pin_is_refused_early(monkeypatch, tmp_path):
    spec = _spec(b"%PDF-1.7 pinned")
    _patch(monkeypatch, _FakeResponse(
        b"x" * 99, {"Content-Type": "application/pdf", "Content-Length": "99"}))
    with pytest.raises(FetchError, match="Refusing before a byte is read"):
        fetch_source(spec, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_digest_mismatch_leaves_nothing_behind(monkeypatch, tmp_path):
    body = b"%PDF-1.7 pinned"
    spec = _spec(body)
    wrong = b"%PDF-1.7 PINNED"           # same length, different bytes
    _patch(monkeypatch, _FakeResponse(
        wrong, {"Content-Type": "application/pdf",
                "Content-Length": str(len(wrong))}))
    with pytest.raises(FetchError, match="SHA-256 mismatch"):
        fetch_source(spec, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_html_gate_is_reported_and_nothing_is_written(monkeypatch, tmp_path):
    spec = _spec(b"%PDF-1.7 pinned")
    _patch(monkeypatch, _FakeResponse(b"<html>challenge</html>",
                                      {"Content-Type": "text/html; charset=UTF-8"}))
    with pytest.raises(FetchError, match="does not attempt to get past one"):
        fetch_source(spec, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_matching_download_is_kept_and_verified(monkeypatch, tmp_path):
    """The guard must not delete a document that actually verifies."""
    body = b"%PDF-1.7 pinned"
    spec = _spec(body)
    _patch(monkeypatch, _FakeResponse(
        body, {"Content-Type": "application/pdf",
               "Content-Length": str(len(body))}))
    out = fetch_source(spec, tmp_path)
    assert out.read_bytes() == body
    assert [p.name for p in tmp_path.iterdir()] == [spec.filename]


class _SlowDripResponse:
    """Trickles a byte at a time, never finishing, as a stalling server would.

    Sleeps between drips so wall-clock time actually advances. Without that the
    byte cap fires first and the deadline is never reached --- both bounds work,
    but this test is about the deadline, so the cap is kept out of the way by
    pinning a size the drip could never approach.
    """

    def __init__(self, headers: dict[str, str], *, delay: float = 0.02):
        self.headers = headers
        self.reads = 0
        self._delay = delay

    def read(self, n: int = -1) -> bytes:  # pragma: no cover - must not be used
        raise AssertionError(
            "fetch_source called read(); it must call read1() so the wall-clock "
            "deadline is re-checked after every recv"
        )

    def read1(self, n: int = -1) -> bytes:
        self.reads += 1
        time.sleep(self._delay)
        return b"\0"

    def __enter__(self): return self
    def __exit__(self, *exc): return False


def test_slow_drip_hits_the_deadline_and_keeps_nothing(monkeypatch, tmp_path):
    """A server that never stops trickling must be abandoned on the deadline."""
    # A size the drip cannot approach, so the deadline is what fires, not the cap.
    spec = FetchSpec(filename="slow.pdf", url="https://example.invalid/slow.pdf",
                     sha256="0" * 64, size=10_000_000)
    response = _SlowDripResponse({"Content-Type": "application/pdf"})
    _patch(monkeypatch, response)
    monkeypatch.setattr("kb_mcp.fetch._DEADLINE", 0.25)

    with pytest.raises(FetchError, match="download deadline"):
        fetch_source(spec, tmp_path)

    assert response.reads > 1, "should have read repeatedly before giving up"
    assert list(tmp_path.iterdir()) == [], "a partial download survived"


def test_fetch_uses_read1_so_the_deadline_can_fire(monkeypatch, tmp_path):
    """Explicit guard: read() on the hot path reinstates the stall."""
    body = b"%PDF-1.7 pinned"
    spec = _spec(body)
    calls: list[str] = []

    class _Watched(_FakeResponse):
        def read(self, n: int = -1) -> bytes:
            calls.append("read")
            return super().read(n)

        def read1(self, n: int = -1) -> bytes:
            calls.append("read1")
            return _FakeResponse.read(self, n)

    _patch(monkeypatch, _Watched(
        body, {"Content-Type": "application/pdf",
               "Content-Length": str(len(body))}))
    fetch_source(spec, tmp_path)
    assert "read1" in calls
    assert "read" not in calls, "the download loop must not call read()"

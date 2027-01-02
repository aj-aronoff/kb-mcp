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

"""Fetch corpus documents from their publishers instead of shipping them.

Why this exists
---------------
Some documents may be indexed but not redistributed. For those, this repository
ships **a URL and a checksum, never the document**. Each user obtains their own
copy from the publisher's own public distribution, so nothing is reproduced by
this project at all. The downloaded file lands in a gitignored directory and is
never committed, in any form, including as extracted text or embeddings.

What this deliberately does NOT do
----------------------------------
It does not defeat an access control. If a URL is behind a login, a form, or a
bot challenge, the fetch fails and says so. A gate is an answer. Two of the
documents considered for this corpus are gated that way and are therefore either
committed under an explicit written permission or left out entirely --- see
``docs/corpus/LICENCE-ANALYSIS.md``.

Integrity
---------
Every entry pins a SHA-256 and a byte count. A mismatch **aborts and keeps
nothing**: a publisher who revises or withdraws a document should break the
build loudly rather than have this project silently index something else.

The pin also **bounds the download**, rather than only judging it afterwards. A
digest checked after the fact is no protection against the body that produced it:
an endpoint that answers with an endless stream would fill the disk long before
the hash was ever computed. So the response is read in chunks against a running
total and abandoned the moment it runs past the pinned size, a declared
``Content-Length`` that disagrees with the pin is refused before a byte is read,
and the whole transfer sits under a wall-clock deadline.

The deadline is enforced with ``read1`` rather than ``read``. ``read`` loops over
several ``recv`` calls to fill its buffer, so a server trickling bytes would keep
it blocked indefinitely while every individual socket operation stayed inside its
own timeout --- a deadline checked only between reads would never be reached.
``read1`` returns after one ``recv``, so the check runs on every drip.

The partial file is removed on every exit path that does not end in a verified
document.

**Scope.** This fetches URLs pinned in this module's own source, run by the
operator of a clone. It is not a service that takes a URL from anyone, so the
threat modelled here is a publisher's endpoint misbehaving, not an attacker
choosing the target. That is why the bound is a deadline and a byte cap rather
than a killable subprocess.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = ["FetchSpec", "FETCHABLE", "fetch_source", "fetch_corpus", "FetchError"]

_USER_AGENT = "kb-mcp/0.1 (+https://github.com/aj-aronoff/kb-mcp)"
_TIMEOUT = 30           # per socket operation; also bounds deadline overshoot
_DEADLINE = 600         # wall clock for one download, seconds
_CHUNK = 1 << 16
_SLACK = 4096           # bytes read past the pin before giving up


def _tighten_socket_timeout(response: object, remaining: float) -> None:
    """Best-effort: never block longer than the deadline has left.

    ``read1`` returns after one ``recv``, so the deadline is re-checked between
    reads; this keeps that single read from overshooting it. Reaching the socket
    means touching private attributes, so every failure here is ignored --- the
    guarantee is the bounded overshoot of ``_TIMEOUT``, and this only narrows it.
    """
    try:
        sock = response.fp.raw._sock  # type: ignore[attr-defined]
        sock.settimeout(max(1.0, min(float(_TIMEOUT), remaining)))
    except Exception:
        pass


class FetchError(RuntimeError):
    """A fetch failed, or what came back was not what was pinned."""


@dataclass(frozen=True, slots=True)
class FetchSpec:
    """One document obtainable from a publisher, pinned by digest."""

    filename: str
    url: str
    sha256: str
    size: int
    note: str = ""

    def verify(self, path: Path) -> None:
        actual_size = path.stat().st_size
        if actual_size != self.size:
            raise FetchError(
                f"{self.filename}: expected {self.size} bytes, got {actual_size}. "
                "The publisher's file has changed; refusing to index it. Check "
                "docs/corpus/LICENCE-ANALYSIS.md and update the pin deliberately."
            )
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while block := handle.read(_CHUNK):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != self.sha256:
            raise FetchError(
                f"{self.filename}: SHA-256 mismatch.\n"
                f"  expected {self.sha256}\n  actual   {actual}\n"
                "Refusing to index it. Either the publisher revised the document "
                "or the download was tampered with."
            )


#: Fetchable documents, by corpus name. Deliberately small: a document belongs
#: here only when its publisher serves it openly and no gate is bypassed.
FETCHABLE: dict[str, tuple[FetchSpec, ...]] = {
    "fetched": (
        FetchSpec(
            filename="nsp2-findings-and-conclusions-2015.pdf",
            url=(
                "https://www.nationalautismcenter.org/wp-content/uploads/"
                "2015/04/NSP2.pdf"
            ),
            sha256=(
                "da6d35fad00fc2c8a57c387df810372089d723864646f770977d90d70e7cdff5"
            ),
            size=905_414,
            note=(
                "National Autism Center, 'Findings and Conclusions: National "
                "Standards Project, Phase 2' (2015), 92 pages. Served openly by "
                "the publisher: no login, no form, no bot challenge. The report "
                "states 'No part of this publication may be reproduced without "
                "the prior written permission of the National Autism Center', "
                "which is precisely why it is fetched and never shipped --- each "
                "user obtains it from the publisher, and this project reproduces "
                "nothing."
            ),
        ),
    ),
}


def fetch_source(spec: FetchSpec, dest_dir: Path, *, force: bool = False) -> Path:
    """Download one pinned document into ``dest_dir`` and verify it.

    Returns the destination path. A file already present and verifying is left
    alone unless ``force``. Nothing partial ever survives: the download goes to a
    temporary file, is bounded by the pinned size while it streams, and is moved
    into place only once it verifies. Every other exit path removes it.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / spec.filename

    if dest.exists() and not force:
        try:
            spec.verify(dest)
        except FetchError:
            print(f"  {spec.filename}: present but failed verification, refetching",
                  file=sys.stderr)
        else:
            print(f"  {spec.filename:<46} already present, verified")
            return dest

    request = urllib.request.Request(spec.url, headers={"User-Agent": _USER_AGENT})
    started = time.monotonic()
    tmp: Path | None = None
    moved = False

    try:
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
                content_type = (response.headers.get("Content-Type") or "").lower()
                if "html" in content_type:
                    raise FetchError(
                        f"{spec.filename}: the server returned HTML, not the "
                        f"document (Content-Type: {content_type}). This usually "
                        "means a login page, a consent form, or a bot challenge "
                        "stands in front of the file. kb-mcp does not attempt to "
                        "get past one."
                    )

                declared = response.headers.get("Content-Length")
                if declared is not None:
                    try:
                        declared_size: int | None = int(declared)
                    except ValueError:
                        declared_size = None
                    if declared_size is not None and declared_size != spec.size:
                        raise FetchError(
                            f"{spec.filename}: server declares "
                            f"{declared_size:,} bytes but {spec.size:,} is pinned. "
                            "Refusing before a byte is read. The publisher's file "
                            "has changed; update the pin deliberately after "
                            "re-reading docs/corpus/LICENCE-ANALYSIS.md."
                        )

                with tempfile.NamedTemporaryFile(
                    dir=dest_dir, suffix=".part", delete=False
                ) as handle:
                    tmp = Path(handle.name)
                    limit = spec.size + _SLACK
                    total = 0
                    while True:
                        remaining = _DEADLINE - (time.monotonic() - started)
                        if remaining <= 0:
                            raise FetchError(
                                f"{spec.filename}: exceeded the {_DEADLINE}s "
                                f"download deadline after {total:,} bytes. "
                                "Abandoned."
                            )
                        _tighten_socket_timeout(response, remaining)
                        # read1, not read: read() loops over several recv calls
                        # internally, so a server trickling bytes would keep it
                        # blocked and the deadline above would never be reached.
                        # read1 returns after one recv, so the check runs often.
                        block = response.read1(_CHUNK)
                        if not block:
                            break
                        total += len(block)
                        if total > limit:
                            raise FetchError(
                                f"{spec.filename}: response ran past the pinned "
                                f"size ({spec.size:,} bytes) and was abandoned at "
                                f"{total:,}. Nothing was kept. A pinned digest "
                                "cannot protect a download it only judges "
                                "afterwards, so the size bounds the transfer "
                                "itself."
                            )
                        handle.write(block)
        except urllib.error.HTTPError as exc:
            raise FetchError(
                f"{spec.filename}: HTTP {exc.code} from {spec.url}"
            ) from exc
        except urllib.error.URLError as exc:
            raise FetchError(
                f"{spec.filename}: could not reach {spec.url} ({exc.reason})"
            ) from exc

        assert tmp is not None
        spec.verify(tmp)
        tmp.replace(dest)
        moved = True
    finally:
        if tmp is not None and not moved and tmp.exists():
            tmp.unlink()

    print(f"  {spec.filename:<46} {spec.size:>9,} bytes  digest verified")
    return dest


def fetch_corpus(corpus: str, dest_dir: Path, *, force: bool = False) -> list[Path]:
    """Fetch every pinned document for ``corpus``. Raises on the first failure."""
    specs = FETCHABLE.get(corpus, ())
    if not specs:
        raise FetchError(
            f"corpus {corpus!r} has no fetchable documents; known: "
            f"{', '.join(sorted(FETCHABLE)) or '(none)'}"
        )
    return [fetch_source(spec, dest_dir, force=force) for spec in specs]

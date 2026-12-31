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

"""Corpus definitions and attribution.

Two corpora, deliberately separated, because they have different licences:

``public-demo``
    Documents written by the repository's author. Committed, so anyone who
    clones the repo can build an index and run the server immediately.

``private``
    Third-party material that is licensed for local use but **not** for
    re-hosting. The directory is gitignored and will simply be absent for
    anyone who clones. See ``docs/LICENCE-ANALYSIS.md``.

Attribution and licence text live here, in configuration, and are copied into
the database at ingest time. The server then returns them verbatim with every
result. No model ever composes a citation — it only passes one through.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = ["CorpusSpec", "SourceSpec", "CORPORA", "corpus_root", "describe"]

PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """Per-file metadata known ahead of ingest."""

    filename: str
    title: str
    attribution: str
    licence_note: str


@dataclass(frozen=True, slots=True)
class CorpusSpec:
    """A named directory of documents sharing a distribution policy."""

    name: str
    directory: str
    description: str
    distributable: bool
    default_attribution: str
    default_licence_note: str
    sources: tuple[SourceSpec, ...] = ()

    def spec_for(self, filename: str) -> SourceSpec:
        for source in self.sources:
            if source.filename == filename:
                return source
        return SourceSpec(
            filename=filename,
            title=Path(filename).stem.replace("-", " ").replace("_", " "),
            attribution=self.default_attribution,
            licence_note=self.default_licence_note,
        )


_OWN_WORK = "Author's own work, distributed with this repository."

_TRIAD_PERMISSION = (
    'Carries an explicit permission in its own credits block: "This publication '
    "may be distributed as is or, at no cost, may be individualized as an "
    "electronic file for your production and dissemination, so that it includes "
    'your organization and its most frequent referrals." Indexed locally under '
    "that permission. Not redistributed: the permission covers the publication "
    "whole, this file is an excerpt, and the images are separately owned "
    "(Images (c)2011 Jupiterimages Corporation)."
)

_NSP_UNKNOWN = (
    "Excerpt with no permission statement in the extracted pages, so its "
    "distribution terms are UNESTABLISHED. Indexed locally for private use only; "
    "never redistributed."
)

CORPORA: dict[str, CorpusSpec] = {
    "public-demo": CorpusSpec(
        name="public-demo",
        directory="docs",
        description=(
            "This project's own documentation, written by the repository's "
            "author. It is the corpus the server ships with, so a fresh clone "
            "can build an index and answer questions about the project itself "
            "without any third-party material."
        ),
        distributable=True,
        default_attribution="Avram (A.J.) Aronoff, project documentation.",
        default_licence_note="Author's own work, distributed with this repository.",
        sources=(
            SourceSpec(
                filename="CHUNKING.md",
                title="Chunking strategy",
                attribution="Avram (A.J.) Aronoff, kb-mcp, 'Chunking strategy'.",
                licence_note=_OWN_WORK,
            ),
            SourceSpec(
                filename="LICENCE-ANALYSIS.md",
                title="Corpus licence analysis",
                attribution="Avram (A.J.) Aronoff, kb-mcp, 'Corpus licence analysis'.",
                licence_note=_OWN_WORK,
            ),
            SourceSpec(
                filename="MCP-REGISTRATION.md",
                title="Registering the server with an MCP client",
                attribution=(
                    "Avram (A.J.) Aronoff, kb-mcp, 'Registering the server with "
                    "an MCP client'."
                ),
                licence_note=_OWN_WORK,
            ),
        ),
    ),
    "private": CorpusSpec(
        name="private",
        directory="corpus/private",
        description=(
            "Third-party reference material, licensed for local indexing but not "
            "for redistribution. Gitignored; absent from any clone."
        ),
        distributable=False,
        default_attribution="Third-party publication; see licence note.",
        default_licence_note=(
            "Third-party copyright. Indexed locally only; never redistributed."
        ),
        sources=(
            SourceSpec(
                filename="triad-visual-supports-p1-3.pdf",
                title="Visual Supports Tool Kit (pages 1-3)",
                attribution=(
                    "Vanderbilt Kennedy Center TRIAD, Visual Supports Tool Kit, "
                    "pages 1-3."
                ),
                licence_note=_TRIAD_PERMISSION,
            ),
            SourceSpec(
                filename="nsp-established-treatments-p11-19.pdf",
                title="National Standards Report: Established Treatments (pages 11-19)",
                attribution=(
                    "National Autism Center, National Standards Report, "
                    "Established Treatments, pages 11-19."
                ),
                licence_note=_NSP_UNKNOWN,
            ),
        ),
    ),
}


def corpus_root(name: str, base: Path | None = None) -> Path:
    """Absolute directory for a corpus name."""
    try:
        spec = CORPORA[name]
    except KeyError:
        raise KeyError(
            f"unknown corpus {name!r}; known: {', '.join(sorted(CORPORA))}"
        ) from None
    return (base or PACKAGE_ROOT) / spec.directory


def describe() -> list[dict]:
    """Corpus metadata, safe to return to a client: no document content."""
    return [
        {
            "corpus": spec.name,
            "description": spec.description,
            "distributable": spec.distributable,
            "licence_note": spec.default_licence_note,
        }
        for spec in CORPORA.values()
    ]

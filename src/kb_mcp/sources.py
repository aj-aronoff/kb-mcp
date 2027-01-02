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
    anyone who clones. See ``docs/corpus/LICENCE-ANALYSIS.md``.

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

_VKC_2025_PERMISSION = (
    'Carries an explicit permission in its own credits block: "This publication '
    'may be distributed in its original form at no cost." Distributed with this '
    "repository under that permission, byte-identical to the publisher's own "
    "file (4 pages, SHA-256 26a3d1eb...). Retrieved 31 Dec 2026 from "
    "https://vkc.vumc.org/assets/files/resources/visualsupports.pdf. A full-text "
    "sweep found no reproduction prohibition and no third-party image credit. "
    "NOTE: the permission is conditioned on ORIGINAL FORM, so the PDF ships "
    "unaltered and no extracted text, chunk or index derived from it is ever "
    "committed. See docs/corpus/LICENCE-ANALYSIS.md."
)

_TRIAD_2011_PERMISSION = (
    'Carries an explicit permission, printed twice (pages 2 and 5): "This '
    "publication may be distributed as is or, at no cost, may be individualized "
    "as an electronic file for your production and dissemination, so that it "
    'includes your organization and its most frequent referrals." Distributed '
    "with this repository under that permission as the COMPLETE five-page "
    "publication (SHA-256 e29a1574...), because \'as is\' means the whole, "
    "unaltered work. A full-text sweep found no reproduction prohibition. The "
    "images remain in the publication and are separately owned "
    "(Images (c)2011 Jupiterimages Corporation); they are never extracted as "
    "separate assets. Superseded by the 2025 Vanderbilt Kennedy Center edition."
)

_NSP2_FETCHED = (
    "FETCHED, NEVER SHIPPED. This repository contains only a URL and a SHA-256 "
    "for this document; the copy on disk was obtained by the user from the "
    "publisher's own public distribution at "
    "www.nationalautismcenter.org/wp-content/uploads/2015/04/NSP2.pdf. The report "
    "states: 'All rights reserved. No part of this publication may be reproduced "
    "without the prior written permission of the National Autism Center.' That is "
    "exactly why it is fetched rather than committed -- this project reproduces "
    "nothing, and each user's copy comes from the rights holder. Indexed locally "
    "only; never committed as PDF, text, chunks or embeddings. "
    "See docs/corpus/LICENCE-ANALYSIS.md."
)

CORPORA: dict[str, CorpusSpec] = {
    "public-demo": CorpusSpec(
        name="public-demo",
        # docs/corpus/, NOT docs/. Changed 1 Jan 2027: rooted at docs/ this
        # corpus swallowed the project's own working notes -- design docs,
        # improvement logs, retrieval results -- turning a benchmark into one
        # that grades itself on its own notes. The boundary is structural on
        # purpose: keep working documents in docs/ and corpus documents here,
        # so a new note cannot leak in by being forgotten about.
        # See CLAUDE.md section 1.
        directory="docs/corpus",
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
    "licensed": CorpusSpec(
        name="licensed",
        directory="corpus/licensed",
        description=(
            "Third-party publications that carry an explicit written permission "
            "to distribute, quoted in each licence note. They ship with this "
            "repository unaltered, so a fresh clone can build an index over real "
            "clinical reference material. Nothing derived from them is committed."
        ),
        distributable=True,
        default_attribution="Third-party publication; see licence note.",
        default_licence_note=(
            "Third-party copyright, distributed under an explicit written "
            "permission quoted in docs/corpus/LICENCE-ANALYSIS.md."
        ),
        sources=(
            SourceSpec(
                filename="visual-supports-vkc-2025.pdf",
                title="Visual Supports and Autism Spectrum Disorders (2025)",
                attribution=(
                    "Vanderbilt Kennedy Center, 'Visual Supports', 2025. Written "
                    "by Whitney Loring, Psy.D. and Mary Hamilton, M.Ed., BCBA; "
                    "Vanderbilt Autism Treatment Network Site. A product of the "
                    "Autism Speaks Autism Treatment Network, supported in part by "
                    "Grant no. T73MC00050 from MCHB, HRSA, HHS."
                ),
                licence_note=_VKC_2025_PERMISSION,
            ),
            SourceSpec(
                filename="visual-supports-tool-kit-2011.pdf",
                title="Visual Supports Tool Kit (complete, 2011)",
                attribution=(
                    "Autism Speaks / Vanderbilt Kennedy Center TRIAD, 'Visual "
                    "Supports Tool Kit', 2011. Written by Whitney Loring, Psy.D. "
                    "and Mary Hamilton, M.Ed., BCBA. Autism Treatment Network, a "
                    "funded program of Autism Speaks, supported by cooperative "
                    "agreement UA3 MC 11054 through HHS. "
                    "Images (c)2011 Jupiterimages Corporation."
                ),
                licence_note=_TRIAD_2011_PERMISSION,
            ),
        ),
    ),
    "fetched": CorpusSpec(
        name="fetched",
        directory="corpus/fetched",
        description=(
            "Documents obtained from their publishers at ingest time rather than "
            "shipped. The repository carries a URL and a pinned SHA-256 for each; "
            "the files themselves are gitignored and absent from any clone. This "
            "is how a document that may be read but not redistributed is indexed "
            "without this project reproducing it. Run: "
            "python -m kb_mcp.ingest --corpus fetched --fetch"
        ),
        distributable=False,
        default_attribution="Third-party publication; see licence note.",
        default_licence_note=(
            "Third-party copyright. Fetched from the publisher, indexed locally "
            "only, never redistributed."
        ),
        sources=(
            SourceSpec(
                filename="nsp2-findings-and-conclusions-2015.pdf",
                title=(
                    "Findings and Conclusions: National Standards Project, "
                    "Phase 2 (2015)"
                ),
                attribution=(
                    "National Autism Center. (2015). Findings and conclusions: "
                    "National standards project, phase 2. Randolph, MA: Author. "
                    "[This is the citation the publication itself prescribes: "
                    "'For general reference to this publication, or for any use "
                    "of its content or data, use this citation'.] A Center of "
                    "May Institute."
                ),
                licence_note=_NSP2_FETCHED,
            ),
        ),
    ),
    "private": CorpusSpec(
        name="private",
        directory="corpus/private",
        description=(
            "Your own locally-held material. SHIPS EMPTY and is gitignored: this "
            "repository indexes nothing here by default. It exists so a clone can "
            "index third-party documents it holds lawfully without those "
            "documents, or anything derived from them, ever being committed. "
            "Every document this project itself indexes carries either an "
            "explicit written permission (corpus 'licensed') or is fetched from "
            "its publisher (corpus 'fetched'); nothing is indexed on the strength "
            "of merely having a copy. See docs/corpus/LICENCE-ANALYSIS.md."
        ),
        distributable=False,
        default_attribution="Third-party publication; see licence note.",
        default_licence_note=(
            "Third-party copyright, held locally by the operator of this clone. "
            "Indexed locally only; never redistributed, in any form."
        ),
        sources=(),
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

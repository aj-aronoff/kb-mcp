# Corpus licence analysis

The two third-party documents in this index were examined before anything was
built, and the finding is recorded here rather than assumed. The conclusion is
not "it is probably fine" — it is a specific permission, quoted, with specific
limits, plus one document whose terms could not be established at all.

Read 20 December 2026 from the PDFs themselves. An earlier reading on
9 November 2026, during the hackathon project this corpus comes from, reached the
same conclusion independently.

## Document 1 — TRIAD, *Visual Supports Tool Kit* (pages 1–3)

Vanderbilt Kennedy Center TRIAD. The toolkit's credits block, printed twice,
states:

> This publication may be distributed as is or, at no cost, may be
> individualized as an electronic file for your production and dissemination,
> so that it includes your organization and its most frequent referrals.

The hackathon project verified that this exact file extracts byte-identically to
pages 1–3 of the published toolkit, so the permission above is the licence on
the actual bytes being indexed, not on a different edition.

**Local indexing is permitted several times over.** Building a private index on
one machine is not distribution at all; the permission grants distribution
anyway.

**Three limits, and they are why the corpus is still not committed:**

1. The permission covers the publication **whole**. This file is pages 1–3 of 5,
   so it is already an excerpt, and redistributing an excerpt is not what was
   permitted.
2. The individualizing contemplated is **swapping in a referral list** — adding
   your organization's contact details to a document that stays recognisably the
   publication. Absorbing the content into a software product is a different
   act, and this permission does not reach it.
3. The **images are separately owned**: "Images ©2011 Jupiterimages
   Corporation." A permission granted by TRIAD cannot grant rights TRIAD does
   not hold.

## Document 2 — National Autism Center, *National Standards Report* (pages 11–19)

The *Established Treatments* section. This excerpt carries **no permission
statement**: it is a middle excerpt, so it has no front matter and no credits
block.

**Terms unestablished.** Not "permissive" and not "restrictive" — unknown. It is
treated as the stricter case: indexed locally, never redistributed. Fair use of
a nine-page excerpt for private research is a reasonable position, but it is a
defence rather than a permission, and it is not relied on for anything beyond
local indexing.

## The rules this repository follows

1. **Indexing both documents locally is permitted.** Build and query freely on
   one machine.
2. **The corpus, the extracted text and the built index are never committed,
   published or re-hosted.** `corpus/private/`, `data/` and `*.sqlite` are in
   `.gitignore`, which was committed *before* any corpus file was copied in — so
   there is no commit in this repository's history in which a corpus file was
   ever stageable.
3. **Passages are never printed into committed files or into chat.** `ingest.py`
   prints counts and filenames; `list_sources` returns metadata with no text.
   Retrieved passages go to the MCP client at runtime and nowhere else.
4. **Every result carries an attribution string assembled in code**, read from
   the `sources` table — never composed by a model. The `licence_note` travels
   with it, so a client is always told the terms it is operating under. The
   `kb://licence` resource serves this document for the same reason.
5. **The shipped corpus is the author's own.** `public-demo` points at this
   `docs/` directory, so a fresh clone can build an index and query it
   immediately without any third-party material present. That is what makes this
   repository runnable by someone who is not A.J. Aronoff.

## Why this file exists

A knowledge-base project is a copyright question wearing an engineering costume.
Chunking someone else's publication into a retrieval system is exactly the act
that licences are written about, and "I only used it locally" is a claim that
has to be *true by construction* rather than asserted afterwards. The `.gitignore`
ordering, the counts-only ingest output, and the licence note stored beside every
chunk are that construction.

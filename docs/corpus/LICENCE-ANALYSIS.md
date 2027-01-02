# Corpus licence analysis

Every document this server indexes is listed here with its licence position stated and its
permission or prohibition **quoted from the document itself**, not summarised and not assumed.

**Three documents are ingestible.** Each is here because permission was given in writing, or because
its publisher serves it openly and the file is fetched rather than shipped. **No document is indexed
on the strength of merely having a copy.**

| # | Document | Disposition | Authority, quoted |
|---|---|---|---|
| 1 | Vanderbilt Kennedy Center, *Visual Supports* (2025) — 4 pp. | **Committed** to `corpus/licensed/`, unaltered | "This publication may be distributed **in its original form** at no cost" |
| 2 | Autism Speaks / TRIAD, *Visual Supports Tool Kit* (2011) — 5 pp. | **Committed** to `corpus/licensed/`, complete | "This publication may be distributed **as is** or, at no cost, may be individualized…" |
| 3 | National Autism Center, *Findings and Conclusions: National Standards Project, Phase 2* (2015) — 92 pp. | **Fetched** at ingest into gitignored `corpus/fetched/`; **only a URL and a SHA-256 are committed** | "All rights reserved. **No part of this publication may be reproduced** without the prior written permission…" — which is why it is fetched, never shipped |

A fourth document was indexed during development and has been **withdrawn**; the record of why is
kept below, because a corpus's exclusions are part of its provenance.

| Corpus | Contents | Committed? |
|---|---|---|
| `licensed` | Documents 1 and 2 | **Yes**, the PDFs unaltered |
| `fetched` | Document 3 | **No** — URL and digest only |
| `public-demo` | This project's own documentation | **Yes**, author's own work |
| `private` | **Ships empty.** For a clone's own lawfully-held material | **No** |

---

## Document 1 — Vanderbilt Kennedy Center, *Visual Supports* (2025)

**File:** `corpus/licensed/visual-supports-vkc-2025.pdf`
**4 pages · 359,965 bytes · SHA-256 begins `26a3d1ebccd3d642`**
**Retrieved** 31 December 2026 from `https://vkc.vumc.org/assets/files/resources/visualsupports.pdf`
— served directly as `application/pdf`, HTTP 200, no authentication, no form, no bot challenge.
**PDF metadata:** Title *Visual Supports*; Author *Vanderbilt Kennedy Center*; Adobe InDesign 20.1;
created 21 February 2025.

### The permission, quoted

> **"This publication may be distributed in its original form at no cost. View more printable
> resources online at vkc.vumc.org."**

### Reading the permission clause word by word

The sentence is short and every clause does work:

| Clause | What it does |
|---|---|
| **"may be distributed"** | An **affirmative grant**, not silence and not a reservation. This is the whole basis for committing the file |
| **"in its original form"** | **The condition, and the one that governs this repository's design.** Unaltered means unaltered: the PDF ships byte-identical to the publisher's file, and no extracted text, chunk, index or embedding derived from it is ever committed |
| **"at no cost"** | It may not be sold. `kb-mcp` is AGPL-3.0 and free, so this is satisfied — but it would bar bundling the document into a paid product |

**Note the asymmetry with the 2011 edition, which runs the other way to what you would expect.**
The 2011 toolkit permits distribution "as is" **or** individualization "as an electronic file for
your production and dissemination". The 2025 edition permits **original form only** — so the newer
publication carries the **narrower** permission. Neither permission extends to redistributing the
text in a restructured form; the 2011 "individualized" branch contemplates adding an organization's
own referral details, not decomposing the work into retrieval passages.

**What the clause does not reach:** reading. Extracting text locally in order to chunk, embed and
search a lawfully held copy is not distribution, and no clause here speaks to it.

### Attribution, as the publication states it

Written by Whitney Loring, Psy.D. and Mary Hamilton, M.Ed., BCBA (TRIAD Educational and Behavioral
Consultant); supported through Beth Malow, M.D., M.S., Professor of Neurology, Principal
Investigator, and Zachary Warren, Ph.D., Professor of Pediatrics, Co-Principal Investigator,
Vanderbilt Autism Treatment Network Site. Edited and designed by the Communications staff of the
Vanderbilt Kennedy Center for Excellence in Developmental Disabilities, with review and suggestions
by faculty of TRIAD and by Autism Tennessee. A product of the Autism Speaks Autism Treatment
Network, made possible in part by **Grant no. T73MC00050** from the Maternal and Child Health
Bureau (MCHB), Health Resources and Services Administration (HRSA), Department of Health and Human
Services (HHS). Its contents are solely the responsibility of the authors and do not necessarily
represent the official views of MCHB, HRSA or HHS.

### Prohibition sweep

Searched for `no part of this`, `may not be reproduced`, `prior written permission`,
`all rights reserved`, and third-party image credits. **Zero matches on all five.** The affirmative
permission is unqualified by anything in the publication, and unlike the 2011 edition it carries
**no third-party image copyright**.

### Why this is the primary corpus document

It is the **2025 revision of the same work** as Document 2 — same authors, same institutional
backing, updated language. It is current, it is unencumbered by third-party images, and it is the
only one of the three that a program can fetch. It is therefore the document a reader should
reach for first.

---

## Document 2 — Autism Speaks / TRIAD, *Visual Supports Tool Kit* (2011)

**File:** `corpus/licensed/visual-supports-tool-kit-2011.pdf`
**5 pages · 1,117,934 bytes · SHA-256 begins `e29a1574d00dff67`**
**Source:** `https://www.autismspeaks.org/sites/default/files/2018-08/Visual Supports Tool Kit.pdf`
**PDF metadata:** QuarkXPress 9.1; created 28 November 2011.

### The permission, quoted (printed twice — pages 2 and 5)

> **"This publication may be distributed as is or, at no cost, may be individualized as an
> electronic file for your production and dissemination, so that it includes your organization and
> its most frequent referrals."**

### Attribution, as the publication states it

Written by Whitney Loring, Psy.D., TRIAD Postdoctoral Fellow, and Mary Hamilton, M.Ed., BCBA, TRIAD
Educational and Behavioral Consultant; supported through Beth Malow, M.D., M.S., Professor of
Neurology, Principal Investigator, and Zachary Warren, Ph.D., Assistant Professor of Pediatrics,
Co-Principal Investigator, Vanderbilt Autism Treatment Network Site. A funded program of Autism
Speaks, supported by **cooperative agreement UA3 MC 11054** through the U.S. Department of Health
and Human Services. **Images ©2011 Jupiterimages Corporation.**

### Prohibition sweep

Searched the full five pages for `no part of this`, `may not be reproduced`, `prior written
permission` and `all rights reserved`. **Zero matches.** The single rights statement in the entire
publication is the Jupiterimages image credit.

### The condition that governs how it ships: *as is*

"Distributed **as is**" means **the complete, unaltered publication**. This has two consequences,
and both are honoured here:

1. **The repository ships all five pages**, byte-identical to the publisher's own file. An earlier
   version of this corpus held a three-page excerpt produced with `pypdf`; **an excerpt is not "as
   is", so it had no licence cover and has been retired** (moved to the gitignored
   `corpus/private/retired/`, not ingested).
2. **The images stay in the publication.** Distributing the intact PDF keeps the Jupiterimages
   images in exactly the context the publisher distributed them. Extracting them as separate assets
   would not be "as is" and is not done.

### A note on fetching it

The URL above serves a PDF to a browser but **not to a program**: Imperva Incapsula bot protection
returns a ~950-byte JavaScript challenge page (`content-type: text/html`, `x-iinfo` header,
`NOINDEX, NOFOLLOW`) to any client that cannot execute the challenge. **This repository does not
attempt to defeat that**, which is why the file is committed rather than fetched. Document 1 has no
such protection, so a fetch-at-ingest path is viable for it if one is ever wanted.

---

## Withdrawn — National Autism Center, *National Standards Report* (2009, Phase 1)

**Removed from the corpus on 31 December 2026 and no longer indexed.** A nine-page excerpt of this
report (Phase 1, 2009; 174 pages) was indexed during development. It has been withdrawn and moved out
of the corpus tree to a gitignored `retired/` directory.

**Why it was withdrawn: no permission was ever given.** Its front matter carries
`Copyright © 2009 National Autism Center` — **and nothing else.** No reproduction clause, and no
permission clause either. **A bare copyright notice is not a grant.** Copyright reserves all rights
by operation of law whether or not the words are printed, so silence is not permission. Holding a
lawful copy made local indexing defensible, but it never made the document *licensed*, and this
corpus now admits only documents that are.

**A correction belongs on the record.** An earlier revision of this file stated that *"the front
matter of the National Standards Report states that no part of the publication may be reproduced
without the prior written permission of the National Autism Center."* **That was wrong.** That
language belongs to the **2015 Phase 2** report — Document 3 above — not to the 2009 Phase 1 report.
The two were conflated from a secondary summary and the error stood until both documents were read
directly.

**Provenance, for completeness.** Matched by content against a full copy of the 2009 report: the
excerpt begins at **PDF page 56**. The `p11-19` in its filename was the report's printed body
pagination, not its PDF pages — the report carries roman-numeral front matter, so the two run apart.
No authorised public copy of Phase 1 was found; the publisher's own page links none, and the
third-party copies on school-district, university and advocacy servers are of unverifiable
authorisation and were not used.

**Why this entry is kept rather than deleted.** What a corpus leaves out, and on what reasoning, is
as much a part of its provenance as what it admits.

---

## Document 3 — National Autism Center, *Findings and Conclusions: National Standards Project, Phase 2* (2015)

**Not in this repository.** `corpus/fetched/nsp2-findings-and-conclusions-2015.pdf` is **gitignored**
and absent from any clone. What is committed is a **URL and a SHA-256**, in `src/kb_mcp/fetch.py`.

```
python -m kb_mcp.ingest --corpus fetched --fetch
```

**92 pages · 905,414 bytes · SHA-256 `da6d35fa…cdff5`**
**Served openly by the publisher** at
`https://www.nationalautismcenter.org/wp-content/uploads/2015/04/NSP2.pdf` — HTTP 200,
`application/pdf`, **no login, no form, no bot challenge** (verified 31 December 2026).
Adobe InDesign CC 2014; created 16 April 2015.

### The prohibition, quoted

> **"All rights reserved."**
> **"No part of this publication may be reproduced without the prior written permission of the
> National Autism Center."**

### Why a prohibited document can still be indexed — and why fetching is the honest way to do it

**This project never reproduces it.** The repository ships a URL and a checksum. Each user obtains
their own copy from the **rights holder's own public distribution**, which is the publisher
exercising its own right to publish, not this project copying anything. Nothing is committed: not
the PDF, not extracted text, not chunks, not embeddings. Indexing the resulting local copy is
reading, and reading is not reproduction.

This is the one document in the corpus where the fetch-at-ingest design is actually *necessary*
rather than merely available. Documents 1 and 2 carry written permission, so they can simply ship. The
withdrawn 2009 report had no publisher-served copy to fetch and no permission either, which is why
it is gone. Only here do the two conditions coincide: **a document that may not be redistributed,
served openly by the people who own it.**

### Attribution is the publisher's own prescribed citation

The publication states: *"For general reference to this publication, or for any use of its content
or data, use this citation."* That citation is what the `sources` table carries, assembled in code
and never composed by a model:

> National Autism Center. (2015). *Findings and conclusions: National standards project, phase 2.*
> Randolph, MA: Author.

### What the fetcher refuses to do

- **It does not defeat an access control.** If a URL returns HTML, the fetch fails with the reason —
  a login page, a consent form or a bot challenge — and stops. Tested against the Autism Speaks URL
  for Document 2, which is behind Imperva Incapsula: the fetcher reports the gate and does not try
  to pass it.
- **It does not accept bytes that are not the pinned bytes.** Size and SHA-256 are both checked; a
  mismatch aborts and **keeps nothing** (the download goes to a temporary file and is moved into
  place only after it verifies). A publisher who revises or withdraws the document breaks the build
  loudly rather than having this project silently index something else.
- **It does not re-host.** Unauthorised third-party mirrors of either report are not used, however
  reachable they are.

---

## Extracting the text for retrieval

Two questions get confused, and this project keeps them apart.

**The licences above govern *distribution*. They say nothing about *reading*.** Extracting text from
a lawfully held PDF in order to chunk, embed and search it is reading — it is what the file is for.
Nothing in any of the three documents restricts it, and nothing in this repository's rules does
either. The private document is indexed locally today for exactly that reason.

**So the two licensed PDFs ship unaltered, and the pipeline reads them in place:**

```
corpus/licensed/*.pdf        ← committed, byte-identical to the publisher's file
      │
      │  pdftotext -layout   ← reads the PDF; writes no text file to disk
      ▼
  chunking.py                ← paragraph-aware, deterministic chunk ids
      │
      ▼
  store.py → data/kb.sqlite  ← gitignored: chunks, FTS5 index, embeddings
      │
      ▼
  server.py                  ← serves passages to an MCP client at runtime only
```

The extractable text supports retrieval without difficulty — Document 1 yields **11,827 characters
across four pages** (2,102 / 3,346 / 3,239 / 3,140), evenly enough distributed that paragraph-aware
chunking produces useful passages on every page.

**What is committed and what is not:**

| Artefact | Committed? | Why |
|---|---|---|
| The two licensed PDFs, unaltered | **Yes** | Each licence permits distribution of the publication as it stands |
| Extracted text files | **No** | Extracted text is not the publication "as is", and strips the images from their context |
| `data/kb.sqlite` — chunks, index, embeddings | **No** | `chunks.text` holds the passages verbatim; embeddings are not a safe container either, since vectors are partially invertible back to text |
| Document 3's PDF, or anything derived from it | **No** | Only its URL and SHA-256 are committed; `corpus/fetched/` is gitignored |

`.gitignore` enforces this: `corpus/private/`, `data/`, `*.sqlite`, `*.extracted.txt`.

---

## The rules this repository follows

1. **Indexing a lawfully held document locally is permitted.** Build and run freely.
2. **Only the two licensed PDFs are committed, and only whole.** No excerpts, no extracted text, no
   index, no embeddings, and nothing derived from the fetched document.
3. **No passage from any corpus document is printed into chat, into a commit, or into any file in
   this repository.** Search results go to the MCP client at runtime and nowhere else.
4. **Every search result carries an attribution line assembled in code**, from the `attribution` and
   `licence_note` columns of the `sources` table — never composed by a model.
5. **No access control is circumvented to obtain a corpus document.** A form gate or a bot challenge
   is an answer, and the answer is taken.
6. **A document that may be read but not redistributed is fetched, not shipped** — the repository
   carries its URL and a pinned digest, and the user obtains the file from its publisher.

---

## Why this file exists

A retrieval system is only as defensible as its corpus. Most RAG demonstrations never say where
their documents came from or what may be done with them. This one states the position for each
document, quotes the governing sentence, records the SHA-256 and the retrieval date, and says
plainly which document is excluded and why.

**The reasoning is auditable rather than asserted.** Every claim above can be checked against the
PDFs in `corpus/licensed/` and against the publishers' own pages.

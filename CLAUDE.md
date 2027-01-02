# kb-mcp — an MCP knowledge-base server

**This file loads every session in this folder.** It holds standing decisions that are costly to
rediscover. For procedures and detailed state, read the files in the pointer table.

This folder is a git repository, so a diff-based review works here.

---

## Standing Decisions & Hard Rules

### 1. Always start from clean data (added 1 Jan 2027)

**Never measure, benchmark, baseline or fine-tune against data you already know is wrong.** Fix the
data first, then measure. A caveat does not repair a number — it tells the reader the number is
wrong while still inviting them to use it.

**Applies to:** retrieval baselines, the query set, the chunk index, evaluation sets, and any figure
quoted outside this repository.

**What this rule cost, and why it is a rule (1 Jan 2027).** A lexical baseline had already been
measured — 13/15, hit@1 0.600, MRR 0.694 — when two data defects surfaced. The demo corpus was rooted
at `docs/` and one ingest away from swallowing the project's own design notes as corpus sources; and
two chunks were 2-character page numbers, which become unit vectors competing on cosine. Neither
broke anything. **The baseline was discarded and re-measured anyway.**

**The re-measured ranks were identical, per query.** Do not read that as the rule being pointless —
it is the expected result, and the distinction is the rule's whole substance. The contamination had
*not happened yet*, so what the fix bought is that it now **cannot**; and a 2-character chunk is
noise to bm25, only becoming a problem as a vector. **An unchanged number and a trustworthy number
are two different facts.** Full reasoning: `docs/RETRIEVAL-COMPARISON.md`.

**The corollaries, each earned:**

- **Verify the corpus before trusting the harness.** "Measure first" has a prerequisite: know what is
  in your index. `check_fixture()` **raises** both when a query expects a source the index lacks and
  when the index holds sources no query expects (`--allow-extra-sources` downgrades that
  to a warning). Run it before quoting any figure.
- **Prefer a structural boundary to a remembered one.** `public-demo` reads `docs/corpus/`, not
  `docs/`, so a working note physically cannot leak in. Do not "simplify" it back.
- **A narrow fix that is auditable beats a thorough one that is not.** Sub-floor chunks are dropped
  at emit time, which leaves **every other chunk id byte-identical**. Header-stripping in
  `extract.py` would be more thorough and is deliberately *not* done — it needs heuristics and
  shifts every offset on the page. It is logged in `docs/CODE-IMPROVEMENTS.md`, not forgotten.
- **When data changes, say the old numbers are not comparable.** Do not quietly carry a figure across
  a re-index.

### 2. Runts are merged at the tail and DROPPED at the head — do not "fix" this into a merge

`chunking.py` merges a sub-`minimum` **trailing** chunk backward. **Mirroring that forward is
unreliable, which is the whole argument for `DEFAULT_FLOOR`.**

**Corrected 1 Jan 2027, same day, by a code review.** An earlier version of this section said the
merge "cannot be mirrored" and cited 804-vs-800 as proof. **That was wrong** — 804 was an artifact of
the fixture's 5-character words. Measured on `"28"` plus one long paragraph:

| successor built from | merged span | forward merge |
|---|---|---|
| 5-char words (real corpus) | 803 vs target 800 | refused |
| 9-char words | 796 vs target 800 | **succeeds** |

So a mirrored merge would repair some runts and **silently miss others**, which is worse than not
having it. `DEFAULT_FLOOR` (25 chars) **drops** the runt instead; `DEFAULT_MIN` (120) is irrelevant
and tuning it changes nothing.

**The invariant is three conditions, ALL required before anything is dropped:**

1. **sub-floor** — shorter than `floor` (25), measured on the **stripped** text
2. **shaped like a page number** (`_FOLIO`) — one to three digits, bare or decorated on both
   sides. `12 / 340` is kept: it looks like a date or a fraction
3. **the FIRST span of the call** — where every real case was

Condition 2 was "contains no letter" until the seventh pass, which found it deleting `2027-01-01`
and `2059`. **Four digits are kept on purpose:** a year or an MQ reason code is likelier than a page
past 999. Condition 3 exists because an interior number at `overlap=0` was deleted and covered by
nothing. A bare trailing number can reach the index at `overlap=0` only, and is kept deliberately.
Measured on the three PDFs: only the folios on pages 28 and 30 of the NSP2 report are dropped.

Keep it that simple. **Three cleverer versions were all wrong**, and each was found by reading the
diff, never by the test suite, which stayed green throughout.

**What the clever versions cost, measured 1 Jan 2027.** The first tried "drop a sub-floor chunk if it
leads, or if `overlap` covers it", on the reasoning that the loss is "one character of a page
number". **Both halves were false**, because step 3 clamps a successor's start to
`previous_start + 1` and then snaps it to a word boundary:

- `"Recovery Point Objective"` before a long paragraph lost the whole word **`Recovery`**.
- A long paragraph before a short `"Appendix B"` heading deleted **`Appendix`** outright, at the
  shipped defaults. So `overlap > 0` does **not** prove coverage.

**And it was live, not hypothetical:** of six chunks dropped from the real corpus, **four were
alphabetic headings** of one or two words. Only the two all-digit folios should ever have gone.

**Never leave a document with no chunks.** If dropping page numbers would empty a document, ingest
drops nothing from it. The guard is for the *document*, not each page: applied per page it kept the
very folios the floor exists to remove, silently.

A roman-numeral folio (`iv.`) survives, deliberately: a little noise is bounded, a lost heading is not.

**`DEFAULT_FLOOR = 25` is a judgement, not a measurement — do not "retune" it from the data.**
Measured over all 98 pages of the three PDFs in `corpus/`, **every floor from 3 to 121 drops exactly
the same two 2-character folios**. The constant discriminates nothing on this corpus; there is no
margin to tune. Two earlier versions of its comment quoted a margin anyway — first from raw instead
of stripped length, then from a folio-vs-*heading* boundary no longer in the rule.
`tests/test_chunking.py` pins the sweep so a third attempt cannot pass quietly.

**Validation, all of it ahead of the store.** `0 <= floor < target` (an unvalidated floor above
`target` once *kept* every chunk, the opposite of its name), and since the fourth pass `target`,
`overlap` and `minimum` too: `ingest --target 100` used to die inside `chunk_document` **after**
`replace_source` had deleted the first document's chunks, leaving `{'sources': 1, 'chunks': 0}`.
**Nothing `chunk_document` can reject may reach it from the CLI.** The check also runs before
`--fetch` and `--rebuild`.

**`--rebuild` never deletes first.** It builds `<db>.rebuilding` and swaps it in only on success.
Two earlier versions deleted up front and lost a good index to a bad flag, an empty folder or one
corrupt PDF. One ingest at a time: the whole run holds `<db>.lock`. It still replaces **every** corpus in the database, not just the one named.

**Ingest applies the floor to paginated text only** (`floor=0` when `page.number is None`): a note
opening with `2027-01-01` lost its date.

### 3. Licence & corpus rules — non-negotiable

- **Never commit or publish** the corpus, extracted text, or the built index. `data/` is gitignored.
- **Never print a TRIAD or NSP passage** into chat or into a committed file. Output is **counts,
  scores and chunk ids only** — enforced by `test_no_corpus_text_in_output` and by
  `REPORTABLE_FIELDS` in `tools/compare_retrieval.py`, which is a **whitelist, not a blacklist**.
- Every search result carries an **attribution line assembled in code** (`Store._hit()`), never one
  the model writes.
- Licence: **AGPL-3.0**. Reasoning: `docs/corpus/LICENCE-ANALYSIS.md`.
- A rebuild needs **no network** — all three source PDFs are on disk under `corpus/`.

### 4. Device: CPU by default, GPU behind a flag

- **`torch` is CPU-only on purpose** (`2.16.0+cpu`). There **is** an RTX 4070 Laptop GPU on this
  machine. **Do not "fix" the CPU-only install by reading it as a mistake** — see `../CLAUDE.md` §6.
- **`max_seq_length` (256) is a MODEL fact, not a device fact.** Architecture ceiling is 512. A GPU
  changes **batch size and precision**, nothing else.
- `--gpu` must **raise, never downgrade silently.** A silent fallback means the thing you asked for
  did not happen and the run reported success.

### 5. Every new or changed script is reviewed before it runs

`../CLAUDE.md` §7 applies here in full, including that **a fix is new code** and **testing is not
review**. A blocking `PreToolUse` gate enforces it; bypass is `KB_SKIP_REVIEW_GATE=1` with a stated
reason.

**Tests run by themselves; reviews do not.** A `Stop` hook (`tools/test_on_stop.sh`, registered in
`~/.claude/settings.json`) runs the suite when code changed since the last pass, and
`.github/workflows/tests.yml` runs it on each push. **Passing tests are not a review.**

### 6. Sharp edges

- `--rebuild` calls `args.db.unlink()` — it **deletes the whole database**, not one corpus.
- `ingest_corpus` calls `replace_source` for **every file it walks**, so *any* ingest of a corpus
  re-registers its sources. It is not only `--rebuild` that changes the index.
- `.html` is **not** in `SUPPORTED_SUFFIXES`, so `docs/*.html` is never ingested. A new `.md` under a
  corpus root **is**.
- `chunks.id` is an `INTEGER PRIMARY KEY` and the FTS5 `content_rowid`. Order any vector build by it.
- `fts_query()` joins tokens with **`OR`**, making bm25 recall-heavy. Some apparent "semantic wins"
  in a comparison are really OR behaviour — name it rather than claiming the win.
- `store.py` clamps `k` to 1..50. An over-fetch for `k=11` wants 55. **Do not raise the public
  ceiling to fix an internal problem.**
- Pyright cannot resolve `kb_mcp.*` from `tools/` or `tests/`; the fix is packaging
  (`pip install -e .`), not code.
- **ALWAYS REBUILD THE INDEX UNSANDBOXED** (added 1 Jan 2027, after rebuilding it wrongly).
  `extract.py` prefers `pdftotext -layout` and **falls back to `pypdf`** when the binary is absent.
  Poppler is masked inside the Bash sandbox, so a sandboxed `ingest` quietly re-extracts every PDF
  with the weaker backend: measured **432 → 270**, **39 → 23** and **32 → 21** chunks on the three
  corpus PDFs — a 37% change in indexed content, reported as `0 sub-floor chunk(s) dropped` with no
  error. CLAUDE.md §6 of the parent project sanctions `pdftotext` unsandboxed; use it, and
  `export PATH="/home/linuxbrew/.linuxbrew/bin:$PATH"` first. **Check the `[pdftotext]` tag in
  ingest's per-document output before trusting any chunk count** — `sources.backend` records it, but
  nothing compares it against what that source was built with last time (`CODE-IMPROVEMENTS` #22).
- A chunk count alone never proves two indexes are the same. To prove it, compare
  `chunk_id, source_id, ordinal, page, char_start, char_end, text` ordered by `source_id, ordinal`.
  That is how the fourth pass showed its fix had moved nothing: **550 rows, byte-identical.**

---

## Where Current State Lives

| Question | File |
|---|---|
| What is the current phase plan, and what is done? | `docs/PHASE-4-SEMANTIC.html` (tickable) + `.md` |
| What are the measured retrieval figures? | `docs/RETRIEVAL-COMPARISON.md` |
| What is known-wrong but not fixed? | `docs/CODE-IMPROVEMENTS.md` |
| Why AGPL, and what may be redistributed? | `docs/corpus/LICENCE-ANALYSIS.md` |
| How does chunking work, and why those defaults? | `docs/corpus/CHUNKING.md` |
| How is the server registered with a client? | `docs/corpus/MCP-REGISTRATION.md` |
| Why was the baseline thrown away? | `docs/RETRIEVAL-COMPARISON.md` |

**Read the newest dated file. Prefer a file over memory — snapshots go stale; pointers stay true.**

---

## Build & test

```sh
./.venv/bin/python -m pytest -q -n 4     # full suite, in parallel
./.venv/bin/python -m kb_mcp.ingest --corpus public-demo   # re-ingest one corpus
```

`python3` on PATH is **not** the project interpreter — use `./.venv/bin/python`.

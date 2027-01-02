# kb-mcp — running list of code improvements

**Opened 1 Jan 2027** at A.J.'s request, alongside the Phase 4 plan.

## What goes in here, and what does not

A review that triggers an unrelated rewrite stops being a review. So when `/code-review` turns up
something **real but not the current step's job**, it lands here instead of being fixed inline.

**The bar is a review finding, not a preference.** Every entry carries: the file, the line, what
breaks, and **the input that breaks it**. An entry that cannot name an input that breaks is a style
note, and style notes do not belong here.

This is also not a wish list. "It would be nice if" is a Phase 5 question. Read
`docs/PHASE-4-SEMANTIC.md` for what is planned; this file is only for what is *wrong*.

**Honest starting position, 1 Jan 2027:** there are **no inherited findings from Phases 0–3**. Those
phases were reviewed and the findings were fixed, not recorded — which is itself the reason this
file now exists. An earlier draft of the Phase 4 plan claimed this list arrived pre-populated with
them; it did not, and the claim was removed. The list below is therefore **repo-level gaps, not
defects** until the first Phase 4 review lands.

---

## Status key

| | |
|---|---|
| `OPEN` | confirmed, not yet fixed |
| `FIXED` | fixed, with the commit that did it |
| `WONTFIX` | a decision, with the reason |

---

## Repo-level gaps — confirmed 1 Jan 2027 by looking, not remembering

These are absences, not bugs. None of them break a run today.

### 1. `OPEN` — No CI. `.github/` exists with no `workflows/` directory.

**Checked:** `ls .github/workflows/` → no such directory. Six test files exist
(`test_chunking`, `test_fetch`, `test_server`, `test_store`, `test_timing`, plus `conftest.py`) and
nothing runs them on push.

**What breaks:** a commit that breaks the chunker is only caught when somebody remembers to run
`pytest`.

**Not Phase 4's job.** It is on the kb-mcp top-priority list already.

### 2. `OPEN` — No `.mcp.json`. The server is registered nowhere in the repo.

**Checked:** `ls .mcp.json` → no such file. Phase 3 registered it at project scope via
`claude mcp add`, captured in `docs/corpus/MCP-REGISTRATION.md`, but a reader who clones the repo has
nothing to point a client at.

**What breaks:** the "clone it and run it" claim in the README is not actually reachable in one step.

### 3. `OPEN` — GitHub topics not set.

**What breaks:** nothing functional. It is discoverability, and this repo exists to be found.

---

## Phase 4 decisions that are deliberate trade-offs, recorded so they are not mistaken for bugs

Not findings. They are here so a future review does not "fix" them without reading the reasoning.

### 4. `WONTFIX (for now)` — `IndexFlatIP` rather than `IVFFlat` or `HNSW`.

546 chunks × 384 dims is 840 KB. Exact search, no training step, no parameters to get wrong.
`IndexIVFFlat` requires training on far more vectors than exist here.

**Revisit when:** the corpus grows by an order of magnitude. At that point this becomes a real
finding rather than a decision.

### 5. `WONTFIX (for now)` — over-fetch `k * 5` then filter, rather than FAISS `IDSelector`.

FAISS cannot apply metadata filters; FTS5 does it in SQL. Over-fetching is the simple path and costs
nothing at this size.

**The failure mode is known and must be tested:** a narrow filter can under-return — three hits for
`k=5` where five exist. Step 5 of the plan owns that test. **If the test is skipped, this entry
becomes finding-shaped immediately.**

### 6. `WONTFIX` — CPU-only `torch`, with the GPU behind an opt-in flag.

There **is** a GPU: NVIDIA GeForce RTX 4070 Laptop, 8188 MiB, compute 8.9, driver 610.74, confirmed
by `nvidia-smi` on 1 Jan 2027. The CPU-only install is a choice about this corpus, not a statement
about the hardware — see "Device" in `docs/PHASE-4-SEMANTIC.md`.

**Revisit when:** local generation or fine-tuning enters scope, or the corpus grows enough that
build time is noticeable.

---

## Watch-list — things to check during Phase 4, each of which would become a finding if confirmed

### 7. `OPEN (unverified)` — `Store.search()` clamps `k` to 1..50 silently.

`src/kb_mcp/store.py:258` — `params.append(max(1, min(int(k), 50)))`.

**What may break:** over-fetching `k * 5` for the semantic filter means a caller asking for `k=11`
wants 55 from the vector side. If that request is routed through the same clamp, it is **silently
truncated to 50** and the filter under-returns for a reason nobody can see from the call site.

**The input that would break it:** `search(query, k=11, source_id=<narrow source>)` in `hybrid` mode.

**Why it is on the watch-list and not in the findings list:** the clamp is correct for the *public*
surface — it stops a client asking for 10,000 rows. Whether the internal over-fetch path shares it
is a Phase 4 implementation question, not a present defect. **Check it when writing
`_search_semantic`; do not raise the public ceiling to fix an internal problem.**

### 8. `FIXED — closed by measurement, 1 Jan 2027` — chunks are **not** being truncated at 256 tokens.

Raised as a worry, then measured before writing any code, which is what step 1 of the plan is for.

```
chunks             546
min / median / max   2 / 699 / 948 characters
over 1100 chars      0
over 1400 chars      0
```

The longest chunk in the index is **948 characters** — roughly 210–240 tokens, inside the model's
256-token window. **Nothing is being silently truncated.** The chunker's ~800-character target is
doing its job.

**Re-check this if the chunker's target changes**, or if a source with long unbroken paragraphs is
added. The assertion worth writing in step 3 is a cheap one: refuse to build if any chunk tokenizes
past `profile.max_seq_length`, rather than trusting the character target to stand in for a token
count. Characters are a proxy; tokens are the constraint.

---

### 9. `FIXED — 1 Jan 2027, see item 12` — short chunks get embedded anyway (**six**, not two).

Found 1 Jan 2027 while measuring item 8 — not looked for.

`data/kb.sqlite`, both in `fetched:nsp2-findings-and-conclusions-2015.pdf`. The short tail:

```
 2 chars  x2        under  50 chars   7
30 chars            under 100 chars  10
35 chars            under 200 chars  22
```

**What breaks:** a 2-character chunk produces a unit vector like any other. Normalised inner product
has no notion of "this input was too short to mean anything", so it can out-rank a real chunk for a
short or oddly-phrased query. bm25 is fairly robust to this — 2 characters rarely match query terms
— so **this is a defect the semantic layer introduces, not one it inherits.** It cannot show up until
step 5.

**The input that breaks it:** any query where the single best lexical match is weak; the degenerate
chunk competes on cosine and contributes a rank to the RRF fusion as if it were a genuine candidate.

**Where it actually comes from:** this is almost certainly a `pdftotext` artifact — a page number or
a stray header surviving as its own paragraph. So the fix belongs in **`chunking.py` or
`extract.py`**, not in the vector layer: drop chunks below a minimum length at ingest, and print the
count dropped.

**Deliberately not fixing it today.** It changes chunk ids, so it changes `data/kb.sqlite`, and doing
that the day before the semantic work starts means step 1's baseline would be measured against a
different index than steps 7–9. **Fix it after the comparison is recorded, then re-run the harness
and show the delta** — which makes it a worked example of the measurement harness earning its place,
rather than a silent cleanup.

**Note for the count:** 546 chunks is quoted throughout the Phase 4 plan. Fixing this will change
that number. Update the plan when it does, rather than leaving a figure that no longer matches.

---

## From the step 1 review — `/code-review high`, 1 Jan 2027

Thirteen findings on `tools/compare_retrieval.py` and `tests/queries.json`. **Eleven were fixed in
place** (the file was step 1's own deliverable, so they were in scope): the `KeyError` on an
all-skipped run, `hit@5` hardcoded against a variable `k`, an over-broad `except TypeError` that
would have masked real semantic-path defects, `expected` accepting a bare string, no check that
expected sources exist, a warm-up that handed query 1 a hot cache, `if warm_ms` treating `0.0` as
absent, duplicate query ids collapsing rows, `--mode x --mode x` printing duplicate columns, `--k 0`
reporting `0.000` as a measurement, and inconsistent error handling between `--db` and `--queries`.

The two below are **not** fixable inside the harness.

### 10. `FIXED — 1 Jan 2027` — the benchmark's own reports are inside the corpus it measures.

**Confirmed by reading the code, 1 Jan 2027.** `sources.py:115` defines `public-demo` with
`directory="docs"`, and `ingest.py:51-58` `rglob`s every file whose suffix is in
`SUPPORTED_SUFFIXES` (`extract.py:40` — `.pdf`, `.md`, `.txt`, `.markdown`).

`docs/` now holds three `.md` files that did not exist when the index was built:

```
docs/PHASE-4-SEMANTIC.md       docs/CODE-IMPROVEMENTS.md       docs/RETRIEVAL-COMPARISON.md
```

**What breaks:** the next `ingest --corpus public-demo --rebuild` turns all three into
`public-demo:` sources. None appears in any `expected` list, so **any query they out-rank scores as a
miss**, and the baseline moves for a reason that has nothing to do with the retriever. The risk is
not hypothetical: `PHASE-4-SEMANTIC.md` and `CODE-IMPROVEMENTS.md` discuss chunking, licences and
`max_seq_length` — the exact topics `chunk-*` and `licence-*` probe. `PHASE-4-SEMANTIC.html` is safe
only because `.html` is not a supported suffix.

**The input that breaks it:** `python -m kb_mcp.ingest --corpus public-demo --rebuild`, then
`tools/compare_retrieval.py --mode lexical`. Source count goes 6 → 9.

**Half-measure already in place:** `check_fixture()` now **raises** when an expected source is absent
and **warns** when the index holds sources no query expects. That converts a silently wrong baseline
into a visible one. It does not stop the contamination.

**The real fix is a decision, not a patch, and it is A.J.'s to make.** Three options, none free:

1. **Exclude working documents from the corpus** — an ignore list or a `docs/corpus/` subfolder that
   `public-demo` points at instead. Cleanest; changes `sources.py` and the `public-demo` source ids.
2. **Move the Phase 4 working docs out of `docs/`** — e.g. to `notes/`. No code change at all, but
   `docs/` is where a reader looks for them.
3. **Accept them as corpus members** and add them to the relevant `expected` lists. Honest, and
   arguably correct — they *are* A.J.'s own writing about this repo, which is what `public-demo` is
   for — but it moves the baseline, so it must happen **before** step 7, not after.

**Resolved by option 1:** `public-demo` is rooted at `docs/corpus/` and the three corpus documents
moved there. **A rebuild is now REQUIRED rather than forbidden** — narrowing a corpus root does *not*
evict sources already indexed, because `ingest_corpus` only calls `replace_source` for files it
walks, and a file no longer under the root is never walked. Without `--rebuild` the stale
`public-demo:PHASE-4-SEMANTIC.md` entries simply persist. Found by review, 1 Jan 2027.

### 11. `OPEN` — Pyright cannot resolve `kb_mcp.*` in `tools/` or `tests/`.

`tools/compare_retrieval.py:54`, `tests/test_compare_retrieval.py:29-32`. Both insert their target on
`sys.path` before importing — the same pattern `tests/conftest.py` has always used — so **the code
runs correctly**; `pytest` is green and the harness works.

**What breaks:** nothing at runtime. The editor reports four phantom import errors per new file, and
that noise is how a *real* import error gets missed. It will recur for `embed.py` and `vectors.py`.

**The fix is packaging, not code:** the repo already has a `pyproject.toml`, so either
`pip install -e .` into the venv, or a `[tool.pyright] extraPaths = ["src", "tools"]` entry. **Prefer
the editable install** — it fixes the editor, `pytest`, and anyone cloning the repo in one move,
rather than teaching one tool to ignore the symptom.

---

## From the clean-data work — 1 Jan 2027

### 12. `FIXED — 1 Jan 2027` — the chunker's minimum guard is one-sided, and item 9's fix was wrong.

`chunking.py`. Item 9 recorded two 2-character chunks and proposed **mirroring the trailing merge
forward**. **That fix would not have worked**, and this entry exists so nobody proposes it again.

**Measured, not assumed.** Both runts are `all digits == True`, span `[0,2]` — page numbers. The
greedy grouper *already attempts* a forward merge and abandons it at
`p_end - current[0] > target`.

**Corrected within the hour by the review of this very fix.** The first version of this entry said
the merge "cannot be mirrored" and cited 804-vs-800 as proof. **That was wrong.** The 804 is an
artifact of the fixture's 5-character words, not a property of the grouper:

```
successor from 5-char words (real corpus):  merged span 803 vs target 800  ->  REFUSED
successor from 9-char words:                merged span 796 vs target 800  ->  WOULD FIT
```

So a mirrored merge would repair some runts and **silently miss others**, with nothing in the output
telling the two apart. **That unreliability is the argument for the floor** — a weaker and more
honest argument than the one first written here, and still sufficient.

**What was done instead:** `DEFAULT_FLOOR = 25` drops a sub-floor chunk at emit time. Chosen over
three alternatives because **no other span moves, so every other chunk id stays byte-identical** —
the cleanup is auditable rather than a reshuffle. Overlap had already pulled all but the first
character of each runt into the following chunk, so the loss is **one character** of a page number.

**SUPERSEDED BY ITEM 16 — the margin below measured the wrong boundary.** Four of those six drops
were alphabetic headings, so "the gap between 24 and 27" was the gap between a folio and a *heading*,
not between noise and content. The filter is now a content test, not a length-and-position test. The
paragraph is kept because the reasoning error is the instructive part.

**Why 25 and not `DEFAULT_MIN` (120), corrected after the rebuild:** the floor compares **stripped**
length; an earlier version of this entry quoted *raw* length and was wrong about both the count and
the margin. Measured on the rebuilt index: six chunks were dropped, at stripped lengths **2, 2, 10,
15, 24, 24**, and the shortest survivor is **27**. So 25 sits in a genuine gap of 24..27 — three
characters of margin above, two below. `DEFAULT_MIN` (120) would discard 22 chunks, several genuine.

**And six, not two.** The original survey found only the two 2-character chunks because it sorted on
raw length and looked at the shortest few. **All six drops are at `offset 0`** — every one a leading
chunk, which is the diagnosis holding up across four more cases than it was derived from.

**A defect in the fix itself, caught by the existing suite:** the first version dropped sub-floor
chunks unconditionally, silently reducing **any document shorter than the floor to zero chunks**.
Two pre-existing tests with 20-character fixtures failed. The rule is now **never drop the only
chunk** — a short document is all the content there is.

### 13. `OPEN` — page numbers still prefix the chunk that follows them.

`extract.py`. Item 12 removes the standalone runt, which is the harm that matters — a degenerate
unit vector. It does **not** make extraction clean: the successor span starts at offset 1, so it
still begins with the second digit of the page number.

**What breaks:** very little. A 1–2 character numeric prefix on an 803-character chunk is noise to
both bm25 and cosine. It is recorded because "the 2-char chunks are fixed" should not be read as
"the page numbers are gone".

**The fix is header/footer stripping at extraction**, and it is deliberately **not** done:
distinguishing a page number from a section number needs heuristics, and it shifts `char_start` for
every chunk on every page — which would make the next retrieval comparison incomparable with this
one for a cosmetic gain. **Decision (A.J., 1 Jan 2027): narrow fix now, this recorded, not done.**

If it is ever done, do it **immediately after** a recorded comparison, never before.

### 14. `FIXED — 1 Jan 2027` — moving the licence document silently downgraded an MCP resource.

`server.py:209`. `licence_resource()` built `docs/LICENCE-ANALYSIS.md`. When that file moved to
`docs/corpus/`, **nothing failed**: `doc.exists()` returned `False` and the `kb://licence` resource
fell back to a summary generated from `describe()`.

**The input that breaks it:** any client reading `kb://licence` after the move receives a thinner
statement of the licence position than the repository actually holds. **On a licensed corpus this is
the worst place in the codebase for a silent downgrade.**

**Why the existing test could not catch it:** `test_licence_resource_is_served` asserted
`"licence" in body.lower() or "redistribut" in body.lower()` — **the generated fallback satisfies
both**. The test passed in exactly the broken state it was written to protect against.

**Fixed:** path corrected, and two tests added that *can* fail — one asserting the file exists where
the server looks, one asserting the served body contains `"# Corpus licence analysis"` and
`"quoted from the document itself"`, neither of which the fallback produces.

**The general lesson, now three for three:** `mqrc`, `docker stop`, `sed -i` — and now
`Path.exists()` guarding a fallback. **A command or check that fails to find anything usually still
succeeds.** Verify the result, never the absence of an error.

### 15. `FIXED — 1 Jan 2027` — the floor's own first version had four defects.

Recorded because `../CLAUDE.md` §7 says a fix is new code, and this is the evidence for why. Two
independent `/code-review high` passes over the floor itself found:

1. **The "never drop the only chunk" guard was per CALL, and `ingest` calls `chunk_document` once per
   PAGE.** `chunk_document("28", page=7)` returned the exact 2-character folio the floor exists to
   remove — **and `on_drop` was never called, so it was silent as well as wrong.** A divider or
   image-only page carrying a folio, in a 92-page report, is the realistic input. Fixed with
   `protect_last`, which `ingest` sets from `page.number is None`.
2. **`keep = spans` made the floor non-monotonic and `floor` was unvalidated.** `--floor 99999` kept
   *every* chunk instead of dropping every chunk — the opposite of the flag's own help text. Fixed by
   validating `0 <= floor < target`.
3. **At `overlap=0` the floor deleted interior content.** Measured: 795 chars + a 7-character
   `Results` heading + 799 chars — at `floor=25` **no chunk contained `Results`**. Fixed by dropping
   only a leading chunk, or one `overlap` covers. `overlap=0` stays supported; raising on it instead
   broke four pre-existing tests that use it deliberately.
4. **Every new test used `overlap=0`, which `ingest` never ships.** The production path at
   `overlap=150` was untested, and the docstring's claim about overlap coverage held only in the
   configuration no test exercised. All floor tests now use `DEFAULT_OVERLAP`.

Plus: `on_drop`'s annotation said `int` where `page` is `int | None`; `--allow-extra-sources` was
parsed and never read while the docstring claimed it failed loudly (both fixed — unexpected sources
now **raise**, and the flag is the real escape hatch); `--minimum` had no CLI flag though the docs
describe it as half a paired mechanism; and `README.md` still described the old corpus root.

**The lesson is the rule itself.** Every one of these was in code written *to fix* a defect found by
review, tested, and passing 110 tests. Testing is not review.

### 16. `FIXED — 1 Jan 2027` — the floor was deleting real headings from the index.

A third `/code-review high` pass, on the fixes from the second. `chunking.py`. **The two findings
below were `high`, and both were live in the rebuilt index, not hypothetical.**

The filter had been "drop a sub-floor chunk if it **leads**, or if `overlap` **covers** it", resting
on the claim that the loss is "one character of a page number". **Both halves were false.** Step 3
clamps a successor's start to `previous_start + 1` and then snaps it forward to a word boundary:

```
"Recovery Point Objective" + long paragraph    -> floor=0: "Recovery" present
                                               -> floor=25: "Recovery" in NO chunk
(>target paragraph) + "Appendix B" + paragraph -> floor=0: "Appendix" present
                                               -> floor=25: "Appendix" in NO chunk
```

So a leading drop costs a **word**, not a character; and `overlap > 0` does **not** prove the
successor covers an interior runt, because the same clamp can land the successor *inside* the runt.

**The input that proved it was the real corpus.** Character-class survey of the six chunks the filter
dropped — content never printed, only classes:

```
page  28 off 0 len  2 | all-digits=1 has-alpha=0 words=1
page  30 off 0 len  2 | all-digits=1 has-alpha=0 words=1
page  45 off 0 len 24 | all-digits=0 has-alpha=1 words=2
page  67 off 0 len 15 | all-digits=0 has-alpha=1 words=1
page  76 off 0 len 24 | all-digits=0 has-alpha=1 words=2
page  86 off 0 len 10 | all-digits=0 has-alpha=1 words=1
```

**Four of six were alphabetic headings.** Only the two folios should ever have gone. The "25 sits in
a gap of 24..27" margin recorded in item 12 was measuring the wrong thing entirely — it was the
boundary between a folio and a *heading*, not between noise and content.

**The fix is a content test, not a position test:** a chunk is dropped only when it is sub-floor
**and contains no letter**. The invariant is one sentence — **no chunk containing a letter is ever
dropped** — verified by parametrised tests and brute-forced over 400 randomised documents at every
shipped overlap, with zero violations. The index went 545 → 550 and now drops exactly two chunks.

A roman folio (`iv.`) survives by design. "Contains a letter" beats "looks like a page number"
because the cost of a little retained noise is bounded and visible, and the cost of the clever
version was a heading vanishing from a searchable index.

**Also fixed in this pass:** a test that asserted the broken invariant **vacuously** (its fixture
produced zero drops at `DEFAULT_OVERLAP`, so both assertions held without the drop path running —
the only test covering the invariant, giving false confidence for it); `--floor`/`--minimum`
validated in `main()` *before* `replace_source` deletes anything, so a bad value no longer leaves a
half-built index; a comment claiming drops are "reported even when the guard overrides it" when
`protect_last` reports nothing; and `.gitignore`'s two pointers to the moved licence file, in a
header that calls itself load-bearing for the licence rules.

**Three review passes, three rounds of defects, every round in code written to fix the previous
round.** That is the entire case for §7 of the root `CLAUDE.md`, and for running the review on fixes
rather than only on features.

---

## From the fourth review pass — `/code-review high`, 1 Jan 2027

Five findings, **every one reproduced before it was accepted**, all in code written to fix the
previous three passes. The pattern is now established and worth naming: **each fix to this chunker
has introduced a new defect, and every one was found by reading the diff rather than by running the
tests** — the suite was green at 137 passed throughout.

### 17. `FIXED — 1 Jan 2027` — argument validation covered only two of the four chunking flags.

`ingest.py:198`. The "Validate BEFORE touching the store" block added in the previous pass guarded
`--floor` and `--minimum` and left `--target` and `--overlap` to `chunk_document`, which raises —
after `replace_source` has already deleted the first document's chunks.

**The input that breaks it:** `ingest --corpus public-demo --db t.sqlite --target 100`. The default
overlap of 150 is then `>= target`, so the run ends in a `ValueError` traceback and leaves
`{'sources': 1, 'chunks': 0}` — exactly the half-built index the comment above it claimed was now
prevented. The comment was load-bearing and false.

**Fix:** validate `target`, `overlap`, `floor` and `minimum` in `main()` before the store is opened.
The rule is stated in the code: **nothing `chunk_document` can reject may reach it from the CLI.**
Verified: the command now exits 2 from `parser.error` and **creates no database file at all**.
Pinned by six parametrised cases in `tests/test_ingest.py`, which was an empty file until now.

### 18. `FIXED — 1 Jan 2027` — at `overlap=0` the floor deleted letterless interior content.

`chunking.py:366`. The letter test fixed the heading deletions of item 16 but left a second hole: a
sub-floor **interior** chunk containing no letter was deleted outright when `overlap=0`, with no
neighbour covering it. `overlap=0` is explicitly permitted (`0 <= overlap < target`) and reachable
as `ingest --overlap 0`.

**The input that breaks it:** `("word "*161).strip() + "\n\n2059\n\n" + ("alpha "*200).strip()`.
At `overlap=0` the chunk `2059` is in **no** output chunk; at `overlap=150` it survives. A corpus
carrying numeric reason codes or one-cell table rows loses them, and **which way it goes depends on
a flag nobody connects to chunk contents**.

**Fix:** a drop now requires three conditions at once — sub-floor, letterless, **and the first span
of the call**. The leading position is where the defect always was (all six chunks this floor ever
dropped were at offset 0), and it is the one position the sub-`minimum` backward merge cannot reach;
a trailing folio is already absorbed by that merge (corrected in 26: not always). Verified neutral on the real corpus: the rebuilt
index is **byte-identical** to the previous one — all 550 chunk ids, ordinals, offsets and texts
equal — so the recorded baseline cannot have moved.

### 19. `FIXED — 1 Jan 2027` — `protect_last` restored every span, not the last one.

`chunking.py:373`. `if not keep and protect_last and spans: keep, dropped = spans, []` says something
far stronger than its own name, and suppressed `on_drop` for all of it.

**The input that breaks it:** `chunk_document("1"*500 + "\n\n" + "2"*500, floor=700, target=800)`
kept **both** runts (500 and 650 characters) and reported **no drop at all** — the guard doing the
opposite of what it is named for, silently. `test_an_oversized_floor_raises_instead_of_keeping_
everything` only closes this for `floor >= target`.

**Fix:** `keep, dropped = spans[:1], spans[1:]`. Under item 18's rule only the leading span is ever
droppable, so this branch can now fire only for a one-span document and the two forms agree today —
but written this way **the guard cannot outgrow its name** if the rule changes again.

### 20. `FIXED — 1 Jan 2027` — `DEFAULT_FLOOR`'s justification described a rule the code does not run.

`chunking.py:75`. The comment justified 25 from `dropped: 2, 2, 10, 15, 24, 24` against
`shortest survivor: 27`, calling it "a gap of 24..27, three characters of margin". **Four of those
six drops contain letters and are now kept unconditionally**, so the quoted margin was measured
between a folio and a *heading* — not the boundary the constant sits on. This is the **second** time
this comment has been wrong (the first quoted raw length where the floor compares stripped length).

**Measured against the shipped rule**, over all 98 pages of the three PDFs in `corpus/`:

| floor | 3 | 10 | 25 | 50 | 100 | 119 | 121 |
|---|---|---|---|---|---|---|---|
| drops | 2 | 2 | 2 | 2 | 2 | 2 | 2 |

Always the same two 2-character folios. **The constant discriminates nothing on this corpus** —
there is no empirical margin to tune, and a comment claiming one invites a future reader to retune
against noise.

**Fix:** the comment now states that, and justifies 25 as a judgement about what a page number can
look like rather than a threshold the data chose. `test_the_floor_drops_the_same_two_folios_across_
its_whole_useful_range` pins the measurement so a retune cannot quietly contradict it.

### 21. `FIXED — 1 Jan 2027` — a test-section comment asserted two things that were both false.

`tests/test_chunking.py:153`. It claimed "every test here uses `DEFAULT_OVERLAP`, not `overlap=0`"
and that `overlap=0` is "one the floor now refuses outright". Neither held: the very next test
passes `overlap=0, floor=0`, `test_no_dropped_chunk_ever_contains_a_letter` parametrises
`overlap=0`, and **no code path ever refused it** — that was item 18, sitting unguarded behind a
comment that said it was handled.

**Fix:** the comment now says what is true and names the real mechanism (the leading-span condition,
not a refusal). Recorded because the failure mode matters more than the line: **a comment asserting
an invariant is evidence of nothing, and this one actively concealed a live content-loss bug.**

### 22. `OPEN` — re-ingesting under a different environment silently changes the extraction backend.

Found while rebuilding for this pass, **not** by the review. `extract.py:58` prefers
`pdftotext -layout` and falls back to `pypdf` when the binary is absent. Inside the Bash sandbox
poppler is masked, so a sandboxed `ingest` **replaces** poppler-extracted sources with
pypdf-extracted ones.

**Measured, 1 Jan 2027:** the same three PDFs yielded **432 → 270**, **39 → 23** and **32 → 21**
chunks — a 37% change in indexed content, with `0 sub-floor chunk(s) dropped` reported and no error.
`sources.backend` faithfully recorded `pypdf`, and `ingest.py:141` prints the backend per document,
so this is **reported rather than truly silent** — but nothing compares the new backend against the
one already recorded for that source, and nothing flags a chunk-count change of that size.

**Why it is open, not fixed:** the fix is a one-line comparison in `replace_source`'s caller
(`refuse, or warn loudly, when a source's backend changes`), but it is outside this pass's scope and
belongs with the Phase 4 `--embed` work, where a changed corpus must invalidate the vector index
anyway. **Until then: rebuild the index unsandboxed** (CLAUDE.md §6 sanctions `pdftotext`
unsandboxed), and check the `[pdftotext]` tag in ingest's per-document output before trusting a
chunk count.

### 23. `OPEN — affects the review gate itself` — `python -m` bypasses the blocking review gate.

Found 1 Jan 2027 while doing this pass's rebuild, and **it means unreviewed code was executed today.**

`~/.claude/hooks/code-review-gate.py` denies a Bash command that would execute a pending `.py`,
`.ksh` or `.sh`. It matches **file paths** in the command string. `python -m kb_mcp.ingest` names a
**module**, not a path, so it is not matched:

```
./.venv/bin/python tools/compare_retrieval.py ...   -> DENIED   (correct)
./.venv/bin/python -m kb_mcp.ingest --help          -> rc=0     (should have been denied)
```

Both execute a file recorded as pending. The second is the form this project's own documentation
tells you to use for ingest, so the bypass is not an edge case — **it is the normal path.**

**Why this is recorded here and not quietly fixed:** the hook lives outside this repository, under
`~/.claude/hooks/`, and its behaviour is documented in the parent project's `CLAUDE.md` §7 as a
standing rule. Changing an enforcement mechanism is A.J.'s call, not a drive-by edit from inside a
corpus project. The false *claim* in §7 has been corrected; the gap itself is open.

**Suggested fix, for whenever it is taken up:** match `-m <dotted.module>` by resolving it against
the packages on the path, or — simpler and harder to evade — have the gate deny when **any** pending
file is importable from the interpreter's working set, rather than trying to parse intent out of a
command line.

---

## From the fifth review pass — `/code-review high`, 1 Jan 2027

Nine findings, all reproduced before fixing. Each behaviour fix has a test that fails on
the old code.

### 24. `FIXED — 1 Jan 2027` — `--rebuild` deleted the index before checking the arguments.

`ingest --rebuild --floor 900` removed a good database, then exited 2. Also true, and not in the
review: a failed `--fetch` or a missing directory cost the index too. **Fix:** arguments are checked
first, and the delete is the last step before ingest starts. **Not enough on its own; see 33.**

### 25. `FIXED — 1 Jan 2027` — `--fetch` downloaded the corpus before checking the arguments.

Same cause and same fix as 24.

### 26. `COMMENT FIXED, BEHAVIOUR KEPT — 1 Jan 2027` — a trailing page number is not always absorbed.

799 characters followed by `12`, at `overlap=0`, emits `12` as its own chunk; the comment said that
could not happen. At the default overlap the tail is a 148-character chunk. **Not extended to a
drop:** a trailing `12` looks exactly like a trailing `2059`, which is item 18's content loss again.
Measured on all three PDFs at overlap 150 and 0, no such chunk exists.

### 27. `FIXED — 1 Jan 2027` — `--k 100` reported `hit@100` measured over 50 hits.

`Store.search` clamps `k` silently. **Fix:** the ceiling is now `store.MAX_K`, and the harness
rejects anything above it.

### 28. `FIXED — 1 Jan 2027` — `hit_at_k` was presented as independent of `answered`.

It is the same fact as a rate. The column stays because hit@k is the name readers expect; the
comment says so, and the test no longer uses a rank the harness cannot produce.

### 29. `FIXED — 1 Jan 2027` — an unavailable mode discarded a finished measurement.

`--mode lexical --mode semantic` ran all of lexical, then exited with no output. **Fix:** all modes
are checked before the first query.

### 30. `FIXED — 1 Jan 2027` — skipped queries still required their sources.

An index without the licensed PDFs could not be measured even with their queries marked `skip`.
**Fix:** only queries that run need their sources. Skipping every query is now an error, since it
would otherwise print 0.000 as a score.

### 31. `FIXED — 1 Jan 2027` — a reported drop did not name its file.

### 32. `FIXED — 1 Jan 2027` — `CLAUDE.md` said `check_fixture()` warns on extra sources. It raises.

The same stale wording was in `RETRIEVAL-COMPARISON.md` and both `PHASE-4-SEMANTIC` files. Item 10's
text above is left as written: it was true at the time.

---

## From the sixth review pass — `/code-review high`, 1 Jan 2027

Seven findings, all reproduced before fixing. Each fix has a test that fails on the old code.

### 33. `FIXED — 1 Jan 2027` — `--rebuild` still lost a good index to an empty folder or a corrupt file.

Item 24 moved the delete later; anything failing after it still cost the index. **Fix:** build
`<db>.rebuilding`, swap it in only on success, and refuse a folder with no supported documents.

### 34. `FIXED — 1 Jan 2027` — `--mode lexical` would have measured hybrid once Phase 4 landed.

The plan makes hybrid the default of `Store.search`, and the harness relied on the default.
**Fix:** it passes `mode="lexical"` as soon as `search` accepts a mode.

### 35. `FIXED — 1 Jan 2027` — a source with zero chunks passed the fixture check.

An interrupted ingest leaves such a row, and its queries then score as misses. **Fix:** it counts as
missing.

### 36. `FIXED — 1 Jan 2027` — a one-page PDF containing only a number was indexed with no chunks.

**Fix:** the only text page of a document is protected, paginated or not.

### 37. `FIXED — 1 Jan 2027` — an empty or non-text query was scored as a miss, or crashed.

**Fix:** `load_fixture` requires searchable text in `q`, and non-empty strings for ids.

### 38. `FIXED — 1 Jan 2027` — a note opening with a date lost the date.

The floor exists for page numbers, but ingest applied it to Markdown and text too. **Fix:** it
applies to paginated text only.

---

## From the seventh review pass — `/code-review high`, 1 Jan 2027

Three findings, down from nine and seven. All reproduced before fixing.

### 39. `FIXED — 1 Jan 2027` — `--rebuild` after a killed ingest could produce a corrupt index.

SQLite matches a journal to a database by name. One left beside `kb.sqlite` was replayed into the new
file after the swap: reproduced as `database disk image is malformed`. **Fix:** SQLite finishes its
own recovery and the journal is removed before the swap. `--rebuild` also refuses, and changes
nothing, while another process is writing.

### 40. `FIXED — 1 Jan 2027` — a PDF whose every page was just a number was indexed with no chunks.

**Fix:** the guard now covers the whole document. If dropping page numbers would leave nothing,
nothing is dropped.

### 41. `FIXED — 1 Jan 2027` — a date or code at the top of a PDF page was deleted.

"Contains no letter" matched `2027-01-01`, `2059` and `$12.50`. **Fix:** the drop now requires the
shape of a page number: one to three digits plus decoration (narrowed again in 43). Four digits are kept on
purpose, since a year or an MQ reason code is likelier than a page past 999. The real PDFs still drop
exactly the same two page numbers.

### 42. `FIXED — 1 Jan 2027` — a source and its chunks were written in two transactions.

The cause behind 35. **Fix:** `replace_source(..., chunks=...)` writes both in one, after chunking
has succeeded, so an interruption leaves the previous version whole.

### Tests added at the same time, and run automatically

- `tests/test_chunking_properties.py`: 2,000 generated documents checked against the rules. Each of
  the three earlier chunker versions tried fails at least 39 of its 40 tests.
- `tests/test_extract.py`: both PDF readers, on PDFs the tests build themselves.
- `tests/test_ingest.py`: every ingest step made to fail in turn; the old index must survive.
- `.github/workflows/tests.yml` runs the suite on each push; `tools/test_on_stop.sh` runs it locally.

Item 22 (a changed PDF reader is not flagged) is still open: the tests pin the fallback, they do not
warn about it.

---

## From the eighth review pass — `/code-review high`, 1 Jan 2027

Seven findings, five of them in code added during the seventh.

- **43** `FIXED` — `12/31`, `1/2`, `.5` and `-5` still counted as page numbers. The slash form is gone,
  and decoration must be on both sides. When unsure, keep the text.
- **44** `FIXED` — the test hook missed deleted and renamed files. It now compares a fingerprint of the
  whole file list instead of timestamps.
- **45** `FIXED` — two sessions sharing one timestamp file could hide a failure. Same fix as 44.
- **46** `FIXED` — two `--rebuild` runs could destroy each other's work.
- **47** `FIXED` — `--rebuild` did not notice a plain ingest between two documents. 46 and 47 share one
  fix: every ingest holds `<db>.lock` for the whole run, and a second one is refused.
- **48** `FIXED` — a killed `--rebuild` could leave licensed text in a file git did not ignore.
- **49** `FIXED` — following the README's install steps gave failing tests, because pypdf was missing.

---

## From the ninth review pass — `/code-review high`, 1 Jan 2027

One finding, in the test hook. None in the ingest, chunking, store or comparison code.

- **50** `FIXED` — failing kb-mcp tests blocked sessions working on unrelated projects. The hook now acts
  only when the session is in this repo or has mentioned its path.

### 51. `OPEN — affects the review gate itself` — three more gaps, same hooks as 23.

- **It never clears.** Neither hook removes a file from the pending list after a review, so a reviewed,
  unchanged file stays blocked for the rest of the session.
- **Its bypass does not work as its message describes.** `KB_SKIP_REVIEW_GATE=1 <command>` is ignored:
  the hook reads its own environment, not the command's.
- **It misses edits made through Bash.** Only the Edit and Write tools are recorded.

Left for A.J., as with 23: these hooks enforce a rule on Claude, so Claude should not loosen them
unasked.

**Status, evening of 1 Jan 2027:** A.J. approved replacing both hooks. The replacement is a draft in
`~/.claude/hooks-draft/code_review.py`, **not installed**, so 23 and 51 stay open until it is.

---

## Left open in the replacement review hook

Found by reviewing the draft. All need unusual command forms, so A.J.'s stopping rule puts them here
rather than holding up the install.

- **52** `OPEN` — `echo $'it\'s'; ksh x.sh` hides the second command: an escaped quote inside `$'...'`
  is read as the closing one.
- **53** `OPEN` — `bash -s arg < x.sh` and `bash --rcfile r x.sh` are judged on the wrong word.
- **54** `OPEN` — a heredoc sent through `cat` to a shell is not looked at. The direct form,
  `bash <<'EOF'`, is.
- **55** `OPEN` — `python -m` and loops over `*.py` miss files outside the watched folders, even ones
  Claude edited.
- **56** `OPEN` — a `/code-review` that A.J. types may not be counted. The cost is a repeat review.

---

## From the `embed.py` reviews, 1 Jan 2027

Five reviews of `src/kb_mcp/embed.py`; the fifth also read `tests/test_embed.py`. Everything that could
give wrong results is fixed and tested. What is left is about error messages.

- **57** `FIXED` — text the model knows nothing of (one emoji, or `[SEP]` written out) got a
  normal-looking vector that matches at random.
- **58** `PARTLY FIXED` — a broken torch install is explained for `OSError` and `RuntimeError`. Importing
  can also raise `ValueError` (numpy and scikit-learn out of step), which still reaches the caller raw.
- **59** `FIXED in embed.py, to be used in step 3` — one unreadable chunk refused the whole batch.
  `Embedder.problems()` now lists such chunks, so the indexer can skip and report them.
- **60** `OPEN` — the repair commands in errors say `python` and `pip`. Pasted outside the virtual
  environment they act on the wrong Python. Build them from `sys.executable`.
- **61** `OPEN, GPU only` — running out of GPU memory while encoding gives a raw torch error, without the
  "try the CPU" advice that loading gives.

---

## From the `ingest --embed` review, 1 Jan 2027

Nothing was found in `--embed` itself. These five are in the older indexing code. Checked against the real
index the same day: no sign of 62 to 65 in it (all 6 files still exist, every source has chunks, no gaps in
the numbering). Fixing any of them may change the index, so re-run the keyword baseline and `--embed` after.

- **62** `OPEN` — two `--path` folders with a file of the same relative name share a `source_id`; indexing
  the second silently replaces the first.
- **63** `OPEN` — a deleted, renamed or emptied document stays searchable until `--rebuild`.
- **64** `OPEN` — a PDF with no text, when `pdfinfo` is missing, is counted as indexed with 0 chunks and
  replaces any good version already there.
- **65** `OPEN` — two pages of one PDF with identical text get the same chunk id, so the later page is
  dropped without a report. Adding the page to the id changes every PDF chunk id.
- **66** `OPEN` — one unreadable document ends the run in a traceback, and the documents after it are not
  indexed.

---

## From the search-by-meaning review, 1 Jan 2027

Nothing was found in `search_semantic`. These were in older code in `store.py`.

- **67** `FIXED` — `get_chunk` had no limit on `neighbours`, so one call could return a whole licensed
  document. Now 5 each side (`MAX_NEIGHBOURS`).
- **68** `FIXED` — an ingest landing partway through `get_chunk` could make it return another chunk's text.
- **69** `OPEN` — a mistyped index path makes the server create an empty index and report that the corpus
  does not cover the question. Only ingest should create the file; the server should say it is missing.
- **70** `OPEN` — when a search is limited by `corpus` or `source_id` and finds nothing, the server still
  says the whole corpus does not cover the question. A mistyped filter gets the same answer. It should name
  the filter, suggest retrying without it, and reject an unknown one. Fix together with 69.
- **71** `OPEN` — in `tools/compare_retrieval.py`, a mistyped `KB_GPU` ends the run in a traceback after the
  keyword results have been measured, which loses them. Check the setting before measuring.
- **72** `OPEN` — keyword search joins words with OR, so "how" or "the" is enough to match. All 15 off-topic
  questions tried on the real index (1 Jan 2027) got results, so the server rarely says a full-sentence
  question is not covered. Ignoring very common words is the likely fix; it moves the keyword baseline.
- **73** `OPEN` — the server says search by meaning is ready before FAISS is imported or the vectors are
  checked, so the first combined search is slower, and a missing index of vectors is only reported after the
  model has loaded. Load the vectors once in `_Model._load`.

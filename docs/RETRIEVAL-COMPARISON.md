# Retrieval comparison — lexical vs semantic vs hybrid

## Why this file exists, and why it was written first

**The baseline below was recorded on 1 Jan 2027, before a single line of embedding code existed.**
That ordering is the point. A measurement built *after* the thing it measures is a measurement you
can tune against without noticing, and "semantic felt better" is not evidence.

Query set: `tests/queries.json` — **15 questions, fixed.** Harness:
`tools/compare_retrieval.py`, with `tests/test_compare_retrieval.py` covering it (31 tests).

> ### Reproducing these numbers: rebuild the index UNSANDBOXED
>
> `extract.py` prefers `pdftotext -layout` and **falls back to `pypdf`** when poppler is absent.
> Poppler is masked inside this project's Bash sandbox, so a sandboxed rebuild silently re-extracts
> every PDF with the weaker backend. Measured 1 Jan 2027, same three PDFs, same arguments:
>
> | source | poppler | pypdf |
> |---|---|---|
> | `nsp2-findings-and-conclusions-2015.pdf` | 432 chunks | 270 |
> | `visual-supports-tool-kit-2011.pdf` | 39 | 23 |
> | `visual-supports-vkc-2025.pdf` | 32 | 21 |
>
> **A 37% change in indexed content, reported as `0 sub-floor chunk(s) dropped` with no error.**
> Every figure in this file was taken against the poppler column. Check the `[pdftotext]` tag in
> ingest's per-document output before comparing a run here to one of your own.

**How the queries were written, because it changes how the numbers read:**

- **Phrased as a user would ask, not copied from document headings.** Copying headings would hand
  the win to bm25 and make the whole comparison meaningless.
- **`expected` is a list, not a single source.** Two corpus documents cover overlapping ground —
  both are about visual supports — so forcing one label would score a correct answer as wrong.
- **No passage text appears in this file or in any harness output.** The corpus is licensed. Source
  ids, chunk ids, ranks and scores are reportable; passages are not.

**Metric definitions**, so later runs are read the same way:

| | |
|---|---|
| rank | 1-based position of the **first** acceptable source. `miss` = not in the top `k` |
| hit@1 / hit@5 | fraction of **all** queries answered at rank 1 / within rank 5 |
| MRR | mean of `1/rank` over **all** queries — an unanswered query contributes 0, on purpose |
| timings | per-query wall clock. **A warm-up call is excluded**; charging model load to query 1 would make the median meaningless |

---

## The baseline was taken four times — read this before quoting a figure

**The first baseline was discarded the same day it was measured.** It was taken against an index with
two known defects: the `public-demo` corpus was rooted at `docs/`, where this file and the project's
other working notes live, so the next ingest would have added them as corpus documents; and six
chunks were sub-floor leading fragments, five of them page numbers.

Neither defect broke the run. Both were known. **The baseline was thrown away and re-measured
anyway**, because a figure taken against data you already know is wrong is not a measurement — see
`../CLAUDE.md` §1.

**It was measured a third time** because the first cleanup was itself wrong: the filter was deleting
headings along with page numbers. **And a fourth**, on the final index, after later reviews tightened
that filter further. It now drops exactly two chunks, both 2-character page numbers.

**One rank moved in the fourth run; none moved before it.** `licence-as-is` went from 3 to 4, taking
MRR from 0.694 to 0.689. hit@1, hit@5 and the other 14 ranks are unchanged. The cause is not the PDFs
or the licence document, which are byte-identical: an edited passage of `CHUNKING.md`, itself a
corpus document, now ranks 2nd for that question. The index went 546 → 545 → 550 → 554 → 553 chunks.

**So editing a corpus document moves the baseline.** If `docs/corpus/` changes before the comparison
below is done, re-run `lexical` first, and compare modes only on the same index.

**That the earlier ranks held is the expected outcome, not evidence the cleanup was unnecessary**:

- The contamination had **not happened yet**. The working notes were one ingest away from entering
  the corpus, not already in it. What the fix bought is that they now *cannot* be — `public-demo` is
  rooted at `docs/corpus/`, and `check_fixture` **raises** on an unexpected source rather than
  warning.
- The dropped chunks were **never going to move a bm25 baseline.** A 2-character folio is noise to a
  keyword index. It becomes a problem as a **unit vector competing on cosine**, which is step 2
  onward. Cleaning it before the comparison is the point; expecting the lexical number to shift was
  never the claim.

## Baseline — `lexical` (FTS5 bm25), 1 Jan 2027, on the rebuilt index

Index at time of measurement: **6 sources, 553 chunks**. `k` = 5.

| query | lexical rank |
|---|---|
| `chunk-or-and` | **miss** |
| `chunk-size` | 3 |
| `chunk-determinism` | 1 |
| `licence-free-redistribution` | 1 |
| `licence-withdrawn` | 1 |
| `licence-images` | 2 |
| `licence-as-is` | 4 |
| `reg-claude-code` | 1 |
| `reg-no-client` | 1 |
| `reg-interpreter` | 1 |
| `vs-transitions` | 1 |
| `vs-home-examples` | 4 |
| `nsp-established` | 1 |
| `nsp-scope` | 1 |
| `nsp-emerging` | **miss** |

| mode | answered | hit@1 | hit@5 | MRR | median ms | mean ms | max ms |
|---|---|---|---|---|---|---|---|
| **lexical** | 13/15 | 0.600 | 0.867 | 0.689 | 2.1 | 2.9 | 8.3 |

`k` = 5 · db `kb.sqlite` · queries `queries.json`
Warm-up call excluded from the timings above: lexical 18.6ms.

**Ranks are deterministic; timings are not.** Across repeated runs the ranks and all three quality
figures reproduce exactly, while the median moves by about ±1 ms and `ms_max` by several ms — SQLite
page cache and OS scheduling. **Compare modes on the quality figures; treat the timings as an order
of magnitude, not a measurement.** The warm-up call uses a query deliberately outside the set, so no
real query runs against a cache the others lack.

### Reading this honestly

**0.600 hit@1 and 0.689 MRR is the number to beat.** It is not a weak baseline — bm25 answered 13
of 15, and at a **2 ms median** it is roughly three orders of magnitude cheaper than anything
involving a neural encoder. Semantic retrieval has to earn its place against that, not against a
strawman.

**Part of why it scores well is a quirk worth naming:** `fts_query()` at `store.py:130` joins
tokens with **`OR`**, not `AND`. That makes bm25 recall-heavy — a query only needs to share one
token with a chunk to be considered. It inflates hit@5 relative to an `AND` retriever, and it means
some of what later looks like "semantic wins" may really be "OR did not help here".

**The two misses are both paraphrase-shaped, which is the honest headroom:**

| query | why it missed |
|---|---|
| `chunk-or-and` | asks *why* OR is used rather than AND. The words `or` and `and` are stopword-like noise to bm25 — the question is almost pure paraphrase |
| `nsp-emerging` | asks what "emerging rather than established" *means*. The terms appear throughout 434 chunks, so bm25 has no discriminating signal |

**Prediction, recorded now so it can be wrong later:** semantic should recover both of these, and
should lose somewhere bm25 currently wins at rank 1 — most likely `reg-interpreter`, which turns on
the exact token `python`. **If semantic wins everything, suspect the query set, not the model.**

---

## All three modes, 1 Jan 2027, same index, same questions, `k` = 5

| query | lexical | semantic | hybrid |
|---|---|---|---|
| `chunk-or-and` | **miss** | 1 | **miss** |
| `chunk-size` | 3 | 1 | 1 |
| `chunk-determinism` | 1 | 1 | 1 |
| `licence-free-redistribution` | 1 | 1 | 1 |
| `licence-withdrawn` | 1 | 1 | 1 |
| `licence-images` | 2 | 1 | 1 |
| `licence-as-is` | 4 | 1 | 1 |
| `reg-claude-code` | 1 | 1 | 1 |
| `reg-no-client` | 1 | **miss** | 1 |
| `reg-interpreter` | 1 | 1 | 1 |
| `vs-transitions` | 1 | 1 | 1 |
| `vs-home-examples` | 4 | 1 | 1 |
| `nsp-established` | 1 | 1 | 1 |
| `nsp-scope` | 1 | 1 | 1 |
| `nsp-emerging` | **miss** | 1 | 1 |

| mode | answered | hit@1 | hit@5 | MRR | median ms | mean ms | max ms |
|---|---|---|---|---|---|---|---|
| **lexical** | 13/15 | 0.600 | 0.867 | 0.689 | 4.3 | 6.3 | 17.6 |
| **semantic** | 14/15 | 0.933 | 0.933 | 0.933 | 23.6 | 24.6 | 30.3 |
| **hybrid** | 14/15 | 0.933 | 0.933 | 0.933 | 29.4 | 29.7 | 35.7 |

Index: 6 sources, 553 chunks, 553 vectors, CPU. The lexical ranks reproduce the baseline exactly. Timings
include turning the question into a vector, and are one run. **Loading the model is excluded, and took
122 s in this run** (52 s in another): the first search by meaning pays that.

### What it shows

- **Semantic and hybrid tie** on every quality figure, and both beat lexical: MRR 0.933 against 0.689.
- **They miss different questions.** Semantic misses `reg-no-client`, which lexical gets first. Hybrid misses
  `chunk-or-and`, which semantic gets first: the keyword half pushes it out of the top five.
- **Hybrid is never worse than lexical** on any of the 15. Semantic is, once.

### The prediction, checked

Semantic did recover both lexical misses. It did lose a question lexical wins, but **not the one
predicted**: `reg-no-client`, not `reg-interpreter`.

### What it does not show

- **15 questions is a small set.** One question moves hit@5 by 0.067, so a tie here is not proof that the two
  are equal.
- **A rank is for the right document, not the right passage.** 432 of the 553 chunks are one document, so its
  three questions are easier to score on.
- The fusion constant (60) was taken from the published method and not tuned here. Tuning it on these 15
  questions would make the figures meaningless.

## After the cut-off: hybrid 15/15, and why not to quote it

The server needed a rule for "the corpus does not cover this", because something is always nearest in meaning.
`hybrid` now ignores chunks with a similarity below **0.30** (`MIN_SIMILARITY` in `store.py`). Re-run the same
day: lexical and semantic unchanged, **hybrid 15/15, MRR 1.000**. `chunk-or-and` went from a miss to 1st.

**The cut-off was chosen after looking at these 15 questions**, along with 15 off-topic ones, so this run is
not an independent test. **Quote 0.933, from the run before the cut-off existed.** A fair figure for the
current code needs new questions written without looking at their scores.

| what was measured | best similarity |
|---|---|
| 15 off-topic questions | 0.128 to 0.295 |
| 13 of the 15 test questions | 0.329 to 0.779 |
| `reg-claude-code`, `reg-no-client` | 0.243, 0.197: lexical ranks both 1st |

Lexical returned something for **all 15** off-topic questions, because words are joined with `OR` (item 72 in
`CODE-IMPROVEMENTS.md`). So `hybrid` still seldom says "not covered" for a full sentence.

## CPU against GPU, 1 Jan 2027

Laptop RTX 4070 (8 GB), torch 2.16.0+cu132, half precision, batch 128; CPU with 4 threads, batch 32. Same 553
chunks, on copies of the index. Medians, with the range in brackets. Loading is not included.

| making vectors | CPU | GPU | GPU is |
|---|---|---|---|
| 553 chunks, **mains power** | 8.6 s, 64 chunks/s (59 to 69) | 0.25 s, 2,207 chunks/s (845 to 2,300) | about 34 times faster |
| 5,530 chunks (the same ones, ten times), mains | not measured | 2.2 s, 2,520 chunks/s (2,416 to 2,635) | |
| 553 chunks, earlier, **probably on battery** | 10.0 s, 55 chunks/s | 0.9 to 1.7 s, 321 to 624 chunks/s | 6 to 11 times faster |
| one question, same earlier run | 26 ms | 7 ms | about 4 times faster |

- **How it was timed:** one process, one warm-up question to load the model, then whole passes over the chunks. On
  mains, 4 CPU and 16 GPU passes, taken in turns. The ten-times row is 3 passes. Earlier, 3 CPU and 7 to 10 GPU.
- **On mains the GPU held about 2,600 MHz**, drawing 55 to 80 W. The earlier runs were several times slower and
  erratic. The power source was not recorded at the time; the laptop had been on battery. Measure on mains.
- **Loading the packages and model took 50 to 120 s either way**, far longer than making 553 vectors. At this size
  the GPU saves about 8 s of a run that takes one to two minutes. It matters for many thousands of chunks.
- Peak GPU memory 334 MiB at batch 128.

**Same results?** `tests/test_gpu_parity.py`, 32 passed. Hybrid, which the server uses: the same five chunks in the
same order for all 15 questions. Semantic: one difference, the top two chunks of `nsp-scope` swapped. They score
0.573834 and 0.573786, and half precision moves scores by up to 0.00035. Full precision on the GPU gave the CPU's
order every time.

---

Reproduce with:

```sh
./.venv/bin/python tools/compare_retrieval.py --mode lexical --mode semantic --mode hybrid
```

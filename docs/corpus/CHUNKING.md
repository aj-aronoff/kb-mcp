# Chunking strategy

## The invariant everything rests on

A chunk is a half-open span `[char_start, char_end)` into the **normalised**
document text. Chunks are produced by choosing spans, never by concatenating
strings, so this always holds:

```python
chunk.text == normalise(document)[chunk.char_start:chunk.char_end]
```

That is what makes provenance checkable rather than asserted. Given the document
and the offsets, any chunk can be re-derived and compared. `tests/test_chunking.py`
checks it on every chunk of a multi-paragraph document.

Normalisation therefore happens **once**, before any offset exists: line endings
unified, trailing spaces dropped, runs of three or more blank lines collapsed to
two, non-breaking spaces replaced. Re-normalising later would silently
invalidate every stored offset.

## How boundaries are chosen

1. **Paragraphs first.** Paragraphs are grouped greedily until adding the next
   would exceed the target. A chunk ends at a blank line wherever it can,
   because a paragraph boundary is a real semantic boundary and a character
   count is not.
2. **Sentences as fallback.** A paragraph longer than the target is divided at
   sentence boundaries.
3. **Words, then a hard split.** A sentence longer than the target is cut at the
   last space in range, and if there is no usable space — a long identifier, a
   table, a run of punctuation — it is hard split. Something has to give, and a
   hard split is better than an unbounded chunk.

## Overlap

The next chunk starts up to `overlap` characters **before** the previous chunk
ended, then moves **forward** to the next sentence or word boundary so a chunk
never opens mid-word. Consecutive chunks therefore overlap in the source:
`char_start` of chunk *n+1* is less than `char_end` of chunk *n*. That is
intended — it stops an answer being lost because it straddled a boundary.

## Size guarantee

**No chunk exceeds `target + overlap`.** The span a chunk is grouped from never
exceeds `target`; overlap then extends it backwards by up to `overlap` more.
Callers sizing a context budget should use the sum.

Two bugs were caught here by tests rather than by reading:

- Merging a short trailing chunk into its predecessor ignored the size cap, so a
  tail shorter than `minimum` could produce a chunk larger than `target` even
  with `overlap=0`. The merge is now skipped when it would breach the cap — a
  slightly short final chunk is harmless, an oversized one breaks the contract.
- The first version of the regression test asserted `<= target`, which is simply
  the wrong guarantee once overlap is non-zero. The test was wrong, not the code.

## Defaults, and why

| Parameter | Default | Reasoning |
|---|---|---|
| `target` | 800 chars | Large enough to hold a complete idea in prose, small enough that several hits fit in a context window alongside an answer. |
| `overlap` | 150 chars | Roughly one or two sentences — enough to carry a straddled claim without materially inflating the index. |
| `minimum` | 120 chars | Below this a trailing chunk is usually a heading or a fragment, worth merging when the cap allows. |
| `floor` | 25 chars | A chunk shorter than this (on *stripped* length), **shaped like a page number**, **and leading its page** is **dropped**, not merged. All three conditions are required. On the real corpus exactly two chunks qualify, both 2-character page numbers — and every floor from 3 to 121 drops those same two and nothing else, so the constant is a judgement about what a page number looks like, not a threshold the data chose. |

These are arguments, not constants: `--target` and `--overlap` on the ingest CLI
change them, and `chunk_id` is a content hash, so re-ingesting with different
values produces different chunks rather than silently mixing two strategies.

## Runts: merged at the tail, dropped at the head

The trailing merge above is **one-sided by necessity**, and understanding why is
the difference between fixing this and appearing to.

A runt at the *head* of a page — a page number, almost always — cannot be relied
on to merge forward. The grouper already attempts it and abandons the attempt
when the combined span would exceed `target`, so whether a forward merge
succeeds depends on where the successor's boundary happens to land. Both
outcomes are real, measured on `"28"` followed by one long paragraph:

| successor built from | merged span | a forward merge would |
|---|---|---|
| 5-character words (the real corpus) | 803 vs target 800 | be **refused** |
| 9-character words | 796 vs target 800 | **succeed** |

So mirroring the trailing merge would repair some runts and silently miss
others, with nothing in the output distinguishing the two. **That unreliability
is the argument for `floor`, not the cap itself.**

`floor` therefore **drops** such a chunk rather than merging it. Dropping moves
no other span, so **every surviving chunk id is byte-identical** — the cleanup is
auditable rather than a reshuffle.

### The invariant: three conditions, all required

A chunk is dropped only when **all three** of these hold:

1. it is **sub-floor** — shorter than `floor`, on stripped length
2. it is **shaped like a page number** — one to three digits, bare or
   decorated on both sides (`- 12 -`, `[7]`) — so a drop can never cost a word, a
   date, a fraction or a code
3. it is the **first span of the call** — the head of the page

An earlier condition 2 was only "contains no letter", and it deleted dates such as
`2027-01-01`. Four digits are kept on purpose: a year or a numeric reason code is
likelier than a page past 999.

Condition 3 exists because a short number in the *middle* of a page may be content.
With `overlap=0` — permitted, and reachable as `ingest --overlap 0` — such a chunk
was once deleted and covered by nothing:

| input | `overlap=0` | `overlap=150` |
|---|---|---|
| a long paragraph, then `2059`, then another long paragraph | `2059` is in **no** chunk | `2059` survives |

A corpus carrying numeric reason codes or one-cell table rows would lose them,
and which way it went depended on a flag nobody connects to chunk contents.

A page number at the **tail** is usually merged backward into its predecessor.
When that merge would exceed `target` it is refused, and overlap then gives the
tail some preceding text. Only at `overlap=0` can a bare trailing number become
its own chunk, and it is **kept on purpose**: it may be content, such as the last
cell of a table, and losing content is worse than indexing noise. No such chunk
occurs in the three corpus PDFs at either overlap setting.

Ingest applies the floor to **paginated documents only**. A Markdown or text note
has no page numbers, so a date or number on its first line is content and stays.

That bluntness is deliberate, and three subtler rules were tried and abandoned
first. The obvious one — *drop a sub-floor chunk if it leads, or if `overlap`
covers it* — rests on the claim that the loss is "one character of a page
number". **The claim is false in both halves**, because overlap clamps a
successor's start to `previous_start + 1` and then snaps it forward to a word
boundary:

| input | what was lost |
|---|---|
| `Recovery Point Objective` before a long paragraph | the whole word **`Recovery`** |
| a >`target` paragraph before a short `Appendix B` heading | **`Appendix`**, at shipped defaults |

The second row also shows that `overlap > 0` does **not** prove the successor
covers an interior runt.

This was not hypothetical. Of six chunks the earlier rule dropped from this
repository's own research corpus, **four were alphabetic headings** of one or two
words; only the two all-digit folios should have gone.

A roman-numeral folio such as `iv.` therefore survives, as a three-character
chunk: the cost
of keeping a little noise is bounded and visible, and the cost of being clever
was a heading disappearing from a searchable index.

Two further rules bound the drop:

- **A document is never left with no chunks.** If dropping page numbers would
  empty it, nothing is dropped. This protects the *document*, not each page: a
  page holding nothing but its folio is exactly what `floor` exists to remove.
- **Every chunking argument is validated by the CLI before the store is
  touched** — `target`, `overlap`, `floor` (`0 <= floor < target`) and
  `minimum`. An unvalidated floor above `target` once kept every chunk, the
  opposite of its name. A later version validated only `floor` and `minimum`,
  so `--target 100` against the default overlap of 150 still failed *inside*
  the chunker, after the first document's chunks had already been deleted —
  leaving one source row holding zero chunks. Nothing the chunker can reject
  now reaches it from the CLI.

What `floor` does **not** do is clean the extraction. The chunk following a
dropped page number still begins with that number's last character, because
overlap pulled it in. That is noise to both bm25 and cosine and is left alone
deliberately; stripping page headers needs heuristics that cannot tell a folio
from a section number, and it would shift every offset on every page.

## Known limitation, stated rather than hidden

Sentence splitting is regex-based and will mis-split on abbreviations such as
"Dr." or "e.g.". For retrieval the cost is very low — a boundary one sentence
early is not a wrong answer — and the alternative is a sentence-segmentation
dependency this project does not need. If that changes, the fix is local to
`_SENTENCE_END` in `chunking.py`.

## Retrieval, and why OR rather than AND

FTS5's MATCH grammar raises on unbalanced quotes, bare operators and
punctuation, so user text is tokenised to word characters, each token quoted,
and the tokens joined with `OR`.

`OR` is a deliberate recall choice for a small corpus. `bm25()` already ranks
chunks matching more of the query higher, so `AND` would mostly discard usable
answers rather than improve precision. The trade-off is worth revisiting if the
corpus grows by an order of magnitude.

bm25 scores are **not** rounded for display. The magnitude is not meaningful on
its own: bm25 weights each term by inverse document frequency, so on a small
corpus where most chunks match, correct scores can be of the order of `1e-6`. An
early version rounded to four decimal places and reported every hit as `0.0`.
Only the ordering carries meaning, which is why the server returns a 1-based
`rank` alongside the score.

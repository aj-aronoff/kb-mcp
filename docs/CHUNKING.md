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

These are arguments, not constants: `--target` and `--overlap` on the ingest CLI
change them, and `chunk_id` is a content hash, so re-ingesting with different
values produces different chunks rather than silently mixing two strategies.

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

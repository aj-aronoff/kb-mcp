# Phase 4 — the semantic layer

**Written 1 Jan 2027, to be worked on Friday.** Phases 0–3 are done and committed: the chunker, the
FTS5 store, a working MCP server, the `--fetch` path, per-call timing, and the licence position.
This phase adds embeddings **behind the existing `Store` interface**, so `server.py` does not change.

---

## STEPS 1 AND 10 ARE DONE — the baseline is measured on CLEAN data

**The first baseline was discarded and re-measured.** A. J. chose not to measure against an index
with two known defects, which reversed the plan's own ordering: step 10's chunker fix was folded into
step 1, so there was **one rebuild and one baseline instead of two**.

```
index: 6 sources, 553 chunks   (two 2-character folios dropped; 546 -> 545 -> 550 -> 554 -> 553)

lexical (FTS5 bm25)   13/15 answered   hit@1 0.600   hit@5 0.867   MRR 0.689
                      median 2.1 ms    (warm-up 9.6 ms, excluded)
```

**Measured four times. One rank moved, in the last run:** `licence-as-is` went from 3 to 4, because an
edited passage of `CHUNKING.md`, itself in the index, now ranks above it. The third run
happened because the first cleanup was itself wrong: a review found the chunk filter was deleting
**alphabetic headings**, four of the six chunks it removed. It was rewritten around one invariant —
**no chunk containing a letter is ever dropped** — and the index rebuilt.

That the first three agreed is the expected result, not evidence the cleanup was pointless: the contamination
had not happened yet (the notes were one ingest away), and a 2-character folio is noise to bm25,
becoming a problem only as a unit vector competing on cosine. **An unchanged number and a
trustworthy number are two different facts.** See `RETRIEVAL-COMPARISON.md`.

**What the cleanup actually bought:** `public-demo` is rooted at `docs/corpus/` so working notes
*cannot* leak in, and `check_fixture` now **raises** on an unexpected source instead of warning.

## The original step 1 — the harness, written before any embedding code

```
lexical (FTS5 bm25)   13/15 answered   hit@1 0.600   hit@5 0.867   MRR 0.689
                      median 2.5 ms    (warm-up 18.7 ms, excluded)
```

Harness `tools/compare_retrieval.py` (372 lines), query set `tests/queries.json` (15 fixed queries),
tests `tests/test_compare_retrieval.py` (27). Full suite **100 passed** (73 pre-existing + 27 new).
The baseline is **identical before and after** the review fixes, so those fixes did not move the
measurement.

**This is not a weak baseline.** bm25 answered 13 of 15 at ~2.5 ms. Semantic must beat *that*, not a
strawman. The two misses — `chunk-or-and` and `nsp-emerging` — are both paraphrase-shaped, which is
the honest headroom. Figures and the recorded prediction: `docs/RETRIEVAL-COMPARISON.md`.

**The per-step review is now ENFORCED.** `~/.claude/hooks/code-review-gate.py` (PreToolUse/Bash,
registered 1 Jan 2027, verified firing) **denies** a Bash command that would execute an edited `.py`,
`.ksh` or `.sh` until `/code-review` has run. `pytest` and `ksh -n` warn instead of blocking;
**reading is never blocked**, because reading the file is how the review happens. A dry-run flag is
*not* a bypass — `mqfailover.ksh -d` is exactly what let the `grep -c` defect look fine on
31 Dec 2026.

---

## What is already true — verified 1 Jan 2027, not assumed

Do not re-derive these. They were measured on this machine.

| | |
|---|---|
| venv | `MCP-server/.venv`, **Python 3.14.4** (not 3.15.2 — the original plan was wrong) |
| installed | `faiss-cpu 1.16.1`, `sentence-transformers 6.3.0`, `torch 2.16.0+cpu`, `numpy 2.6.0` |
| GPU | **present** — NVIDIA GeForce RTX 4070 Laptop, **8188 MiB**, compute 8.9, driver 610.74 |
| torch/CUDA | **CPU-only by choice** — `torch.cuda.is_available()` is `False`, zero nvidia packages |
| model | `sentence-transformers/all-MiniLM-L6-v2`, **384 dimensions**, pre-cached in `~/.cache/huggingface` |
| index | `data/kb.sqlite` — **6 sources, 553 chunks** |

Chunk counts per source: `nsp2-findings` 434 · `visual-supports-tool-kit` 39 · `visual-supports-vkc`
32 · `LICENCE-ANALYSIS` 30 · `CHUNKING.md` 8 · `MCP-REGISTRATION` 3.

**553 chunks is small.** At 384 dimensions that is a 553 × 384 float32 matrix — about **829 KiB**.
That matters for the design: see "Which FAISS index" below.

**Why `torch` CPU-only was installed first:** `pip install sentence-transformers` on its own pulls
`cuda-toolkit`, `nvidia-cublas`, `nvidia-cuda-nvrtc` and a dozen more — multiple GB of GPU
libraries. Installing `torch` from the CPU index first makes the dependency already satisfied.
**If this venv is ever rebuilt, do it in that order again.**

**Correction, 1 Jan 2027:** an earlier draft of this file said the CPU-only install was chosen
because this is "a box with no GPU". **That was wrong.** There is a GPU — see the table above. The
CPU-only install is still the right call for this corpus, but for a different reason, and the
reason matters: see "Device" below. *Checked by running `nvidia-smi`, not assumed.*

---

## The rule that governs this phase

**Licence rules still apply, unchanged.** Embeddings are derived from the text, so:

- The FAISS index file goes in `data/`, which is **gitignored**. Never commit it.
- Never print a passage while testing. **Counts, scores and chunk ids only.**
- The `licensed` and `fetched` corpora stay out of anything published. `public-demo` is the only
  corpus a reader of the repo can rebuild.

---

## Device: CPU by default, GPU behind a flag

**Default is CPU. The GPU is opt-in and must stay opt-in.** A.J. asked for the flag on 1 Jan 2027;
the default-off half of that request is the important half.

### The flag

One setting, read in one place, threaded nowhere else:

| | |
|---|---|
| env var | `KB_GPU=1` |
| CLI | `ingest.py --gpu` |
| default | **off** — CPU |
| resolution order | explicit argument > env var > default off |

**`--gpu` must fail loudly, not fall back silently.** If `KB_GPU=1` is set and
`torch.cuda.is_available()` is `False`, raise with the reason — "asked for GPU, torch is
`2.16.0+cpu`, reinstall from the CUDA index". A silent downgrade to CPU is the
`set_recovery_enabled` failure all over again: the thing you asked for did not happen and the run
reported success. **Verify the result, never the exit code** — CLAUDE.md §7.

### What actually changes with the device, and what does not

This was checked on 1 Jan 2027 by loading the model and reading its config, not assumed:

```
sentence_bert_config.json   max_seq_length          256   <- shipped with the model, read from disk
config.json                 max_position_embeddings 512   <- the architecture's hard ceiling
SentenceTransformer(device='cpu').max_seq_length    256
```

**`max_seq_length` is NOT device-dependent.** It is 256 because the model was distilled at 256, and
that value is read from a JSON file that ships with the weights. The architecture caps at 512 on any
device. Raising it to 512 on a GPU would not improve anything — the model has no training signal
past 256, so longer inputs get *worse* embeddings, not better ones. **Do not key `max_seq_length` to
the device.** It is a model fact.

What *is* device-dependent:

| knob | CPU | GPU | why |
|---|---|---|---|
| `batch_size` | 32 | 128 | VRAM is the constraint; 8 GB takes 128 × 256 tokens at 384 dims easily |
| precision | fp32 | fp16 | Ada has fp16 tensor cores; on CPU fp16 is *slower*, not faster |
| `torch.set_num_threads` | leave default | n/a | overriding it has hurt more often than helped |

So the device profile is a **small dataclass**, and `max_seq_length` sits in it as an explicit,
device-independent constant with the 512 ceiling documented beside it:

```python
@dataclass(frozen=True)
class DeviceProfile:
    device: str            # "cpu" | "cuda"
    batch_size: int        # 32 | 128
    fp16: bool             # False | True
    max_seq_length: int = 256   # model fact, NOT device-dependent. Ceiling 512 (BERT positions).

    @classmethod
    def resolve(cls, want_gpu: bool | None = None) -> "DeviceProfile":
        ...  # raises if want_gpu and not torch.cuda.is_available()
```

### Both paths get written, both paths get tested

Every function that touches the model takes the profile; none of them branch on `torch.cuda`
themselves. **One branch, at resolve time.** That is what makes the CPU path testable without a GPU
and the GPU path testable without rewriting anything.

**The parity test is the one that matters** (step 9): encode the same corpus on both devices and
assert the *ranking* is identical for the query set. fp16 will not give bit-identical vectors — it
is not supposed to — so assert on **retrieved chunk ids and their order**, not on float equality.
If the ranking differs, fp16 is costing recall and the GPU path needs fp32.

### Why CPU is still the default for this corpus

553 chunks × 384 dims is **829 KiB**. The model loads in 12.9 s and encodes two sentences in 0.177 s,
so a full index build is dominated by process startup, not by arithmetic. A GPU makes a
already-instant thing instant. It also adds several GB of `nvidia-*` wheels and a second failure
mode — driver/runtime mismatch — on the day the goal is working retrieval.

**Where the 4070 would genuinely earn its place, none of it this phase:** running a quantized 7–8B
model locally for grounded generation; LoRA fine-tuning (which would turn a course completion into
something actually run); or a corpus one to two orders of magnitude larger.

---

## Design: where vectors plug in

`Store.search()` today returns `list[SearchHit]` ordered by `-bm25(chunks_fts)`. `server.py` calls it
and never sees SQL. **That boundary is the whole reason this phase is cheap** — keep it.

```
Store.search(query, k, corpus, source_id)          ← signature does NOT change
   ├── _search_lexical()   FTS5 + bm25             ← today's body, moved
   ├── _search_semantic()  FAISS + MiniLM          ← new
   └── _fuse()             reciprocal-rank fusion  ← new
```

Add one keyword-only argument with a default that preserves today's behaviour:

```python
def search(self, query, *, k=5, corpus=None, source_id=None, mode="hybrid")
```

`mode` in `{"lexical", "semantic", "hybrid"}`. **Default `hybrid` only after the comparison in step 6
says it is better** — until then default `lexical`, so a regression cannot ship silently.

### Which FAISS index

**`IndexFlatIP` on L2-normalised vectors.** Exact search, no training, no parameters.

At 553 chunks an approximate index (`IVFFlat`, `HNSW`) is **actively wrong**: it trades exactness for
speed you do not need at this size, and `IndexIVFFlat` requires a training step that wants far more
vectors than this corpus has. Approximate indexing starts earning its keep
around 10⁵–10⁶ vectors.

Normalise and use inner product, which then **equals cosine similarity**. Do not use `IndexFlatL2`
and then talk about cosine — they are not the same thing unless you normalise.

### Mapping FAISS ids back to chunks

**Built differently, 1 Jan 2027:** the vector itself is stored beside its `chunk_id`, in the same database,
so there is no `rowpos` to keep in step with a second file. The SQL below is the earlier design; the real
schema is in `vectors.py`.

FAISS returns **row positions**, not your ids. Store the mapping explicitly — do not rely on
insertion order matching a `SELECT` without `ORDER BY`:

```sql
CREATE TABLE IF NOT EXISTS embeddings (
    rowpos     INTEGER PRIMARY KEY,   -- position in the FAISS index
    chunk_id   TEXT NOT NULL UNIQUE REFERENCES chunks(chunk_id),
    model      TEXT NOT NULL,         -- 'all-MiniLM-L6-v2'
    dim        INTEGER NOT NULL       -- 384
);
```

`model` and `dim` are in the table on purpose: **an index built with a different model is silently
meaningless**, and this lets the loader refuse rather than return nonsense.

### The filter problem — read this before writing `_search_semantic`

**Built differently, 1 Jan 2027:** `search_semantic` ranks all the vectors and filters afterwards. That is
simpler than `k * 5`, cannot under-return, and takes under a millisecond at this size.

`search()` accepts `corpus` and `source_id` filters. FTS5 applies them in SQL. **FAISS cannot** — it
knows nothing about your metadata. Two options:

1. **Over-fetch then filter** — ask FAISS for `k * 5`, drop what fails the filter, take `k`. Simple;
   can under-return when a filter is narrow.
2. **`IDSelector`** — FAISS can restrict a search to a set of ids.

**Start with option 1 and a documented `k * 5`.** At 553 chunks the cost is nil. Write the test that
proves a narrow filter still returns `k` results where `k` exist — that is the case option 1 gets
wrong, and it should fail loudly rather than quietly return three hits for `k=5`.

---

## The corpus leaks into itself — found 1 Jan 2027, and it blocks step 4

**`public-demo` is rooted at `docs/`, and this file's own siblings now live there.**
`sources.py:115` sets `CorpusSpec(directory="docs")`; `ingest.py:51-58` `rglob`s every file whose
suffix is in `SUPPORTED_SUFFIXES` (`.pdf .md .txt .markdown`).

**It is not only `--rebuild`.** `ingest_corpus` calls `replace_source` for *every file it walks*, so
**any** `ingest --corpus public-demo` adds `PHASE-4-SEMANTIC.md`, `CODE-IMPROVEMENTS.md` and
`RETRIEVAL-COMPARISON.md` as corpus sources — **6 → 9** — and the baseline moves for a reason that
has nothing to do with retrieval. They discuss chunking and licences, the exact topics the `chunk-*`
and `licence-*` queries probe. `PHASE-4-SEMANTIC.html` is safe only because `.html` is not a
supported suffix.

**And `--rebuild` deletes the WHOLE database** (`args.db.unlink()`), not one corpus. Verified
recoverable: all three source PDFs are on disk (`corpus/licensed` 2 files, `corpus/fetched` 1 file),
so a rebuild needs **no network**.

**Decision (A.J., 1 Jan 2027): point `public-demo` at `docs/corpus/`** and move the three real corpus
documents there, so a working document can never leak in again. That is **step 1**, and it costs one
controlled rebuild plus new source ids — which is why the baseline is re-measured immediately after.

A half-measure is already in place: `check_fixture()` **raises** when an expected source is missing
and also when the index holds sources no query expects. That makes the contamination visible
rather than silent; it does not prevent it.

---

## The 2-character chunks: a precise diagnosis, not "a pdftotext artifact"

**The minimum guard is one-sided.** Measured 1 Jan 2027:

```
page 28  ordinals 133..143   lengths [2, 803, 944, 373, 569, 882, ...]
page 30  ordinals 152..163   lengths [2, 803, 939, 334, 880, 936, ...]
```

The 2-char chunk is the **first** chunk on its page, not the last. `chunking.py:245` merges only a
sub-minimum **trailing** chunk (`last_end - last_start < minimum`). A short **leading** chunk —
exactly what a page header or page number produces — is never merged. **`DEFAULT_MIN` is already
120**, so tuning it would change nothing. The fix is to merge a sub-minimum leading chunk *forward*,
mirroring the trailing case. That is **step 10**, deliberately after the comparison, because it
changes chunk ids.

---

## Steps

Each ends with **`/code-review`** — now **enforced by the gate**, not optional. Findings that are
real but out of scope go to `docs/CODE-IMPROVEMENTS.md` rather than being fixed inline.

- [x] **1. DONE — closed the corpus boundary and re-baselined.** Create `docs/corpus/`; move `CHUNKING.md`,
  `LICENCE-ANALYSIS.md` and `MCP-REGISTRATION.md` into it; point `sources.py`'s `public-demo`
  `CorpusSpec(directory=...)` there. Rebuild all three corpora **from the local PDFs — no network**.
  Then re-measure: source ids change, so `queries.json`'s `expected` values and
  `RETRIEVAL-COMPARISON.md` are updated in the same step. **The old baseline is not comparable across
  this change** — say so rather than quietly reusing the numbers.
  Verify: 6 sources, chunk count within a chunk or two of 553, `check_fixture` reports **no
  unexpected sources**.

- [x] **2. `embed.py` — `DeviceProfile` + lazy model wrapper.** `encode_chunks` (batched),
  `encode_query` (single); **normalise in both**. `resolve()` defaults to CPU and **raises rather
  than downgrading**. The only file that consults `torch.cuda`.
  Verify: shape `(2, 384)`, norms 1.0, CPU default, **and that it raises** when GPU is demanded.
  **Done 1 Jan 2027:** 60 fast tests, 11 with the real model, last review clean. Error-message items 58, 60
  and 61 in `CODE-IMPROVEMENTS.md` are open. **For step 3:** leave out the chunks `problems()` lists, and
  report them.

- [x] **3. `vectors.py` — build, store and load the vectors.** They go in the same SQLite file as the
  chunks, **in one transaction**; there is no separate `data/kb.faiss`. FAISS searches a copy in memory.
  `load()` refuses vectors that are out of date, damaged, or from another model. Chunks the model cannot
  use are left out and reported, as is the count over the model's limit (3 today).
  Verify: every chunk is either indexed or reported, on a copy of the real index.
  **Done 1 Jan 2027:** 553 of 553 indexed, none left out, 3 over the limit. 34 fast tests, 1 with the real
  model. Single run on this laptop: build 9.4 s, load 271 ms (first use), search 0.03 ms.

- [x] **4. `ingest.py --embed` / `--gpu`.** **`--embed` must NOT re-walk the corpus directory** — it
  reads chunks already in the database. That is what stops step 1's fix from being undone.
  **Hold `_only_ingest` for the whole build**, or a `--rebuild` can discard the new vectors. It must work
  **without `--corpus`**, because the errors in `vectors.py` tell people to run exactly that; test it.
  Verify: counts only; `device=cpu` printed so the default is *visible*; `--gpu` either uses the GPU
  or **fails with the reason** (today it must fail — that failure is the test).

  **Done 1 Jan 2027:** run on the real index: 553 of 553 on the CPU, 65 s in all, chunks unchanged. Full
  suite 426 passed. `--embed` runs alone, never with `--corpus`. Five older indexing problems were logged
  (62 to 66 in `CODE-IMPROVEMENTS.md`); none shows in this index.

- [x] **5. `Store.search_semantic`.** Takes the question's vector. Ranks **every** chunk and then filters,
  so a narrow filter still returns `k` results where `k` exist. Refuses missing or out-of-date vectors.
  **Done 1 Jan 2027:** last review clean apart from one line of documentation, since added. Full suite 451
  passed, 1 real-model test. On a copy of the real index: 2.4 ms a search. Nothing calls it yet; the server
  still searches by keyword.

- [x] **6. `_fuse` — reciprocal-rank fusion.** `score = Σ 1/(60 + rank)`; comment the 60 with its
  reason. **RRF needs no score calibration**, which is why it suits fusing bm25 with cosine — the two
  are not on a comparable scale.

- [x] **7. Re-run the harness across all three modes**, same queries and same `k`. Append beside the
  baseline. **Recorded prediction:** semantic recovers `chunk-or-and` and `nsp-emerging` and *loses*
  `reg-interpreter`. **If semantic wins everything, suspect the query set.** Read with care:
  `fts_query()` joins tokens with `OR`, so bm25 is recall-heavy and some apparent semantic wins may
  be OR behaviour.

  **Done 1 Jan 2027:** semantic and hybrid tie at 14/15, MRR 0.933, against lexical 13/15 and 0.689. Hybrid
  is never worse than lexical on any question. Semantic lost `reg-no-client`, not the one predicted. See
  `RETRIEVAL-COMPARISON.md`.

- [x] **8. Flip the default to `hybrid`** only if step 7 supports it. If not, say so and leave it. A
  silent regression is worse than a phase that ends honestly at `lexical`.

  **Done 1 Jan 2027:** the server uses `hybrid`. The model loads once, in the background; until it is ready,
  or if it cannot be used, search is by words and every result says so (`search_mode`, `search_note`).
  `KB_MCP_SEARCH=lexical` turns it off. Chunks below 0.30 similarity are ignored. Full suite 498 passed, and a
  real-server test. Loading takes 2 to 4 minutes here, mostly reading packages from the Windows drive.

- [x] **9. Device parity check.** `tests/test_gpu_parity.py`, skipped only where torch is CPU-only.
  **Done 1 Jan 2027:** 32 passed on an RTX 4070. Hybrid is identical on both devices. Semantic may swap chunks
  whose scores are within 0.001 of each other, which happened once. About 34 times faster than the CPU on mains
  power; loading still dominates. Figures in `RETRIEVAL-COMPARISON.md`.

- [x] **10. DONE (folded into step 1) — the one-sided minimum in `chunking.py`.** Not a merge: a
  mirror would hit the same `target` cap, but only *sometimes* (803 vs 800 refused with 5-character
  words; **796 vs 800 succeeds** with 9-character words), so it would fix some runts and silently
  miss others. `DEFAULT_FLOOR` **drops** instead — sub-floor **and containing no letter**.
  **A third review found the first version of this deleting real headings:** four of the six chunks
  it removed were one- or two-word headings, because a leading drop costs a *word* (the successor's
  start is clamped and snapped to a word boundary) and `overlap > 0` does not prove coverage. The
  invariant is now **no chunk containing a letter is ever dropped**, brute-forced over 400
  randomised documents. Two chunks drop on the real corpus, both all-digit folios.

---

## Running list of code improvements

`docs/CODE-IMPROVEMENTS.md` — opened 1 Jan 2027, at A.J.'s request.

Anything a review turns up that is **real but not this step's job** goes there with file, line, what
breaks, and the input that breaks it. It is not a wish list and not a style log: the bar is the same
as a review finding.

**It does not arrive pre-populated from Phases 0–3** — those findings were fixed rather than
recorded, which is exactly why this file now exists. What it does already carry, from looking on
1 Jan 2027 rather than remembering: no CI, no `.mcp.json`, the deliberate `IndexFlatIP` and
over-fetch trade-offs, **and two real items found by measuring instead of assuming** — chunk
truncation (**ruled out by character count, and wrongly**: counted in tokens, 3 of 553 chunks are over
the 256 limit, at 259, 266 and 291), and **two chunks that
are 2 characters long** and will be embedded as if they meant something. **Read it before step 1.**

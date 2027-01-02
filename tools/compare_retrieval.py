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

"""Measure retrieval quality against a fixed query set.

Written BEFORE the semantic layer existed, deliberately: a measurement built after
the thing it measures is a measurement you can tune against without noticing.

    python -I tools/compare_retrieval.py --mode lexical
    python -I tools/compare_retrieval.py --mode lexical --mode semantic --mode hybrid

Reports, per mode: the rank at which each query's expected source first appears,
then hit@1, hit@k, MRR and wall-clock timings.

**This script never prints chunk text.** The corpus is licensed; source ids,
chunk ids, ranks and scores are reportable, passages are not. The control is
``REPORTABLE_FIELDS`` plus ``_reportable``, which builds every output row by
whitelist rather than by omission, so adding a field to ``SearchHit`` cannot
leak text by default. ``tests/test_compare_retrieval.py::test_no_corpus_text_in_output``
asserts it end to end.

**The hazard this guards, closed 1 Jan 2027:** ``public-demo`` used to be rooted
at ``docs/`` and ingests every ``*.md`` beneath its root, so this harness's own
reports were about to become corpus documents -- and not only on ``--rebuild``,
because ``ingest_corpus`` registers every file it walks. The root is now
``docs/corpus/``, a structural boundary rather than a remembered one.
``check_fixture`` **raises** when the index holds sources the fixture does not
know about, because a baseline that moves for that reason is not a retrieval
result. See ``CLAUDE.md`` section 1.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kb_mcp.embed import EmbeddingUnavailable  # noqa: E402
from kb_mcp.store import MAX_K, SearchHit, Store, fts_query  # noqa: E402
from kb_mcp.vectors import VectorIndex  # noqa: E402

DEFAULT_DB = ROOT / "data" / "kb.sqlite"
DEFAULT_QUERIES = ROOT / "tests" / "queries.json"

# Ranks are 1-based; "not found" must never behave like a good rank.
NOT_FOUND = None

# A query deliberately outside the set, so warming the SQLite page cache does not
# hand query 1 a hot cache the other queries never see.
WARM_UP_QUERY = "zzz warm up not a corpus term zzz"

# The ONLY SearchHit attributes this tool may put in its output. Whitelist, not
# blacklist: a new field on SearchHit must be added here deliberately, so it
# cannot reach a report by being forgotten. `text` must never appear.
REPORTABLE_FIELDS = ("chunk_id", "source_id", "score")


class FixtureError(RuntimeError):
    """The query fixture disagrees with the index. Not a retrieval result."""


def _reportable(hit: SearchHit) -> dict[str, Any]:
    """Project a hit down to the fields that may be reported. See module docstring."""
    return {name: getattr(hit, name) for name in REPORTABLE_FIELDS}


# ── modes ────────────────────────────────────────────────────────────────────
#
# A mode is a callable. Each names its mode, so a change to the default of
# `Store.search` cannot relabel a column.

def _with_mode(name: str) -> Callable[[Store, str, int], list[SearchHit]]:
    """A function that searches in the mode called ``name``."""
    def run(store: Store, query: str, k: int) -> list[SearchHit]:
        return store.search(query, k=k, mode=name)
    return run


def require_modes(store: Store, modes: Iterable[str]) -> None:
    """Raise if any requested mode has no vectors to use, BEFORE measuring any.

    Checked per mode inside the run, `--mode lexical --mode semantic` measured
    all of lexical and then threw the result away.
    """
    if any(name != "lexical" for name in modes):
        VectorIndex.load(store._db)


MODES: dict[str, Callable[[Store, str, int], list[SearchHit]]] = {
    "lexical": _with_mode("lexical"),
    "semantic": _with_mode("semantic"),
    "hybrid": _with_mode("hybrid"),
}


# ── fixture validation ───────────────────────────────────────────────────────

def load_fixture(path: Path) -> dict[str, Any]:
    """Read and validate the query file, failing with a reason rather than a traceback."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FixtureError(f"cannot read query file {path}: {exc}") from exc
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FixtureError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(spec, dict) or "queries" not in spec:
        raise FixtureError(f"{path} has no top-level 'queries' list")

    queries = spec["queries"]
    if not isinstance(queries, list) or not queries:
        raise FixtureError(f"{path}: 'queries' must be a non-empty list")

    seen: set[str] = set()
    for index, item in enumerate(queries):
        where = f"{path} query #{index}"
        if not isinstance(item, dict):
            raise FixtureError(f"{where}: must be an object")
        for field in ("id", "q", "expected"):
            if field not in item:
                raise FixtureError(f"{where}: missing {field!r}")
        if not isinstance(item["id"], str) or not item["id"]:
            raise FixtureError(f"{where}: 'id' must be a non-empty string")
        # A query with nothing to search for returns nothing, and would be
        # scored as a retrieval miss.
        if not isinstance(item["q"], str) or not fts_query(
            item["q"], skip_common=True
        ):
            raise FixtureError(f"{where}: 'q' must be text with a searchable word, "
                               f"got {item['q']!r}")
        if item["id"] in seen:
            # Duplicate ids silently collapse to one table row while the summary
            # counts both, so the table would under-report without saying so.
            raise FixtureError(f"{where}: duplicate id {item['id']!r}")
        seen.add(item["id"])
        # A bare string is iterable, so set("a:b") would become a set of single
        # characters, match nothing, and score a silent miss.
        if isinstance(item["expected"], str) or not isinstance(item["expected"], list):
            raise FixtureError(
                f"{where}: 'expected' must be a list of source ids, not "
                f"{type(item['expected']).__name__}"
            )
        if not item["expected"]:
            raise FixtureError(f"{where}: 'expected' is empty")
        if not all(isinstance(source, str) and source for source in item["expected"]):
            raise FixtureError(f"{where}: 'expected' must hold non-empty source ids")
    return spec


def check_fixture(store: Store, queries: list[dict[str, Any]],
                  *, allow_extra: bool = False) -> list[str]:
    """Cross-check fixture source ids against the index.

    **Raises in both directions**, which is the point: a baseline is only a
    retrieval result if the index holds exactly the documents the query set
    knows about.

    - An **expected source absent** from the index means every query naming it
      scores 0 for the wrong reason -- a broken fixture reading as a retrieval
      failure. Ids are built at ingest time as ``f"{corpus}:{relative}"``, so a
      renamed file or an unfetched corpus does this.
    - An **unexpected source present** means the index has grown content the
      query set does not account for, so the baseline can move for reasons that
      have nothing to do with the retriever. This is how the project's own
      working notes nearly entered the corpus they were measuring.

    ``allow_extra=True`` downgrades the second case to a warning. It exists for
    a deliberately broadened index, and is wired to ``--allow-extra-sources``.
    Until 1 Jan 2027 that flag was parsed and never read, while this function
    only ever warned -- so the docstring's "fails loudly" was false and the
    escape hatch was a no-op. Returns the warnings it did not raise on.

    A ``skip: true`` query is never run, so its sources need not be indexed.
    They still count as known, so having them indexed is not "unexpected".
    """
    sources = store.list_sources()
    indexed = {source["source_id"] for source in sources}
    # An interrupted ingest leaves a source row with no chunks. It can never be
    # found, so for scoring it is as absent as one that was never indexed.
    searchable = {source["source_id"] for source in sources if source["chunks"]}
    known = {source for item in queries for source in item["expected"]}
    needed = {source for item in queries if not item.get("skip")
              for source in item["expected"]}

    missing = sorted(needed - searchable)
    if missing:
        raise FixtureError(
            "these expected sources are not in the index, or have no chunks, "
            "so every query naming them "
            "would score 0 for the wrong reason:\n  " + "\n  ".join(missing)
            + "\n(run ingest, or fix the ids in the query file)"
        )

    warnings: list[str] = []
    unexpected = sorted(indexed - known)
    if unexpected:
        message = (
            "index holds sources no query expects; a baseline can move because of "
            "these rather than because of the retriever:\n  " + "\n  ".join(unexpected)
        )
        if not allow_extra:
            raise FixtureError(
                message + "\n(fix the query file, narrow the corpus root, or pass "
                "--allow-extra-sources if the index is broader on purpose)"
            )
        warnings.append(message)
    return warnings


# ── scoring ──────────────────────────────────────────────────────────────────

def rank_of(hits: Sequence[SearchHit], expected: Iterable[str]) -> int | None:
    """1-based rank of the first hit from an acceptable source, else None.

    ``expected`` is a set of acceptable sources, not one source: two corpus
    documents cover overlapping ground, and scoring a correct answer as wrong
    would make the comparison worse than useless.
    """
    wanted = set(expected)
    for position, hit in enumerate(hits, start=1):
        if hit.source_id in wanted:
            return position
    return NOT_FOUND


def summarise(ranks: list[int | None], elapsed: list[float], k: int) -> dict[str, Any]:
    """hit@1, hit@k, MRR and timings. Unanswered queries contribute 0 to MRR.

    Every key is always present, including for an empty run: the markdown writer
    reads these unconditionally, and a partial dict would crash the default
    output path while leaving --json working.
    """
    total = len(ranks)
    found = [r for r in ranks if r is not None]
    return {
        "queries": total,
        "answered": len(found),
        "k": k,
        "hit_at_1": (sum(1 for r in found if r == 1) / total) if total else 0.0,
        # The same fact as `answered`, as a rate: at most k hits come back, so
        # any rank found is <= k. Kept because hit@k is the name readers expect,
        # not because it is a second measurement. The LABEL must carry the real
        # k, or a run at --k 3 reads as comparable with one at k=5.
        "hit_at_k": (len(found) / total) if total else 0.0,
        # MRR over ALL queries: one nobody answers must cost something.
        "mrr": (sum(1.0 / r for r in found) / total) if total else 0.0,
        "ms_median": statistics.median(elapsed) * 1000 if elapsed else 0.0,
        "ms_mean": statistics.fmean(elapsed) * 1000 if elapsed else 0.0,
        "ms_max": max(elapsed) * 1000 if elapsed else 0.0,
    }


# ── running ──────────────────────────────────────────────────────────────────

def run_mode(store: Store, mode: str, queries: list[dict[str, Any]], k: int) -> dict[str, Any]:
    """Ask every question in one mode. Returns the ranks, timings and summary."""
    runner = MODES[mode]

    # Warm-up excluded from the timings. Loading an embedding model costs
    # seconds; charging that to query 1 would make the median meaningless. Uses
    # a query OUTSIDE the set so no real query gets a hot cache the others lack.
    started = time.perf_counter()
    runner(store, WARM_UP_QUERY, k)
    warm_ms = (time.perf_counter() - started) * 1000

    rows: list[dict[str, Any]] = []
    ranks: list[int | None] = []
    elapsed: list[float] = []

    for item in queries:
        if item.get("skip"):
            rows.append({"id": item["id"], "rank": None, "skipped": True,
                         "why": item.get("why", "")})
            continue
        started = time.perf_counter()
        hits = runner(store, item["q"], k)
        took = time.perf_counter() - started

        rank = rank_of(hits, item["expected"])
        ranks.append(rank)
        elapsed.append(took)
        rows.append({
            "id": item["id"],
            "rank": rank,
            "returned": len(hits),
            "ms": round(took * 1000, 2),
            # Whitelisted projection - never hit.text. See REPORTABLE_FIELDS.
            "top": _reportable(hits[0]) if hits else None,
        })

    return {"mode": mode, "k": k, "warm_up_ms": round(warm_ms, 1),
            "rows": rows, "summary": summarise(ranks, elapsed, k)}


def as_markdown(results: list[dict[str, Any]], db: Path, queries_path: Path) -> str:
    """The ranks and summary as two Markdown tables, one column or row per mode."""
    out: list[str] = []
    modes = [r["mode"] for r in results]
    k = results[0]["k"]

    out.append("| query | " + " | ".join(f"{m} rank" for m in modes) + " |")
    out.append("|---|" + "---|" * len(modes))
    by_id: dict[str, dict[str, Any]] = {}
    for res in results:
        for row in res["rows"]:
            by_id.setdefault(row["id"], {})[res["mode"]] = row
    for qid, per_mode in by_id.items():
        cells = []
        for mode in modes:
            row = per_mode.get(mode)
            if row is None:
                cells.append("—")
            elif row.get("skipped"):
                cells.append("skip")
            elif row["rank"] is None:
                cells.append("**miss**")
            else:
                cells.append(str(row["rank"]))
        out.append(f"| `{qid}` | " + " | ".join(cells) + " |")

    out.append("")
    out.append(f"| mode | answered | hit@1 | hit@{k} | MRR | median ms | mean ms | max ms |")
    out.append("|---|---|---|---|---|---|---|---|")
    for res in results:
        s = res["summary"]
        out.append(
            f"| **{res['mode']}** | {s['answered']}/{s['queries']} | "
            f"{s['hit_at_1']:.3f} | {s['hit_at_k']:.3f} | {s['mrr']:.3f} | "
            f"{s['ms_median']:.1f} | {s['ms_mean']:.1f} | {s['ms_max']:.1f} |"
        )
    out.append("")
    out.append(f"`k` = {k} · db `{db.name}` · queries `{queries_path.name}`")
    # `is not None`, not truthiness: a 0.0 warm-up is a measurement, not absence.
    warm = ", ".join(f"{r['mode']} {r['warm_up_ms']}ms"
                     for r in results if r["warm_up_ms"] is not None)
    if warm:
        out.append(f"Warm-up call excluded from the timings above: {warm}.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """The command line. Bad input exits with 2 and a reason."""
    parser = argparse.ArgumentParser(
        description="Measure retrieval quality against a fixed query set. "
                    "Prints ranks and scores only, never corpus text.")
    parser.add_argument("--mode", action="append", choices=sorted(MODES),
                        help="repeatable; defaults to lexical")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--k", type=int, default=None,
                        help=f"overrides the query file's own k; 1 to {MAX_K}")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--allow-extra-sources", action="store_true",
                        help="downgrade the unexpected-source check to a warning only")
    args = parser.parse_args(argv)

    # Preserve order, drop repeats: --mode lexical --mode lexical would otherwise
    # print two identical rank columns against two differing summary rows.
    modes = list(dict.fromkeys(args.mode or ["lexical"]))

    if not args.db.exists():
        parser.error(f"no index at {args.db} - run ingest first")

    try:
        spec = load_fixture(args.queries)
    except FixtureError as exc:
        parser.error(str(exc))

    k = args.k if args.k is not None else spec.get("k", 5)
    if not isinstance(k, int) or not 1 <= k <= MAX_K:
        # Store.search clamps k silently, so outside this range the report would
        # name a k the retriever never used: --k 100 printed "hit@100" over 50.
        parser.error(f"k must be an integer from 1 to {MAX_K}, got {k!r}")

    queries = spec["queries"]
    if all(item.get("skip") for item in queries):
        # Nothing would run, and the summary would print 0.000 as a score.
        parser.error(f"every query in {args.queries} is marked skip")
    with Store(args.db) as store:
        try:
            warnings = check_fixture(store, queries,
                                     allow_extra=args.allow_extra_sources)
        except FixtureError as exc:
            parser.error(str(exc))
        stats = store.stats()
        try:
            require_modes(store, modes)
            results = [run_mode(store, mode, queries, k) for mode in modes]
        except EmbeddingUnavailable as exc:  # includes VectorsUnavailable
            parser.error(str(exc))

    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    if args.json:
        print(json.dumps({"index": stats, "warnings": warnings, "results": results},
                         indent=2))
    else:
        print(f"index: {stats}")
        print()
        print(as_markdown(results, args.db, args.queries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

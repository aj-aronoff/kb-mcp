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

"""Rules that must hold for ANY document, checked on generated ones.

The other chunking tests each pin one bug somebody already found. These state
the rules directly and go looking. Every document comes from its seed, so a
failure names the seed and repeats exactly.
"""

import random

import pytest

from kb_mcp.chunking import _FOLIO, chunk_document, normalise

SEEDS = range(40)
DOCUMENTS_PER_SEED = 50

SHORT = ["28", "7", "-- 12 --", "12 / 340", "2059", "2027-01-01", "1.2.3", "(3)",
         "Appendix B", "Recovery Point Objective", "iv.", "---", "50%", "\u4e2d\u6587", "a"]


def _paragraph(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.45:
        return rng.choice(SHORT)
    if kind < 0.55:
        return "x" * rng.randint(1, 400)          # no word boundary to snap to
    words = ["".join(rng.choices("abcdefgh0123456789", k=rng.randint(1, 12)))
             for _ in range(rng.randint(1, 120))]
    return rng.choice([" ", "  ", "\n", ". "]).join(words)


def _cases(seed: int):
    rng = random.Random(seed)
    for _ in range(DOCUMENTS_PER_SEED):
        text = normalise("\n\n".join(_paragraph(rng) for _ in range(rng.randint(1, 8))))
        target = rng.choice([30, 100, 200, 800])
        yield text, {
            "target": target,
            "overlap": rng.choice([0, 1, target // 5, target - 1]),
            "minimum": rng.choice([0, target // 7, target]),
            "floor": rng.choice([0, 3, 25, target - 1]),
            "protect_last": rng.random() < 0.5,
        }


@pytest.mark.parametrize("seed", SEEDS)
def test_rules_that_hold_for_every_document(seed):
    for text, options in _cases(seed):
        drops: list[tuple] = []
        chunks = chunk_document(text, "s", page=1, normalised=True,
                                on_drop=lambda *d: drops.append(d), **options)
        context = f"{options} on {text[:80]!r}"

        # Only page numbers are dropped, and only from the top of the page.
        covered = bytearray(len(text))
        for _page, start, length in drops:
            assert _FOLIO.fullmatch(text[start:start + length]), context
            assert not text[:start].strip(), context
            covered[start:start + length] = b"\1" * length

        # Nothing else is lost.
        for chunk in chunks:
            covered[chunk.char_start:chunk.char_end] = (
                b"\1" * (chunk.char_end - chunk.char_start))
        lost = "".join(c for c, seen in zip(text, covered) if not seen and not c.isspace())
        assert lost == "", f"lost {lost[:60]!r}: {context}"

        # Every chunk is a real, correctly sized slice, in reading order.
        for chunk in chunks:
            assert chunk.text == text[chunk.char_start:chunk.char_end], context
            assert chunk.text.strip(), context
            assert len(chunk.text) <= options["target"] + options["overlap"], context
        starts = [c.char_start for c in chunks]
        assert starts == sorted(set(starts)), context
        assert [c.ordinal for c in chunks] == list(range(len(chunks))), context

        # The same input gives the same ids, and no two chunks share one.
        again = chunk_document(text, "s", page=1, normalised=True, **options)
        assert chunks == again, context
        assert len({c.chunk_id for c in chunks}) == len(chunks), context

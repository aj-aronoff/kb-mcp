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

"""The GPU must find the same chunks as the CPU, in the same order but for near-ties.

Skipped without a CUDA build of torch. To run it: pytest -m model tests/test_gpu_parity.py

Compares what is retrieved, not the vectors: the GPU works in half precision, so its
numbers differ slightly by design.
"""

import json
import shutil
from contextlib import closing
from pathlib import Path

import pytest

from kb_mcp.embed import DeviceProfile, Embedder
from kb_mcp.ingest import DEFAULT_DB
from kb_mcp.ingest import main as ingest_main
from kb_mcp.store import Store
from kb_mcp.vectors import build

pytestmark = pytest.mark.model
QUERIES = json.loads((Path(__file__).parent / "queries.json").read_text("utf-8"))["queries"]


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """{device: a copy of the index with vectors made on that device}."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    if torch.version.cuda is None:
        pytest.skip("this torch is CPU-only")
    # With a CUDA torch, a GPU that cannot be reached is a failure, not a skip:
    # DeviceProfile.resolve(True) raises below.
    folder = tmp_path_factory.mktemp("parity")
    original = folder / "original.sqlite"
    if DEFAULT_DB.exists():
        shutil.copy(DEFAULT_DB, original)
    with Store(original) as store:  # created empty if there was nothing to copy
        indexed = store.stats()["chunks"]
    if not indexed:  # a fresh checkout: use this project's own documents
        assert ingest_main(["--corpus", "public-demo", "--db", str(original)]) == 0

    opened = {}
    for device, want_gpu in (("cpu", False), ("cuda", True)):
        copy = folder / f"{device}.sqlite"
        shutil.copy(original, copy)
        embedder = Embedder(DeviceProfile.resolve(want_gpu))
        assert embedder.profile.device == device
        opened[device] = Store(copy, embedder=embedder)
        build(opened[device]._db, embedder)
    with closing(opened["cpu"]), closing(opened["cuda"]):
        yield opened


def test_the_model_really_ran_on_each_device(stores):
    for device, store in stores.items():
        assert store._embedder._load().device.type == device


# Half precision moved scores by up to 0.00035 on the real index (1 Jan 2027), so two
# chunks closer than that can swap. One pair did: 0.573834 and 0.573786.
NEAR_TIE = 0.001


@pytest.mark.parametrize("query", QUERIES, ids=lambda query: query["id"])
def test_by_meaning_only_near_ties_may_swap(stores, query):
    """At each place, the GPU's chunk must score the same as the CPU's, on the CPU."""
    def search(device, k):
        return stores[device].search(query["q"], k=k, mode="semantic")

    on_cpu = {hit.chunk_id: hit.score for hit in search("cpu", 50)}
    cpu, gpu = search("cpu", 5), search("cuda", 5)
    assert len(gpu) == len(cpu) == 5
    assert len({hit.chunk_id for hit in gpu}) == 5
    for expected, found in zip(cpu, gpu):
        assert on_cpu[found.chunk_id] == pytest.approx(expected.score, abs=NEAR_TIE)


@pytest.mark.parametrize("query", QUERIES, ids=lambda query: query["id"])
def test_combined_search_gives_the_same_results(stores, query):
    """What the server uses. Identical on this index, so any change is worth a look."""
    cpu, gpu = (
        [hit.chunk_id for hit in stores[device].search(query["q"], k=5, mode="hybrid")]
        for device in ("cpu", "cuda")
    )
    assert gpu == cpu


def test_the_vectors_are_nearly_the_same(stores):
    import numpy as np

    cpu, gpu = (
        np.array([
            np.frombuffer(blob, dtype="<f4")
            for (blob,) in store._db.execute("SELECT vector FROM embeddings ORDER BY chunk_id")
        ])
        for store in (stores["cpu"], stores["cuda"])
    )
    assert (cpu * gpu).sum(axis=1).min() > 0.999

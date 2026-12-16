"""The Index protocol: DenseIndex is the reference; FaissIndex (optional extra) must agree with it."""
import os
import sys

import numpy as np
import pytest
import torch

from rdr import GlobalReadout, RecursiveRetriever, TreeSearch
from rdr.index import DenseIndex, Index

from conftest import CORPUS, FakeEncoder

QUERIES = ["Who is the uncle of Clio Goldsmith?", "Where is the Eiffel Tower?", "What does gradient descent do?"]

# The pip wheels of torch and faiss-cpu each ship an OpenMP runtime; on macOS the second one aborts the process.
needs_faiss = pytest.mark.skipif(
    sys.platform == "darwin" and os.environ.get("KMP_DUPLICATE_LIB_OK") != "TRUE",
    reason="macOS: run with KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 (two OpenMP runtimes)")


def test_dense_index_satisfies_protocol():
    assert isinstance(DenseIndex(torch.randn(6, 8), texts=list("abcdef")), Index)


def _random_index(n=300, d=32, seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((n, d)).astype(np.float32)
    return emb, [f"doc {i}" for i in range(n)]


@needs_faiss
def test_faiss_flat_matches_dense_index():
    pytest.importorskip("faiss")
    faiss_index = pytest.importorskip("rdr.index_faiss")
    emb, texts = _random_index()
    dense = DenseIndex(emb, texts=texts, device="cpu", dtype=torch.float32)
    fx = faiss_index.FaissIndex.from_dense(dense)
    assert isinstance(fx, Index)
    q = torch.nn.functional.normalize(torch.randn(5, emb.shape[1]), dim=1)
    excl = [[0, 1, 2], None, [5], None, list(range(10))]
    a = dense.search(q, 20, exclude=excl, return_range=True)
    b = fx.search(q, 20, exclude=excl, return_range=True)
    assert a.ids.tolist() == b.ids.tolist()
    np.testing.assert_allclose(a.scores, b.scores, atol=1e-5)
    np.testing.assert_allclose(a.ranges, b.ranges, atol=1e-5)
    for r, ex in enumerate(excl):
        assert not set(b.ids[r].tolist()) & set(ex or [])
    np.testing.assert_allclose(fx.vectors([3, 7]).numpy(), dense.vectors([3, 7]).numpy(), atol=1e-6)


@needs_faiss
def test_retrieval_with_faiss_matches_dense():
    pytest.importorskip("faiss")
    faiss_index = pytest.importorskip("rdr.index_faiss")
    enc = FakeEncoder()
    r = RecursiveRetriever(enc, prompts="multi-hop", query_batch_size=2, inflight=1)
    dense = r.build_index(CORPUS, show_progress_bar=False)
    fx = faiss_index.FaissIndex.from_dense(dense)
    for search in (TreeSearch(3, 2), TreeSearch(3, 2, dedup="none")):
        ra = r.read(r.traverse(QUERIES, dense, search=search), dense, GlobalReadout())
        rb = r.read(r.traverse(QUERIES, fx, search=search), fx, GlobalReadout())
        for x, y in zip(ra, rb):
            assert x.ids[:10].tolist() == y.ids[:10].tolist()
            np.testing.assert_allclose(x.scores[:10], y.scores[:10], atol=1e-6)

"""FAISS behind the :class:`rdr.index.Index` interface (``pip install "recursive-dense-retrieval[faiss]"``).

The reported results use exact search (:class:`rdr.DenseIndex`). ``FaissIndex`` lets the same searches and
readouts run over large corpora with an approximate index; its results are only exact for ``factory="Flat"``.
Approximate indexes have not been evaluated with RDR.

The index keeps a float32 copy of the document vectors. :meth:`vectors` and :meth:`score` (document-as-query
expansion, Assembly) and ``return_range`` (full-column min–max, used by the recovery view) are computed exactly
from that copy.
"""

from __future__ import annotations

from typing import Any
from collections.abc import Sequence

import numpy as np
import torch

from .index import Exclusion, SearchOutput, sort_by_score_then_index


class FaissIndex:
    """Inner-product (cosine) search with a FAISS index.

    Args:
        embeddings: ``[N, d]`` document embeddings; L2-normalized on load unless ``normalized=True``.
        texts: Document texts, needed to render observed documents into later query states.
        ids: External document ids returned to the user (default: ``range(N)``).
        groups: Optional document key per entry for chunked corpora (as in :class:`rdr.DenseIndex`).
        factory: A ``faiss.index_factory`` string, e.g. ``"Flat"`` (exact), ``"IVF4096,Flat"`` or ``"HNSW32"``.
        normalized: The embeddings are already L2-normalized.
        nprobe: Inverted lists visited per query (IVF indexes).
        train_size: Vectors used to train the index (default: all).
    """

    def __init__(self, embeddings: torch.Tensor | np.ndarray, texts: Sequence[str] | None = None,
                 ids: Sequence[Any] | None = None, groups: Sequence[Any] | None = None, factory: str = "Flat",
                 normalized: bool = False, nprobe: int | None = None, train_size: int | None = None) -> None:
        import faiss

        emb = (embeddings.detach().float().cpu().numpy() if isinstance(embeddings, torch.Tensor)
               else np.asarray(embeddings, dtype=np.float32))
        emb = np.ascontiguousarray(emb, dtype=np.float32)
        if not normalized:
            emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        self._emb = emb
        n, d = emb.shape
        self.index = faiss.index_factory(d, factory, faiss.METRIC_INNER_PRODUCT)
        if not self.index.is_trained:
            sample = emb if not train_size or train_size >= n else emb[np.linspace(0, n - 1, train_size).astype(int)]
            self.index.train(sample)
        self.index.add(emb)
        if nprobe is not None and hasattr(self.index, "nprobe"):
            self.index.nprobe = nprobe
        self.factory = factory
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.texts = list(texts) if texts is not None else None
        self.ids = list(ids) if ids is not None else list(range(n))
        if len(self.ids) != n or (self.texts is not None and len(self.texts) != n):
            raise ValueError("embeddings, texts and ids must have the same length")
        self.groups = list(groups) if groups is not None else None
        self._group_index: np.ndarray | None = None
        self._row: dict[Any, int] | None = None

    @classmethod
    def from_dense(cls, index, factory: str = "Flat", **kwargs) -> FaissIndex:
        """A FAISS index over the vectors, texts, ids and groups of a :class:`rdr.DenseIndex`
        (e.g. one built and cached with ``RecursiveRetriever.build_index``).

        Args:
            index: The dense index to copy.
            factory: A ``faiss.index_factory`` string.
            **kwargs: Further arguments of :class:`FaissIndex` (``nprobe``, ``train_size``).
        """
        return cls(index.embeddings, texts=index.texts, ids=index.ids, groups=index.groups, factory=factory,
                   normalized=True, **kwargs)

    # ----------------------------------------------------------------- basics
    def __len__(self) -> int:
        return int(self._emb.shape[0])

    @property
    def dim(self) -> int:
        return int(self._emb.shape[1])

    def positions(self, ids: Sequence[Any]) -> list[int]:
        """Index positions of corpus ids (unknown ids are skipped), e.g. for ``exclude=``.

        Args:
            ids: Corpus ids.
        """
        if self._row is None:
            self._row = {d: i for i, d in enumerate(self.ids)}
        return [self._row[d] for d in ids if d in self._row]

    def text(self, i: int) -> str:
        if self.texts is None:
            raise ValueError("this index was built without document texts; they are needed to render observations")
        return self.texts[i]

    def vectors(self, positions: Sequence[int]) -> torch.Tensor:
        """Document vectors of the given positions (float32, exact)."""
        return torch.from_numpy(self._emb[np.asarray(list(positions), dtype=np.int64)])

    def group_index(self) -> np.ndarray | None:
        """Integer group code per entry (for chunk → document max-pooling), or ``None``."""
        if self.groups is None:
            return None
        if self._group_index is None:
            codes: dict[Any, int] = {}
            self._group_index = np.fromiter((codes.setdefault(g, len(codes)) for g in self.groups), dtype=np.int64)
        return self._group_index

    # ----------------------------------------------------------------- search
    def search(self, queries: torch.Tensor | np.ndarray, k: int, exclude: Exclusion = None, tie_slack: int = 16,
               return_range: bool = False) -> SearchOutput:
        """Top-``k`` search for a batch of query vectors.

        Args:
            queries: ``[m, d]`` normalized query vectors.
            k: Number of candidates per query.
            exclude: Optional per-row index positions that are not eligible (removed before the top-K cut).
            tie_slack: Extra candidates fetched so that ties at the cut are ordered by index.
            return_range: Also return each row's full-column minimum and maximum score (computed exactly).

        Rows for which an approximate index finds fewer than ``k`` eligible documents are padded with
        position ``-1`` and score ``-inf``.
        """
        q = (queries.detach().float().cpu().numpy() if isinstance(queries, torch.Tensor)
             else np.asarray(queries, dtype=np.float32))
        q = np.ascontiguousarray(q.reshape(-1, self.dim), dtype=np.float32)
        m, n = q.shape[0], len(self)
        k = min(k, n)
        n_ex = max((len(e) for e in exclude if e is not None), default=0) if exclude is not None else 0
        k2 = min(n, k + tie_slack + n_ex)
        scores, idx = self.index.search(q, k2)
        out_ids = np.full((m, k), -1, dtype=np.int64)
        out_sc = np.full((m, k), -np.inf, dtype=np.float32)
        for r in range(m):
            ex = set(int(c) for c in exclude[r]) if exclude is not None and r < len(exclude) and exclude[r] is not None else set()
            keep = [(float(s), int(i)) for s, i in zip(scores[r], idx[r]) if i >= 0 and int(i) not in ex]
            if not keep:
                continue
            v = np.array([[s for s, _ in keep]], dtype=np.float32)
            i = np.array([[i for _, i in keep]], dtype=np.int64)
            v, i = sort_by_score_then_index(v, i)
            c = min(k, v.shape[1])
            out_ids[r, :c] = i[0, :c]
            out_sc[r, :c] = v[0, :c]
        rng = None
        if return_range:
            full = q @ self._emb.T
            rng = np.stack([full.min(1), full.max(1)], axis=1).astype(np.float32)
        return SearchOutput(out_ids, out_sc, rng)

    def score(self, queries: torch.Tensor | np.ndarray, positions: Sequence[Sequence[int]]) -> list[np.ndarray]:
        """Raw cosine of each query row against an explicit candidate list (exact)."""
        q = (queries.detach().float().cpu().numpy() if isinstance(queries, torch.Tensor)
             else np.asarray(queries, dtype=np.float32))
        return [self._emb[np.asarray(list(pos), dtype=np.int64)] @ q[r] for r, pos in enumerate(positions)]

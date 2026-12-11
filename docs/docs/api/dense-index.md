# Index

> Exact inner-product search over the cached document vectors, on GPU (fp16) or CPU; the Index protocol and an optional FAISS index behind it.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

[DenseIndex](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index/#api-denseindex)[Index](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index/#api-index)[FaissIndex](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index/#api-faissindex)

### [rdr.DenseIndex](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index/#api-denseindex)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/index.py)

`class rdr.DenseIndex(embeddings, texts=None, ids=None, groups=None, device=None, dtype=None, normalized=False, query_chunk_size=None)`

Exact inner-product (= cosine) search over normalized document embeddings.

**Parameters**

- `embeddings` (`torch.Tensor | np.ndarray`, required): `[N, d]` document embeddings. They are L2-normalized on load unless `normalized=True` says they already are.
- `texts` (`Sequence[str] | None`, default `None`): Document texts, needed to render observed documents into later query states.
- `ids` (`Sequence[Any] | None`, default `None`): External document ids returned to the user (default: `range(N)`).
- `device` (`str | torch.device | None`, default `None`): Where the vectors live and the search runs (`"cuda:1"`, `"cpu"` …).

**Advanced parameters (4)**

- `groups` (`Sequence[Any] | None`, default `None`): Optional document key per entry for chunked corpora. Readouts can max-pool chunk scores per group.
- `dtype` (`torch.dtype | None`, default `None`): Storage/compute dtype. `float16` on GPU, `float32` on CPU.
- `normalized` (`bool`, default `False`): The embeddings are already L2-normalized; keep their bits as given.
- `query_chunk_size` (`int | None`, default `None`): Queries scored per matmul (default: sized to a ~512 MB score block).

`DenseIndex.search(queries, k, exclude=None, tie_slack=16, return_range=False)`

→ SearchOutput

Top-`k` search for a batch of query vectors.

**Parameters**

- `queries` (`torch.Tensor | np.ndarray`, required): `[m, d]` normalized query vectors (any device/dtype).
- `k` (`int`, required): Number of candidates per query.

**Advanced parameters (3)**

- `exclude` (`Exclusion`, default `None`): Optional per-row index positions that are not eligible (benchmark exclusions). They are removed *before* the top-K cut, i.e. before any per-state softmax.
- `tie_slack` (`int`, default `16`): Extra candidates fetched so that ties at the cut are ordered by index.
- `return_range` (`bool`, default `False`): Also return each row's full-column minimum and maximum score (before exclusions), used by min–max normalizations.

`DenseIndex.build(texts, encoder, ids=None, groups=None, device=None, dtype=None, batch_size=None, show_progress_bar=False, cache_dir=None)`

→ DenseIndex

Encode `texts` with `encoder.encode_documents` and build an index.

**Parameters**

- `texts` (`Sequence[str]`, required): Document texts.
- `encoder` (required): An [Encoder](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever.md#api-encoder) (anything with `encode_documents`).
- `ids` (`Sequence[Any] | None`, default `None`): Corpus ids returned to the user (default: `range(N)`).

**Advanced parameters (6)**

- `groups` (`Sequence[Any] | None`, default `None`): Optional document key per entry for chunked corpora.
- `device` (`str | torch.device | None`, default `None`): Where the vectors live and the search runs.
- `dtype` (`torch.dtype | None`, default `None`): Storage/compute dtype (default: float16 on GPU, float32 on CPU).
- `batch_size` (`int | None`, default `None`): Document batch size (default: the encoder's).
- `show_progress_bar` (`bool`, default `False`): Show a progress bar while encoding.
- `cache_dir` (`str | None`, default `None`): If it already holds embeddings, they are loaded instead of encoding (not validated against the texts or the model); otherwise the new embeddings are saved there.

`DenseIndex.positions(ids)`

→ list[int]

Index positions of corpus ids (unknown ids are skipped), e.g. for `exclude=`.

**Parameters**

- `ids` (`Sequence[Any]`, required): Corpus ids.

`DenseIndex.save(path)`

→ None

Save embeddings (fp16), ids, groups and texts to a directory.

**Parameters**

- `path` (`str`, required): Target directory (created if needed).

`DenseIndex.load(path, device=None, dtype=None, texts=None)`

→ DenseIndex

Load an index written by `save` (or by `build(..., cache_dir=...)`).

Saved ids are strings; pass your own `ids` to the constructor if you need other types.

**Parameters**

- `path` (`str`, required): Directory of the saved index.

**Advanced parameters (3)**

- `device` (default `None`): Where the vectors live and the search runs.
- `dtype` (default `None`): Storage/compute dtype (default: float16 on GPU, float32 on CPU).
- `texts` (`Sequence[str] | None`, default `None`): Document texts, if they were not saved with the index.

### [rdr.Index](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index/#api-index)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/index.py)

`class rdr.Index()`

What the search engine and the readouts need from a document index.

[DenseIndex](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index.md#api-denseindex) (exact search with PyTorch) is the reference implementation; `rdr.index_faiss.FaissIndex` puts FAISS behind the same interface. Positions are row numbers `0 … N-1`; `ids` maps them to corpus ids.

`Index.search(queries, k, exclude=None, tie_slack=16, return_range=False)`

→ SearchOutput

Top-`k` candidates per query row, ordered by `(-score, position)`.

**Parameters**

- `queries` (required): `[m, d]` normalized query vectors.
- `k` (`int`, required): Candidates per query.
- `exclude` (`Exclusion`, default `None`): Optional per-row positions that are not eligible.
- `tie_slack` (`int`, default `16`): Extra candidates fetched so that ties at the cut are ordered by position.
- `return_range` (`bool`, default `False`): Also return each row's full-column minimum and maximum score.

`Index.positions(ids)`

→ list[int]

Index positions of corpus ids (unknown ids are skipped).

**Parameters**

- `ids` (`Sequence[Any]`, required): Corpus ids.

### [rdr.FaissIndex](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index/#api-faissindex)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/index_faiss.py)

`class rdr.FaissIndex(embeddings, texts=None, ids=None, groups=None, factory='Flat', normalized=False, nprobe=None, train_size=None)`

Inner-product (cosine) search with a FAISS index.

**Parameters**

- `embeddings` (`torch.Tensor | np.ndarray`, required): `[N, d]` document embeddings; L2-normalized on load unless `normalized=True`.
- `texts` (`Sequence[str] | None`, default `None`): Document texts, needed to render observed documents into later query states.
- `factory` (`str`, default `'Flat'`): A `faiss.index_factory` string, e.g. `"Flat"` (exact), `"IVF4096,Flat"` or `"HNSW32"`.

**Advanced parameters (5)**

- `ids` (`Sequence[Any] | None`, default `None`): External document ids returned to the user (default: `range(N)`).
- `groups` (`Sequence[Any] | None`, default `None`): Optional document key per entry for chunked corpora (as in [rdr.DenseIndex](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index.md#api-denseindex)).
- `normalized` (`bool`, default `False`): The embeddings are already L2-normalized.
- `nprobe` (`int | None`, default `None`): Inverted lists visited per query (IVF indexes).
- `train_size` (`int | None`, default `None`): Vectors used to train the index (default: all).

`FaissIndex.search(queries, k, exclude=None, tie_slack=16, return_range=False)`

→ SearchOutput

Top-`k` search for a batch of query vectors.

Rows for which an approximate index finds fewer than `k` eligible documents are padded with position `-1` and score `-inf`.

**Parameters**

- `queries` (`torch.Tensor | np.ndarray`, required): `[m, d]` normalized query vectors.
- `k` (`int`, required): Number of candidates per query.
- `exclude` (`Exclusion`, default `None`): Optional per-row index positions that are not eligible (removed before the top-K cut).
- `tie_slack` (`int`, default `16`): Extra candidates fetched so that ties at the cut are ordered by index.
- `return_range` (`bool`, default `False`): Also return each row's full-column minimum and maximum score (computed exactly).

`FaissIndex.positions(ids)`

→ list[int]

Index positions of corpus ids (unknown ids are skipped), e.g. for `exclude=`.

**Parameters**

- `ids` (`Sequence[Any]`, required): Corpus ids.

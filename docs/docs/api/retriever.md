# Retriever & encoder

> The entry point: load RDR-8B (or any sentence-transformers model), build an index, search and read out.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

[RecursiveRetriever](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever/#api-recursiveretriever)[Encoder](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever/#api-encoder)[load_sentence_transformer](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever/#api-load_sentence_transformer)

### [rdr.RecursiveRetriever](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever/#api-recursiveretriever)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/retriever.py)

`class rdr.RecursiveRetriever(model, prompts='multi-hop', search=None, readout=None, candidate_k=200, query_max_length=4096, document_max_length=512, batch_size=8, query_batch_size=32, encode_device=None, index_device=None, inflight=2, torch_dtype='bfloat16', encode_grouping='level')`

Recursive dense retrieval with one instruction-conditioned encoder.

**Parameters**

- `model` (required): A `SentenceTransformer`, a model name/path, or an [Encoder](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever.md#api-encoder).
- `prompts` (`str | PromptConfig`, default `'multi-hop'`): A [PromptConfig](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts.md#api-promptconfig) or a preset name (`"multi-hop"`, `"single-hop"`, `"single-hop-continuation"`, `"bright-pro"`).
- `search` (`str | SearchStrategy | None`, default `None`): Default search strategy (`TreeSearch(4, 3)`) or a name (`"tree"`, `"beam"` …).
- `readout` (`str | Readout | None`, default `None`): Default readout (`GlobalReadout()`) or a name.

**Advanced parameters (10)**

- `candidate_k` (`int`, default `200`): Candidates kept per state.
- `query_max_length` (`int`, default `4096`): Token budget of a rendered state (RDR-8B was trained with 4096).
- `document_max_length` (`int`, default `512`): Token budget of an indexed document (512 suits passage corpora; long documents can use up to 8192).
- `batch_size` (`int`, default `8`): Encoder batch size.
- `query_batch_size` (`int`, default `32`): Queries processed together (level-synchronous batching).
- `encode_device` (`str | Sequence[str] | None`, default `None`): Device of the encoder (or a list for data-parallel encoding).
- `index_device` (`str | None`, default `None`): Device of the document index and the exact search (e.g. a second GPU).
- `inflight` (`int`, default `2`): Query batches in flight; with separate encode/index devices, `inflight >= 2` overlaps encoding of one batch with the search of another.
- `torch_dtype` (`str | torch.dtype | None`, default `'bfloat16'`): Weight dtype when `model` is a name or path (RDR-8B: `"bfloat16"`).
- `encode_grouping` (`str`, default `'level'`): `"level"` (fastest), `"query"` or `"slot"` (fixed batch composition, see `rdr.search.engine.SearchEngine`).

`RecursiveRetriever.search(queries, index, top_k=10, search=None, readout=None, instruction=None, exclude=None, return_traversals=False, show_progress_bar=False)`

Search and read out. Returns `semantic_search`-style hits: one list of `{"corpus_id", "score", "index"}` dicts per query (and the traversals if requested).

**Parameters**

- `queries` (`str | Sequence[str]`, required): One query or a list of queries.
- `index` (`DenseIndex`, required): The document index (`build_index`).
- `top_k` (`int`, default `10`): Hits returned per query.
- `search` (`str | SearchStrategy | None`, default `None`): Search strategy for this call, an instance or a name (default: the retriever's).
- `readout` (`str | Readout | None`, default `None`): Readout for this call, an instance or a name (default: the retriever's [GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-globalreadout)). Views it needs (e.g. the recovery view) are encoded automatically.

**Advanced parameters (4)**

- `instruction` (`str | Sequence[str | None] | None`, default `None`): Root instruction, one for all queries or one per query.
- `exclude` (`Sequence[Sequence[int] | None] | None`, default `None`): Per query, index positions that may never be retrieved.
- `return_traversals` (`bool`, default `False`): Also return the traversals, to read them out again with `read`.
- `show_progress_bar` (`bool`, default `False`): Show a progress bar over query batches.

`RecursiveRetriever.traverse(queries, index, search=None, instruction=None, exclude=None, views=(), keep_text=False, keep_embeddings=False, show_progress_bar=False)`

→ list[Traversal]

Run the search and return the traversals (all states with their candidates), one per query.

A traversal can be read out any number of times with `read`, so readouts are compared on identical states.

**Parameters**

- `queries` (`str | Sequence[str]`, required): One query or a list of queries. A single query returns a list with one traversal.
- `index` (`DenseIndex`, required): The document index.
- `search` (`str | SearchStrategy | None`, default `None`): Search strategy for this call (default: the retriever's `search`).

**Advanced parameters (6)**

- `instruction` (`str | Sequence[str | None] | None`, default `None`): Root instruction, one for all queries or one per query (benchmark instructions); `None` uses the prompt configuration's `root`.
- `exclude` (`Sequence[Sequence[int] | None] | None`, default `None`): Per query, index positions that may never be retrieved (e.g. BRIGHT's excluded ids); see `DenseIndex.positions`.
- `views` (`Sequence[str | ViewSpec]`, default `()`): Extra views to encode over the same traversal, e.g. `["recovery"]`; readouts that need a view request it automatically in `search`.
- `keep_text` (`bool`, default `False`): Keep each state's rendered text in the traversal.
- `keep_embeddings` (`bool`, default `False`): Keep each state's query vector (needed by [RootInterpolation](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-rootinterpolation)).
- `show_progress_bar` (`bool`, default `False`): Show a progress bar over query batches.

`RecursiveRetriever.read(traversals, index, readout=None)`

→ list[Ranking]

Apply a readout to saved traversals (no further encoding, except for model-based readouts).

**Parameters**

- `traversals` (`Sequence[Traversal]`, required): Output of `traverse`.
- `index` (`DenseIndex`, required): The index the traversals were built on.
- `readout` (`str | Readout | None`, default `None`): Readout for this call (default: the retriever's `readout`).

`RecursiveRetriever.build_index(corpus, ids=None, groups=None, cache_dir=None, show_progress_bar=True)`

→ DenseIndex

Encode a corpus (list of texts or `{id: text}`) into a [DenseIndex](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index.md#api-denseindex) on `index_device`.

**Parameters**

- `corpus` (`Sequence[str] | dict[Any, str]`, required): Document texts, or a `{corpus_id: text}` mapping.
- `ids` (`Sequence[Any] | None`, default `None`): Corpus ids returned in the hits (default: the mapping's keys, or `0 … N-1`).

**Advanced parameters (3)**

- `groups` (`Sequence[Any] | None`, default `None`): Optional document key per entry for chunked corpora; readouts then max-pool chunk scores per document.
- `cache_dir` (`str | None`, default `None`): Directory for the document embeddings. If it already holds embeddings they are loaded instead of encoding again; the cache is not validated against the texts or the model, so use one directory per corpus and model.
- `show_progress_bar` (`bool`, default `True`): Show a progress bar while encoding.

### [rdr.Encoder](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever/#api-encoder)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/encoder.py)

`class rdr.Encoder(model, query_max_length=4096, document_max_length=512, batch_size=8, document_batch_size=None, document_prompt=None, devices=None, torch_dtype='bfloat16', sort_by_length=True)`

Query/document encoder built on a `SentenceTransformer`.

**Parameters**

- `model` (required): A `SentenceTransformer` (or a model name/path, loaded with [load_sentence_transformer](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever.md#api-load_sentence_transformer)).
- `query_max_length` (`int`, default `4096`): Token budget of a rendered query state (instruction + query + observations).
- `document_max_length` (`int`, default `512`): Token budget of an indexed document.
- `batch_size` (`int`, default `8`): Batch size for rendered query states.

**Advanced parameters (5)**

- `document_batch_size` (`int | None`, default `None`): Batch size for documents (default: `max(batch_size, 32)`).
- `document_prompt` (`str | None`, default `None`): Optional prompt prepended to documents (`None` = raw documents, RDR-8B's contract).
- `devices` (`Sequence[Device] | None`, default `None`): Optional list of devices for data-parallel encoding (one replica per device).
- `torch_dtype` (`str | torch.dtype | None`, default `'bfloat16'`): Weight dtype when `model` is a name or path (RDR-8B: `"bfloat16"`).
- `sort_by_length` (`bool`, default `True`): Let sentence-transformers sort texts by length for faster batching (default). Set `False` to encode in the given order with fixed consecutive batches, which makes runs reproducible (bf16 embeddings depend slightly on which texts share a batch).

`Encoder.encode_queries(texts, batch_size=None, show_progress_bar=False)`

→ torch.Tensor

Encode rendered states (they already contain the instruction).

**Returns**

L2-normalized embeddings, `[len(texts), dim]`.

**Parameters**

- `texts` (`Sequence[str]`, required): Texts to encode.
- `batch_size` (`int | None`, default `None`): Override of the encoder's batch size.
- `show_progress_bar` (`bool`, default `False`): Show a progress bar.

`Encoder.encode_documents(texts, batch_size=None, show_progress_bar=False)`

→ torch.Tensor

Encode documents for the index (raw text unless `document_prompt` is set).

**Returns**

L2-normalized embeddings, `[len(texts), dim]`.

**Parameters**

- `texts` (`Sequence[str]`, required): Texts to encode.
- `batch_size` (`int | None`, default `None`): Override of the encoder's batch size.
- `show_progress_bar` (`bool`, default `False`): Show a progress bar.

### [rdr.load_sentence_transformer](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever/#api-load_sentence_transformer)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/encoder.py)

`rdr.load_sentence_transformer(model_name_or_path, device=None, torch_dtype='bfloat16', max_seq_length=4096, pooling='lasttoken', trust_remote_code=False)`

Load a `SentenceTransformer`.

Hub models and local folders with a sentence-transformers config (`modules.json`) load directly. A plain Hugging Face checkpoint (e.g. a training checkpoint of Qwen3-Embedding) is wrapped as `Transformer -> Pooling(lasttoken) -> Normalize` with left padding, which is the Qwen3-Embedding contract RDR-8B was trained with.

**Parameters**

- `model_name_or_path` (`str`, required): Hub name (`"UKPLab/RDR-8B"`) or local path.
- `device` (`Device | None`, default `None`): Device to load the model on (default: CUDA if available, else CPU).
- `torch_dtype` (`str | torch.dtype | None`, default `'bfloat16'`): Weight dtype (RDR-8B: `"bfloat16"`).

**Advanced parameters (3)**

- `max_seq_length` (`int`, default `4096`): Token limit of the model's inputs.
- `pooling` (`str`, default `'lasttoken'`): Pooling of a wrapped plain checkpoint (`"lasttoken"` for Qwen3-based models).
- `trust_remote_code` (`bool`, default `False`): Passed to sentence-transformers / transformers.

# Evaluation

> The metrics of the paper (Recall@k over gold groups, binary nDCG@k, α-nDCG@k) and the benchmark loaders of reproduce/.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

[recall_at_k](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-recall_at_k)[ndcg_at_k](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-ndcg_at_k)[alpha_ndcg_at_k](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-alpha_ndcg_at_k)[macro](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-macro)[Task](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-task)[load_nanobeir](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_nanobeir)[load_bright](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_bright)[load_coir](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_coir)[load_toolret](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_toolret)[load_topiocqa](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_topiocqa)[load_multihop](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_multihop)

### [rdr.evaluation.recall_at_k](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-recall_at_k)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/metrics.py)

`rdr.evaluation.recall_at_k(ranked, gold, k)`

Fraction of gold groups with at least one member in the top-`k`.

**Parameters**

- `ranked` (`Sequence`, required): Ranked document ids (best first).
- `gold` (`Gold`, required): Gold documents: a flat collection (each document is its own group) or a list of groups, where any member of a group credits it (source-group metric of FanOutQA and FRAMES).
- `k` (`int`, required): Cutoff.

### [rdr.evaluation.ndcg_at_k](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-ndcg_at_k)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/metrics.py)

`rdr.evaluation.ndcg_at_k(ranked, qrels, k=10, graded=False)`

nDCG@k. `graded=False` (default) uses binary gains for every `rel > 0`; `graded=True` uses the relevance value as a linear gain (pytrec_eval style).

**Parameters**

- `ranked` (`Sequence`, required): Ranked document ids (best first).
- `qrels` (`Mapping`, required): `{doc_id: relevance}` of one query; entries with `relevance <= 0` are ignored.
- `k` (`int`, default `10`): Cutoff.

**Advanced parameters (1)**

- `graded` (`bool`, default `False`): Use graded gains instead of binary gains.

### [rdr.evaluation.alpha_ndcg_at_k](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-alpha_ndcg_at_k)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/metrics.py)

`rdr.evaluation.alpha_ndcg_at_k(ranked, aspects, k=10, alpha=0.5)`

alpha-nDCG@k (novelty-aware; BRIGHT-Pro). `aspects` maps doc -> iterable of aspect ids.

The ideal ranking is computed greedily, the standard approximation.

**Parameters**

- `ranked` (`Sequence`, required): Ranked document ids (best first).
- `aspects` (`Mapping`, required): `{doc_id: aspect ids}` of one query.
- `k` (`int`, default `10`): Cutoff.
- `alpha` (`float`, default `0.5`): Redundancy penalty per repeated aspect.

### [rdr.evaluation.macro](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-macro)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/metrics.py)

`rdr.evaluation.macro(values)`

Mean over groups of the per-group means (task/group macro average).

**Parameters**

- `values` (`Mapping[str, Sequence[float]]`, required): `{group: per-query values}`.

### [rdr.evaluation.benchmarks.Task](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-task)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/benchmarks.py)

`class rdr.evaluation.benchmarks.Task(name, corpus_ids, corpus_texts, query_ids, query_texts, query_instructions, qrels=<factory>, excluded_ids=<factory>, query_groups=<factory>, gold_groups=<factory>, parent=None, cache_key=None)`

One evaluation task (a corpus with its queries).

**Parameters**

- `name` (`str`, required): Task name (e.g. `Bright-biology`, `NanoSciFact`, `musique`).
- `corpus_ids` (`list[str]`, required): Document ids.
- `corpus_texts` (`list[str]`, required): Document texts, aligned with `corpus_ids`.
- `query_ids` (`list[str]`, required): Query ids.
- `query_texts` (`list[str]`, required): Query texts (TopiOCQA: the serialized conversation).
- `query_instructions` (`list[str]`, required): Root instruction per query.
- `qrels` (`dict[str, dict[str, int]]`, default `<factory>`): `{query id: {doc id: relevance}}`.

**Advanced parameters (5)**

- `excluded_ids` (`dict[str, set[str]]`, default `<factory>`): `{query id: doc ids that must not be retrieved}` (BRIGHT).
- `query_groups` (`dict[str, str]`, default `<factory>`): `{query id: group}` for group macro averages (ToolRet's 35 groups).
- `gold_groups` (`dict[str, list[set[str]]]`, default `<factory>`): Multi-hop gold, `{query id: [set of doc ids, …]}`; a group counts as found when any member is retrieved.
- `parent` (`str | None`, default `None`): Dataset of a subsplit in the official macro average (CoIR).
- `cache_key` (`str | None`, default `None`): Stable name for the document-embedding cache.

### [rdr.evaluation.benchmarks.load_nanobeir](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_nanobeir)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/benchmarks.py)

`rdr.evaluation.benchmarks.load_nanobeir(cache_dir=None, selected=None)`

NanoBEIR (13 tasks) from `sentence-transformers/NanoBEIR-en`; queries without qrels are dropped.

**Parameters**

- `cache_dir` (`str | None`, default `None`): Hugging Face datasets cache directory.
- `selected` (`set[str] | None`, default `None`): Only load these tasks.

### [rdr.evaluation.benchmarks.load_bright](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_bright)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/benchmarks.py)

`rdr.evaluation.benchmarks.load_bright(cache_dir=None, selected=None, instructions=None)`

BRIGHT (12 domains) from `mteb/BRIGHT` at the pinned revision, with its excluded ids.

**Parameters**

- `cache_dir` (`str | None`, default `None`): Hugging Face datasets cache directory.
- `selected` (`set[str] | None`, default `None`): Only load these tasks.
- `instructions` (`Mapping[str, str] | None`, default `None`): Root instruction per domain (default: `rdr.instructions.BRIGHT_ROOTS`).

### [rdr.evaluation.benchmarks.load_coir](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_coir)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/benchmarks.py)

`rdr.evaluation.benchmarks.load_coir(cache_dir=None, selected=None)`

CoIR (10 datasets, 20 subsplits); `parent` is the dataset of the official 10-dataset macro.

**Parameters**

- `cache_dir` (`str | None`, default `None`): Hugging Face datasets cache directory.
- `selected` (`set[str] | None`, default `None`): Only load these tasks.

### [rdr.evaluation.benchmarks.load_toolret](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_toolret)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/benchmarks.py)

`rdr.evaluation.benchmarks.load_toolret(cache_dir=None)`

ToolRet: one tool corpus, 35 query groups (macro-averaged), per-query instructions.

**Parameters**

- `cache_dir` (`str | None`, default `None`): Hugging Face datasets cache directory.

### [rdr.evaluation.benchmarks.load_topiocqa](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_topiocqa)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/benchmarks.py)

`rdr.evaluation.benchmarks.load_topiocqa(data_dir)`

TopiOCQA with a 1M-passage corpus (`queries.json` + `corpus.jsonl` in `data_dir`).

**Parameters**

- `data_dir` (`str`, required): Directory with the prepared files (see `reproduce/README.md`).

### [rdr.evaluation.benchmarks.load_multihop](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/evaluation/#api-load_multihop)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/evaluation/benchmarks.py)

`rdr.evaluation.benchmarks.load_multihop(name, data_dir)`

MuSiQue (support), BrowseComp+ (evidence), FanOutQA and FRAMES (source groups) from prepared files.

**Parameters**

- `name` (`str`, required): `musique`, `browsecomp`, `fanoutqa` or `frames`.
- `data_dir` (`str`, required): Directory with the prepared files (see `reproduce/README.md`).

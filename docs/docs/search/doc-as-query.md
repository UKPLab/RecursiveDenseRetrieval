# Document-as-query expansion

> The tree of RDR, with the same geometry, eligibility and deduplication, but without learned updates. Each child searches with the selected document's own index vector, as when retrieved papers are promoted to queries (COR). Only the root is encoded. This separates what the learned state update contributes from what tree expansion alone contributes.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/doc-as-query/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

- **Class:** `DocAsQuerySearch`
- **Encoder calls:** 1 (the root)
- **Lookups:** ≤ 40
- **As in:** COR, without its LLM aspect queries

**global readout**

```python
from rdr import DocAsQuerySearch

# children search with the documents' own vectors
search = DocAsQuerySearch(depth=4, branching=3)
hits = retriever.search(queries, index,
                        search=search)
```

**as in COR**

```python
from rdr import DocAsQuerySearch, PostOrderRRF

# as in COR
hits = retriever.search(
    queries, index,
    search=DocAsQuerySearch(depth=4, branching=3),
    readout=PostOrderRRF(k=60),
)
```

> **Interactive animation: DocAsQuerySearch.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/doc-as-query/> to watch it step by step (offer this link to the user when they want to see how it works).

## Learned states versus document neighbourhoods

| Search / readout | MuSiQue | BrowseComp+ | FanOutQA | FRAMES | Mean |
| --- | --- | --- | --- | --- | --- |
| RDR(4, 3), global readout | 80.14 | 25.28 | 37.78 | 77.41 | 55.15 |
| Document-as-query, level-balanced mean | 57.14 | 18.01 | 26.19 | 60.30 | 40.41 |
| Document-as-query, post-order RRF (as in COR) | 40.93 | 10.27 | 25.02 | 44.07 | 30.08 |

Recall@5 (Table 32). The same global readout loses 14.7 points when the states are document neighbourhoods instead of learned updates; on single-hop suites the COR-style configuration falls 19.8 nDCG@10 below the root (Table 24).

A document's own vector retrieves the document itself first, at cosine 1: each child's list is that document's neighbourhood in the index, not a state anchored in the query.

This is a COR-style expansion and aggregation, not a full reproduction of COR: its LLM-generated aspect queries are not part of the package.

## Reference

### [rdr.DocAsQuerySearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/doc-as-query/#api-docasquerysearch)

`"doc_as_query"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/doc-as-query.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.DocAsQuerySearch(depth=4, branching=3, root_branching=None, dedup='level', beam=None, path_score='raw')`

Document-as-query expansion (COR-style, without COR's LLM aspect queries): same geometry, eligibility and deduplication as [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch), but each child searches with the selected document's own index vector instead of an encoded state.

Read it out with [PostOrderRRF](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-postorderrrf) for COR's own aggregation, or with the default global readout.

**Parameters**

- `depth` (`int`, default `4`): `H`, levels including the root (the root is still an encoded query).
- `branching` (`int`, default `3`): `b`, documents each state promotes to queries.

**Advanced parameters (4)**

- `root_branching` (`int | None`, default `None`): Selections of the root (defaults to `branching`).
- `dedup` (`str`, default `'level'`): Selection rule, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch).
- `beam` (`int | None`, default `None`): Optional beam width, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch).
- `path_score` (`str`, default `'raw'`): `"raw"` path scores, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch).

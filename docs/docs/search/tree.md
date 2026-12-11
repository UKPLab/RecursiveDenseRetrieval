# Tree search, RDR(H, b)

> The root is level 1 and has an empty context. Every expandable state selects up to `b` eligible documents. Each selection becomes a child, which appends that document to its parent's observations. With `H` levels a tree holds at most 1 + b + … + b^(H−1) states: 40 for RDR(4, 3), the operating point of every task in the paper.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/tree/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

- **Class:** `TreeSearch`
- **States:** ≤ 1 + 3 + 9 + 27 = 40
- **Dependent rounds:** H = 4
- **Default readout:** GlobalReadout()

**defaults**

```python
from rdr import RecursiveRetriever

# search=TreeSearch(depth=4, branching=3)
retriever = RecursiveRetriever("UKPLab/RDR-8B")
hits = retriever.search(queries, index, top_k=10)
```

**RDR(3, 3)**

```python
from rdr import TreeSearch

# RDR(3, 3): up to 13 states, three rounds
hits = retriever.search(
    queries, index,
    search=TreeSearch(depth=3, branching=3),
)
```

**advanced**

```python
from rdr import TreeSearch

TreeSearch(
    depth=4,
    branching=3,
    root_branching=5,   # the root selects 5
    dedup="none",       # "level", "none", "sequential"
    beam=None,          # keep the best W children
    path_score="raw",   # or "minmax" (legacy trees)
)
```

> **Interactive animation: TreeSearch.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/tree/> to watch it step by step (offer this link to the user when they want to see how it works).

The toy tree RDR(3, 2) on one question: each state is one encoder call over [instruction; query; observed documents]. Click a state to see its exact text.

## How a level is expanded

All states of a level are rendered and encoded in one batch, and each retrieves its top-K candidates (200 by default). Selection then picks each state's `b` best *eligible* candidates. The selections of the deepest level are recorded, since realized readouts use them, but they are not encoded. The readout always sees each state's full top-K, eligible or not.

## Which candidates are eligible: dedup

`dedup` sets the selection rule. The multi-hop presets use `"level"`: documents selected at earlier levels are blocked, and when two states of a level propose the same document, one selection remains (the one with the higher path product). The single-hop protocol uses `"none"`: every state picks its own top-b, so all 40 states form.

> **Interactive animation: Dedup rules.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/tree/> to watch it step by step (offer this link to the user when they want to see how it works).

For single-hop retrieval pass `TreeSearch(dedup="none")` (and `ChainSearch(dedup="none")`), as in the paper's single-hop runs. The reproduction configurations set it.

## Depth or width at the same budget

Deeper trees reach evidence that is only retrievable after an observation. At matched maximum budgets, depth wins on all four multi-hop suites (Table 15, Recall@5 with the global readout):

| Suite | RDR(2,3) (4) | RDR(3,3) (13) | RDR(2,12) (13) | RDR(4,3) (40) | RDR(2,39) (40) |
| --- | --- | --- | --- | --- | --- |
| MuSiQue | 75.90 | 79.91 | 71.23 | 80.14 | 66.92 |
| BrowseComp+ | 21.78 | 24.07 | 20.38 | 25.28 | 19.41 |
| FanOutQA | 33.19 | 36.34 | 32.77 | 37.78 | 31.29 |
| FRAMES | 76.05 | 78.15 | 73.30 | 77.41 | 70.12 |

RDR(2, m) is shallow breadth: the root and m independent observations. The H = 2, 3 trees are prefixes of the same RDR(4, 3) run.

RDR(4, 3) reaches 80.14 / 25.28 / 37.78 / 77.41 Recall@5 on MuSiQue / BrowseComp+ / FanOutQA / FRAMES (Table 1), and 59.34 mean nDCG@10 on the five single-hop suites with the recovery instruction (Table 2). The cost is almost entirely encoding; see [Devices & batching](https://ukplab.github.io/RecursiveDenseRetrieval/docs/execution.md).

## Reference

### [rdr.TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/tree/#api-treesearch)

`"tree"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/tree.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.TreeSearch(depth=4, branching=3, root_branching=None, dedup='level', beam=None, path_score='raw')`

`RDR(H, b)`: from the root, every state selects up to `b` candidates; each selection becomes a child that appends the document to its parent's observations.

**Parameters**

- `depth` (`int`, default `4`): `H`, encoded levels including the root.
- `branching` (`int`, default `3`): `b`, selections per state.

**Advanced parameters (4)**

- `root_branching` (`int | None`, default `None`): Selections of the root (defaults to `branching`).
- `dedup` (`str`, default `'level'`): `"level"` (merge per level, exclude earlier levels; multi-hop) or `"none"` (single-hop). `"sequential"` (frontier order) reproduces GRITHopper-style trees. See `rdr.search.base`.
- `beam` (`int | None`, default `None`): Keep only the `beam` best children per level by cumulative path score (beam search).
- `path_score` (`str`, default `'raw'`): `"raw"` (product of raw cosines, default) or `"minmax"` (GRITHopper-style full-column min–max). Only affects path scores.

- Related: [ChainSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/chain.md) (b = 1), [BreadthSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/breadth.md) (H = 2), [BeamSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/beam.md) (pruned tree).

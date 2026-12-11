# Breadth search, RDR(2, m)

> The root and `m` independently observed candidates. Each of the root's top-`m` documents is appended to the root once, and the `m` states are encoded in one batch. The global readout weights the root and the mean of the `m` observations equally (Eq. 3 of the paper).

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/breadth/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

- **Class:** `BreadthSearch`
- **States:** 1 + m
- **Dependent rounds:** 2
- **Readout:** r(d) = ½ p_q0(d) + ½ · (1/m) Σ_v p_v(d)

**defaults**

```python
from rdr import BreadthSearch

# RDR(2, 8): 9 encodings in two rounds
hits = retriever.search(queries, index,
                        search=BreadthSearch(width=8))
```

**single-hop**

```python
retriever = RecursiveRetriever(
    "UKPLab/RDR-8B",
    prompts="single-hop",
    query_max_length=2048,
)
hits = retriever.search(queries, index,
                        search=BreadthSearch(width=8),
                        instruction=root)
```

> **Interactive animation: BreadthSearch.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/breadth/> to watch it step by step (offer this link to the user when they want to see how it works).

## A low-cost operating point for single-hop retrieval

On single-hop suites, two batched rounds already improve on the paired root by 0.77, 1.51 and 1.59 mean nDCG@10 at m = 2, 8 and 16 (Table 2, separate single-observation configuration with a 2048-token query budget):

| Configuration | BRIGHT | NanoBEIR | ToolRet | CoIR | TopiOCQA | Avg. |
| --- | --- | --- | --- | --- | --- | --- |
| RDR(2, 2) | 29.90 | 67.49 | 47.62 | 78.79 | 64.00 | 57.56 |
| RDR(2, 8) | 30.16 | 67.96 | 48.08 | 78.84 | 66.49 | 58.31 |
| RDR(2, 16) | 30.35 | 68.01 | 47.99 | 78.84 | 66.73 | 58.38 |
| RDR(4, 3), recovery tree | 30.84 | 68.13 | 48.04 | 78.88 | 70.79 | 59.34 |

## Width does not replace depth on multi-hop

At matched maximum budgets the tree wins on every multi-hop suite. RDR(3, 3) beats RDR(2, 12) at 13 states, and RDR(4, 3) beats RDR(2, 39) at 40 states by 5.87 to 13.22 Recall@5 (Table 15). Evidence that is only retrievable after an observation needs a second level.

Breadth saturates early on single-hop suites: moving from 8 to 39 observations changes BRIGHT by +0.16 and NanoBEIR by 0.00 nDCG@10 (Table 16).

## Reference

### [rdr.BreadthSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/breadth/#api-breadthsearch)

`"breadth"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/breadth.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.BreadthSearch(width=8, dedup='level')`

Shallow breadth `RDR(2, m)`: the root and `m` independently observed candidates (Eq. 3), `1 + m` encodings in two dependent rounds.

**Parameters**

- `width` (`int`, default `8`): `m`, the root's top-`m` candidates; each is observed by one level-2 state.

**Advanced parameters (1)**

- `dedup` (`str`, default `'level'`): Selection rule, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch) (only the root selects, so the modes coincide).

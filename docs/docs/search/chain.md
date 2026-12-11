# Chain search

> One state per level: the root selects its best document, the child observes it and selects the next, and so on. `ChainSearch(depth=H)` is `TreeSearch(H, branching=1)`. It is the refinement chain of DC-PRF. Read out globally instead of by its last state, it is the most efficient instantiation of RDR.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/chain/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

- **Class:** `ChainSearch`
- **States:** H (4)
- **Dependent rounds:** H
- **As in:** DC-PRF (refinement chain)

**defaults**

```python
from rdr import ChainSearch

# 4 states, global readout
hits = retriever.search(queries, index,
                        search=ChainSearch(depth=4))
```

**prior readouts**

```python
from rdr import ChainSearch
from rdr import RootInterpolation, TerminalState

chain = ChainSearch(depth=4)

# the last state alone
retriever.search(queries, index, search=chain,
                 readout=TerminalState())

# as in DC-PRF
retriever.search(queries, index, search=chain,
                 readout=RootInterpolation(lam=0.8))
```

**single-hop**

```python
retriever = RecursiveRetriever("UKPLab/RDR-8B",
                               prompts="single-hop")
retriever.search(
    queries, index,
    search=ChainSearch(depth=4, dedup="none"),
    instruction=root,
)
```

> **Interactive animation: ChainSearch.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/chain/> to watch it step by step (offer this link to the user when they want to see how it works).

## The readout decides

The same four chain states give very different rankings depending on the readout (Table 30, Recall@5). Reading only the last state loses the root's evidence. Interpolating it with the root, as DC-PRF does, recovers part of it. Reading every state globally keeps all of it:

| Chain readout | MuSiQue | BrowseComp+ | FanOutQA | FRAMES | Mean |
| --- | --- | --- | --- | --- | --- |
| Root query (reference) | 58.51 | 16.87 | 28.63 | 66.77 | 42.70 |
| Terminal state | 36.27 | 17.46 | 28.98 | 46.06 | 32.19 |
| Root-interpolated, λ = 0.8 (as in DC-PRF) | 61.73 | 18.93 | 29.42 | 68.62 | 44.68 |
| Global readout | 80.72 | 23.13 | 37.70 | 74.09 | 53.91 |
| Tree RDR(4, 3), global readout | 80.14 | 25.28 | 37.78 | 77.41 | 55.15 |

Four chained encodings reach 80.72 Recall@5 on MuSiQue at 0.15 s per question (Table 18). On single-hop suites the chain with the global readout reaches 57.95 mean nDCG@10, against 54.31 for its terminal state and 57.57 for DC-PRF's interpolation (Tables 3b, 24, 27).

Branching adds significant Recall@5 over the aggregated chain on BrowseComp+ (+2.14) and FRAMES (+3.32), but not on MuSiQue or FanOutQA (Appendix H). Readouts for chains are on [Realized paths](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) and [Interpolation & Assembly](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based.md).

## Reference

### [rdr.ChainSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/chain/#api-chainsearch)

`"chain"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/chain.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.ChainSearch(depth=4, dedup='level')`

A single chain of `H` states: `TreeSearch(H, branching=1)`.

**Parameters**

- `depth` (`int`, default `4`): `H`, encoded states of the chain including the root.

**Advanced parameters (1)**

- `dedup` (`str`, default `'level'`): Selection rule, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch); with one state per level `"level"` and `"sequential"` coincide (the chain never revisits a selected document).

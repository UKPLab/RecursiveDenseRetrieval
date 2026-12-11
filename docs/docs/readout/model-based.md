# Interpolation & Assembly

> Two readouts use the encoder or the index again. Root interpolation searches once more with a mixed query vector. Assembly encodes the growing selected set ten times to pick complementary evidence from a candidate pool.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

## Root interpolation (DC-PRF)

A refinement chain read out by its last state loses the root. DC-PRF interpolates the two vectors and searches again: `normalize(λ·z_root + (1 − λ)·z_last)`, with λ = 0.8. Cosine is linear in the query vector, so this ranks by `λ·ℓ_root(d) + (1 − λ)·ℓ_last(d)` over the whole index. The intermediate states still play no part.

```python
from rdr import ChainSearch, RootInterpolation

# as in DC-PRF: one extra lookup
hits = retriever.search(
    queries, index,
    search=ChainSearch(depth=4),
    readout=RootInterpolation(lam=0.8),
)
```

> **Interactive animation: RootInterpolation.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based/> to watch it step by step (offer this link to the user when they want to see how it works).

| Chain readout | Multi-hop R@5 (mean) | Single-hop nDCG@10 (mean) |
| --- | --- | --- |
| Terminal state | 32.19 | 54.31 |
| Root-interpolated, λ = 0.8 (as in DC-PRF) | 44.68 | 57.57 |
| Root-interpolated, λ = 0.5 | 45.34 | 57.75 |
| Root-interpolated, λ = 0.2 | 37.86 | 56.37 |
| Global readout of the same chain | 53.91 | 57.95 |

Tables 3, 24, 27, 30. λ = 0.5 and 0.2 were run without selection.

## Assembly (set-conditioned selection)

Tree states see their ancestor path, not sibling branches, so different paths can retrieve redundant evidence. Assembly adds a horizontal step that uses the same encoder. Starting from `S₀ = ∅`, it encodes `[ι; q; ctx(S_j)]` and adds the pool document with the highest cosine that is not yet in `S`. This repeats ten times (Eq. 9). The pool is the base readout's top-50: ten pool-restricted encoder calls, not full-index searches.

```python
from rdr import Assembly, RootReadout

# tree pool (Table 1, + Assembly)
hits = retriever.search(
    queries, index,
    readout=Assembly(pool=50, n=10),
)
# root pool: no tree needed
hits = retriever.search(
    queries, index,
    readout=Assembly(base=RootReadout(), pool=50),
)
```

> **Interactive animation: Assembly.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based/> to watch it step by step (offer this link to the user when they want to see how it works).

| Pool (Recall@5 / @10) | MuSiQue | BrowseComp+ | FanOutQA | FRAMES |
| --- | --- | --- | --- | --- |
| A: root top-50 | 58.51 / 65.99 | 16.87 / 23.10 | 28.63 / 42.72 | 66.77 / 76.83 |
| B: A + Assembly | 70.32 / 73.15 | 21.40 / 27.09 | 44.33 / 56.81 | 77.33 / 81.64 |
| C: tree top-50 | 80.06 / 87.49 | 24.98 / 33.29 | 37.92 / 56.99 | 77.59 / 86.54 |
| D: C + Assembly (Table 1) | 79.62 / 82.86 | 23.63 / 30.23 | 49.29 / 63.52 | 79.20 / 83.43 |

Table 34. On the chained suites the tree alone wins and Assembly costs Recall@5; on the coverage suites Assembly on the tree pool is best (+11.51 Recall@5 on FanOutQA, +1.79 on FRAMES over the tree in Table 1).

Assembly returns exactly `n` documents from the pool first, then the rest of the base ranking. It is an optional extension, reported separately from the primary tree.

## Reference

### [rdr.RootInterpolation](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based/#api-rootinterpolation)

`"root_interpolation"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/model_based.py)

`class rdr.RootInterpolation(lam=0.8, top_k=200)`

DC-PRF's readout on a chain: one extra lookup with `normalize(lam * z_root + (1 - lam) * z_last)`.

**Parameters**

- `lam` (`float`, default `0.8`): Root weight (DC-PRF: 0.8).

**Advanced parameters (1)**

- `top_k` (`int`, default `200`): Candidates returned.

### [rdr.Assembly](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based/#api-assembly)

`"assembly"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/model_based.py)

`class rdr.Assembly(base=None, pool=50, n=10, role='assembly')`

Set-conditioned selection.

Starting from `S_0 = {}`, `n` times: render `[iota_set; q; ctx(S_j)]`, encode it and add the pool document with the highest cosine not yet in `S`. The pool is the base readout's top-`pool`.

**Parameters**

- `pool` (`int`, default `50`): Pool size.
- `n` (`int`, default `10`): Documents selected.

**Advanced parameters (2)**

- `base` (`Readout | None`, default `None`): Readout that forms the pool (default: the global readout).
- `role` (`str`, default `'assembly'`): Rendering role of the set-conditioned state (`"assembly"`).

### [rdr.StateReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based/#api-statereadout)

`"state"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/model_based.py)

`class rdr.StateReadout(level=None)`

Ranking of the state at `level` (default: the deepest) — e.g. joint feedback, or the terminal state of a chain. With several states at that level the one with the best path score is used.

**Parameters**

- `level` (`int | None`, default `None`): Level whose state is read (1 = root; `None` = the deepest encoded level).

StateReadout reads one state alone, e.g. the joint vector of [joint feedback](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/joint-feedback.md).

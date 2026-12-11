# Realized paths

> The outputs of prior recursive retrievers rank only the documents the search selected (the realized set `E`), each by the score of its own path. `rdr` keeps them for comparison. Because the default readout of every search is the global readout, a realized readout is used only when you pass it.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

**path product**

```python
from rdr import Backfill, PathProduct

# multi-hop
hits = retriever.search(queries, index,
                        readout=PathProduct())
# single-hop protocol: complete with the root
hits = retriever.search(
    queries, index,
    readout=Backfill(PathProduct()),
)
```

**chain order**

```python
from rdr import BeamSearch, ChainOrder
from rdr import ProbabilityChain, SequenceSum

beam = BeamSearch(width=5)
# as in BeamDR: sum of log-probabilities
retriever.search(queries, index, search=beam,
                 readout=ProbabilityChain())
# as in MDR: sum of raw cosines
retriever.search(queries, index, search=beam,
                 readout=SequenceSum())
retriever.search(queries, index, search=beam,
                 readout=ChainOrder(score="product"))
```

**terminal state**

```python
from rdr import ChainSearch, TerminalState

retriever.search(queries, index,
                 search=ChainSearch(depth=4),
                 readout=TerminalState())
```

> **Interactive animation: Realized readouts.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized/> to watch it step by step (offer this link to the user when they want to see how it works).

- `PathProduct`: `score(d) = max over selections of d of Π ℓ` along the path, the product of raw cosines. Cosines are below one, so the product only shrinks with depth, and the root's picks lead the list.
- `ChainOrder(score)`: the complete chains (the selections of the deepest level) are sorted by their score and emitted one after another in hop order, skipping duplicates. `SequenceSum` sums raw cosines (MDR); `ProbabilityChain` sums the log sparse-softmax probabilities of each hop (BeamDR).
- `TerminalState`: the deepest state with the best path score, read alone.
- `Backfill(readout)` completes a list with the root ranking. The paper's single-hop tables do this before computing nDCG@10.

Realized readouts include the selections of the deepest level and the paths a beam pruned: `E` is every document some state selected.

## On the RDR tree

| Readout of one RDR(4, 3) traversal | MuSiQue | BC+ | FanOutQA | FRAMES | Mean |
| --- | --- | --- | --- | --- | --- |
| Path product, on E | 75.97 | 21.63 | 36.44 | 76.71 | 52.69 |
| MDR sequence sum, on E | 57.55 | 16.32 | 45.64 | 72.14 | 47.91 |
| Global readout | 80.14 | 25.28 | 37.78 | 77.41 | 55.15 |

Recall@5 (Table 21). MDR's sequence scoring is lower than the path product on three suites and higher on FanOutQA, where whole chains diversify the evidence set.

On single-hop suites (nDCG@10, completed with the root ranking, Table 27), the path product reaches 57.65, the MDR sequence sum 51.48 and the chain's terminal state 54.31, against 59.34 for the global readout and 56.78 for the root. Beam outputs are on the [beam page](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/beam.md).

## Reference

### [rdr.PathProduct](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized/#api-pathproduct)

realized · request explicitly · `"path_product"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.PathProduct()`

`score(d) = max over selections of d of prod_i l_i` — the product of the selecting scores along the path (raw cosines, or min–max scores for `TreeSearch(path_score="minmax")`).

Raw cosines are below one, so a path product can only shrink along a path: the root's picks lead the list.

### [rdr.ChainOrder](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized/#api-chainorder)

realized · request explicitly · `"chain_order"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.ChainOrder(score='logprob')`

Complete chains in hop order, as returned by beam retrievers.

The complete paths (the selections of the deepest states) are sorted by `score` and emitted one after another, each in hop order, duplicates skipped:

- `"logprob"` — sum of the states' log sparse-softmax probabilities (BeamDR's probability chain),
- `"sum"` — sum of raw cosines (MDR's sequence score),
- `"product"` — product of raw cosines.

Ties break by the path.

**Parameters**

- `score` (`str`, default `'logprob'`): Path score that orders the complete chains: `"logprob"`, `"sum"` or `"product"`.

### [rdr.SequenceSum](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized/#api-sequencesum)

realized · request explicitly · `"sequence_sum"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.SequenceSum()`

MDR's sequence score: complete chains ordered by the sum of raw cosines (`ChainOrder("sum")`).

### [rdr.ProbabilityChain](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized/#api-probabilitychain)

realized · request explicitly · `"probability_chain"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.ProbabilityChain()`

BeamDR's probability chain: complete chains ordered by the product of state softmax probabilities (`ChainOrder("logprob")`).

### [rdr.TerminalState](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized/#api-terminalstate)

`"terminal"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.TerminalState()`

The last state of a chain alone (its raw cosine ranking). With several deepest states the one with the best path score is used.

### [rdr.SelectedSet](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized/#api-selectedset)

realized · request explicitly · `"selected_set"` · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.SelectedSet()`

The realized set `E` in selection order (TreeHop-style union output).

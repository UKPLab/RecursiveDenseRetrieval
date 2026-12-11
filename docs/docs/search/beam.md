# Beam search

> The root selects `W` documents. At every level each surviving path proposes its `W` best candidates that were not selected before. Proposals of the same document keep the path with the highest product of raw cosines, and the `W` best paths by that product survive. This is the search of MDR and BeamDR, run with RDR's encoder.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/beam/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

- **Class:** `BeamSearch`
- **States:** ≤ 1 + (H − 1)·W
- **Default readout:** GlobalReadout()
- **As in:** MDR, BeamDR

**defaults**

```python
from rdr import BeamSearch

# global readout over the beam's states
hits = retriever.search(queries, index,
                        search=BeamSearch(width=5))
```

**realized outputs**

```python
from rdr import BeamSearch
from rdr import ProbabilityChain, SequenceSum

beam = BeamSearch(width=5, depth=4)

# as in BeamDR
retriever.search(queries, index, search=beam,
                 readout=ProbabilityChain())
# as in MDR
retriever.search(queries, index, search=beam,
                 readout=SequenceSum())
```

**40-state budget**

```python
# W = 13: at most 1 + 3 * 13 = 40 states,
# the ceiling of RDR(4, 3)
retriever.search(queries, index,
                 search=BeamSearch(width=13, depth=4))
```

> **Interactive animation: BeamSearch.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/beam/> to watch it step by step (offer this link to the user when they want to see how it works).

The global readout stays the default: a beam is just another way to form states. The outputs that beam retrievers return, complete chains ordered by their own score, are realized readouts. You request them explicitly ([Realized paths](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md)).

## Same beam, different readouts

| Beam readout | MuSiQue | BrowseComp+ | FanOutQA | FRAMES | Mean |
| --- | --- | --- | --- | --- | --- |
| W = 5 · global readout | 80.27 | 25.60 | 37.57 | 76.01 | 54.86 |
| W = 5 · probability chain (as in BeamDR) | 55.51 | 15.35 | 45.09 | 69.24 | 46.30 |
| W = 5 · sequence sum (as in MDR) | 53.94 | 13.17 | 44.41 | 67.37 | 44.72 |
| W = 5 · path product | 58.89 | 16.87 | 28.63 | 66.83 | — |
| W = 13 · global readout | 78.59 | 24.32 | 37.11 | 75.50 | 53.88 |
| W = 13 · probability chain (as in BeamDR) | 48.17 | 12.23 | 41.30 | 60.81 | 40.63 |
| W = 13 · sequence sum (as in MDR) | 47.12 | 9.54 | 40.86 | 58.41 | 38.98 |
| W = 13 · path product | 58.74 | 16.87 | 28.63 | 66.83 | 42.77 |

Recall@5, RDR-8B, raw cosine scores (Tables 30, 33). The path product ranks all hop-1 picks first and therefore matches the root in its top positions. On FanOutQA the chain outputs lead, because whole chains cover more distinct evidence groups.

On single-hop suites, a 13-wide beam read out globally reaches 59.60 mean nDCG@10, 0.25 above the tree. The chain outputs of the same beam fall 19–23 points below the root: beam retrievers output full chains one after another, so the first chain's later hops take ranks that the root's top hits held (Table 24).

## Reference

### [rdr.BeamSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/beam/#api-beamsearch)

`"beam"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/beam.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.BeamSearch(width=5, depth=4, proposals=None)`

Beam search over observation paths, as in MDR / BeamDR.

The root selects `W` candidates. At every level each path proposes its `W` best candidates not selected before; proposals of one document keep the path with the highest product of raw cosines, and the `W` best paths survive. Every proposed document counts as selected. A width-`W` beam has at most `1 + (H-1) W` states (`W = 13` matches the 40-state ceiling of `RDR(4, 3)`).

The default readout stays [GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-globalreadout); the beam retrievers' own outputs are [ProbabilityChain](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-probabilitychain) (BeamDR) and [SequenceSum](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-sequencesum) (MDR).

**Parameters**

- `width` (`int`, default `5`): `W`, surviving paths per level; also the root's selections.
- `depth` (`int`, default `4`): `H`, encoded levels including the root.

**Advanced parameters (1)**

- `proposals` (`int | None`, default `None`): Candidates each path proposes per level (defaults to `width`).

# Search × readout

> Two choices define a recursive retriever. The **search** decides which states the encoder sees, and the **readout** decides how their scores become one ranking. In `rdr` both are arguments of one call. Pseudo-relevance feedback, refinement chains, beam retrieval and document-as-query expansion are combinations of the two, and RDR is the learned tree read out globally (Figure 2 of the paper).

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/search-and-readout/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

**prior families**

```python
from rdr import *   # the classes below

families = {
    "as in ANCE-PRF": dict(
        search=JointFeedback(m=3),
        readout=StateReadout(level=2)),
    "as in DC-PRF": dict(
        search=ChainSearch(depth=4),
        readout=RootInterpolation(lam=0.8)),
    "as in BeamDR": dict(
        search=BeamSearch(width=5),
        readout=ProbabilityChain()),
    "as in COR": dict(
        search=DocAsQuerySearch(depth=4, branching=3),
        readout=PostOrderRRF()),
    "RDR": dict(
        search=TreeSearch(depth=4, branching=3),
        readout=GlobalReadout()),
}
for name, kw in families.items():
    hits = retriever.search(queries, index, **kw)
```

**global readout**

```python
# the same searches, read out globally
searches = [
    ChainSearch(depth=4),
    BeamSearch(width=13),
    DocAsQuerySearch(depth=4, branching=3),
]
for search in searches:
    # readout=GlobalReadout() by default
    hits = retriever.search(queries, index,
                            search=search)
```

> **Interactive animation: Figure 2 as code.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/search-and-readout/> to watch it step by step (offer this link to the user when they want to see how it works).

Each family on the toy question. Numbers under each family are the paper's change over the root query with the same encoder.

## Prior inference forms with RDR's encoder

| Configuration | Search / readout | Multi-hop R@5 | Single-hop nDCG@10 |
| --- | --- | --- | --- |
| Root query | — | 42.70 | 56.78 |
| as in ANCE-PRF | joint feedback / single vector | 38.15 | 52.71 |
| as in DC-PRF | chain / last state, root-interpolated | 44.68 | 57.57 |
| as in BeamDR | beam (W=5 / 13) / probability chain | 46.30 / 40.63 | n/a* |
| as in MDR | beam (W=5 / 13) / sequence sum | 44.72 / 38.98 | n/a* |
| as in COR | document-as-query tree / rank fusion | 30.08 | n/a* |
| RDR | learned tree / global readout | 55.15 | 59.34 |

Table 3a: the inference forms of prior retrievers run with RDR-8B and the same index, without their training. * Built to return chains or paper sets; single-hop values are in Table 24.

## The readout, not the search, is decisive

| Search / readout | Multi-hop R@5 | Single-hop nDCG@10 |
| --- | --- | --- |
| chain / terminal state | 32.19 | 54.31 |
| chain / global readout | 53.91 | 57.95 |
| beam (W=13) / path product | 42.77 | 56.68 |
| beam (W=13) / global readout | 53.88 | 59.60 |
| learned tree / path product | 52.69 | 57.65 |
| document-as-query tree / global readout | 40.41 | 55.03 |

Table 3b: RDR's states on each search under three readouts.

With the global readout, chain, beam and tree reach 53.9–55.2 mean Recall@5 and 58.0–59.6 nDCG@10. The states must be learned, though: with document-as-query expansion instead of learned updates, the same global readout loses 14.7 points. Every combination with its per-suite numbers is in the [configurator](https://ukplab.github.io/RecursiveDenseRetrieval/docs/combinations.md).

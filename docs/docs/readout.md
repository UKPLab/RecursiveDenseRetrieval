# How states become a ranking

> A readout maps one saved traversal to one ranking. It only reads the states' candidates and scores, so any number of readouts can be compared on identical states, without encoding again.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

[Global (default)

what search() uses unless told otherwise

every retained candidate of every state, level-balanced mean of sparse softmax distributions (Eq. 1)

GlobalReadoutRootReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/global.md)[Realized paths

outputs of beam retrievers and path-scored trees; request explicitly

only the documents the search selected, each by its own path

PathProductChainOrderSequenceSumProbabilityChainTerminalStateSelectedSet](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md)[Fusion rules

ablations of the aggregation; post-order RRF is COR's

the same per-state lists as the global readout, fused by rank or by other score rules

RRFPostOrderRRFBordaCombMNZMaxOverStates](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/fusion.md)[Interpolation & Assembly

the only readouts that use the encoder or the index again

one state, or a new query vector / set-conditioned encoder calls

StateReadoutRootInterpolationAssembly](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based.md)[Views

the optional + recovery row of Table 1

readouts of several views of the same traversal, fused by z-agreement

ZAgreementrecovery_fusionrecovery_view_readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md)

**The global readout is the default for every search**, including beam and chain. A realized readout (a beam's chains, a path product, a chain's last state) is used only when you pass it: `search(..., readout=ProbabilityChain())`. The reference marks these readouts with *realized · request explicitly*.

```python
from rdr import GlobalReadout, PathProduct, ProbabilityChain, RRF, recovery_fusion

traversals = retriever.traverse(queries, index, views=["recovery"])   # one search, all states kept
readouts = {"global": GlobalReadout(), "path product": PathProduct(), "BeamDR": ProbabilityChain(),
            "RRF": RRF(), "+ recovery": recovery_fusion()}
rankings = {name: retriever.read(traversals, index, r) for name, r in readouts.items()}
```

## The readout matters more than the search

Table 3b of the paper reads the same traversals with different readouts (RDR-8B, same index). With the global readout, chain, beam and tree land within 1.3 Recall@5 of each other. Reading the same states by their last state or by path products costs 2.5 (tree), 11.1 (beam) and 21.7 (chain) points.

| Search / readout | Multi-hop R@5 | Single-hop nDCG@10 |
| --- | --- | --- |
| chain / terminal state | 32.19 | 54.31 |
| chain / global readout | 53.91 | 57.95 |
| beam (W=13) / path product | 42.77 | 56.68 |
| beam (W=13) / global readout | 53.88 | 59.60 |
| learned tree / path product | 52.69 | 57.65 |
| document-as-query tree / global readout | 40.41 | 55.03 |

Mean Recall@5 over MuSiQue, BrowseComp+, FanOutQA and FRAMES; mean nDCG@10 over five single-hop suites (recovery instruction; CoIR on a 17,901-query sample). Single-hop path products are completed with the root ranking. Tree with the global readout: 55.15 / 59.34.

Per-suite numbers of every combination are in the [configurator](https://ukplab.github.io/RecursiveDenseRetrieval/docs/combinations.md). All readouts are listed with every parameter in the [API reference](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-globalreadout).

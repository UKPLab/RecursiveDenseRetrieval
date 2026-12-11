# Recovery fusion

> Because the instruction is part of the state, the same observations encoded under another role give another view. The recovery view re-encodes every proposal of a continuation tree. It marks the path's last document as `Retrieved (incorrect):` and uses the chain-recovery instruction. It never changes which states were expanded. Its readout is fused with the primary readout by z-agreement.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

**one call**

```python
from rdr import recovery_fusion

# the recovery view is encoded automatically
hits = retriever.search(queries, index,
                        readout=recovery_fusion())
```

**explicit**

```python
from rdr import GlobalReadout, ZAgreement
from rdr import recovery_view_readout

travs = retriever.traverse(queries, index,
                           views=["recovery"])
fused = retriever.read(travs, index, ZAgreement(
    GlobalReadout(), recovery_view_readout(),
    weights=[1.0, 1.0], group_reduce=("max", "last"),
))
# "recovery alone" (Table 20)
alone = retriever.read(travs, index,
                       recovery_view_readout())
```

> **Interactive animation: recovery_fusion.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion/> to watch it step by step (offer this link to the user when they want to see how it works).

## z-agreement

Each view `v` is standardized on its own scored support, `z_v(d) = (r_v(d) − μ_v) / σ_v`, using the sample standard deviation (σ = 0 counts as 1). A document missing from a view receives that view's minimum z. The fused score is the sum, `s(d) = ẑ_primary(d) + ẑ_recovery(d)` (Eq. 4–8). Each view is cut to its top 200 before standardization.

### How the recovery view is read

- One recovery state per proposal of the tree, rendered with the proposal's path and the chain-recovery instruction.
- Per state, the raw cosines are min–max normalized over the whole index column, then turned into a sparse softmax over the top-200 (τ = 0.05).
- The states' distributions are summed, without the root and without level balancing (`recovery_view_readout()`).

## Results

| Readout of one RDR(4, 3) traversal | MuSiQue | BrowseComp+ | FanOutQA | FRAMES |
| --- | --- | --- | --- | --- |
| Primary levels (global readout) | 80.14 | 25.28 | 37.78 | 77.41 |
| Recovery alone | 80.47 | 24.73 | 40.31 | 76.22 |
| Primary + recovery (z-agreement) | 81.45 | 25.28 | 40.66 | 77.89 |

Recall@5 (Tables 1, 20). The fusion improves Recall@5 by 1.31, less than 0.01, 2.88 and 0.49 points; the mean gain is 1.17.

Recovery fusion is an optional extension. It costs one extra encoding per proposal and is reported separately from the primary tree. On single-hop suites the recovery instruction drives the primary tree itself ([Instructions](https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/instructions.md)).

## Reference

### [rdr.recovery_fusion](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion/#api-recovery_fusion)

[guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/views.py)

`rdr.recovery_fusion(view='recovery')`

The primary global readout fused with the recovery view by z-agreement.

**Parameters (1)**

- `view` (`str`, default `'recovery'`): Name of the recovery view.

### [rdr.recovery_view_readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion/#api-recovery_view_readout)

[guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/views.py)

`rdr.recovery_view_readout(view='recovery')`

The recovery view read out alone: every recovery state contributes a sparse softmax of its full-column min–max scores, summed without level balancing and without the root.

**Parameters (1)**

- `view` (`str`, default `'recovery'`): Name of the recovery view (`SearchEngine` views are named `"recovery"` by default).

### [rdr.ZAgreement](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion/#api-zagreement)

`"z_agreement"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/views.py)

`class rdr.ZAgreement(*readouts, weights=None, group_reduce=None, view_top_k=200, output_top_k=None)`

Fuse the readouts of two (or more) views of the same traversal by z-agreement (Eq. 4–8).

Each view is cut to its top `view_top_k` entries and, on chunked corpora, pooled per document (`group_reduce` per view: `"max"` or `"last"`) before standardization.

Example (the multi-hop tree fused with its recovery view):

```
ZAgreement(GlobalReadout(), recovery_view_readout())
```

**Parameters**

- `*readouts` (`Readout`, required): Two or more readouts, usually of different views (e.g. `GlobalReadout()` and `recovery_view_readout()`).
- `weights` (`Sequence[float] | None`, default `None`): Weight of each view's z-scores (default: equal weights).

**Advanced parameters (3)**

- `group_reduce` (`Sequence[str] | None`, default `None`): Chunk-to-document pooling per view on chunked corpora, `"max"` or `"last"` (default: `"max"` for every view).
- `view_top_k` (`int | None`, default `200`): Entries of each view that are standardized.
- `output_top_k` (`int | None`, default `None`): Length of the fused ranking (`None` keeps the union of supports).

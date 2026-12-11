# Readouts

> How the states' scores become one ranking. Grouped as global, realized paths, fusion rules, model-based and views.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

[GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-globalreadout)[RootReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-rootreadout)[PathProduct](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-pathproduct)[ChainOrder](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-chainorder)[SequenceSum](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-sequencesum)[ProbabilityChain](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-probabilitychain)[TerminalState](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-terminalstate)[SelectedSet](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-selectedset)[RRF](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-rrf)[PostOrderRRF](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-postorderrrf)[Borda](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-borda)[CombMNZ](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-combmnz)[MaxOverStates](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-maxoverstates)[StateReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-statereadout)[RootInterpolation](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-rootinterpolation)[Assembly](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-assembly)[ZAgreement](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-zagreement)[recovery_fusion](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-recovery_fusion)[recovery_view_readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-recovery_view_readout)[Restrict](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-restrict)[Backfill](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-backfill)[Readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-readout)[ReadoutNeeds](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-readoutneeds)[ReadoutContext](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-readoutcontext)[make_readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-make_readout)

## Global

The default. Every retained candidate is scored by all states.

### [rdr.GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-globalreadout)

`"global"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/global.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/global_readout.py)

`class rdr.GlobalReadout(temperature=0.05, top_k=200, level_balanced=True, include_root=True, levels=None, normalization='softmax', output_top_k=200, view='primary')`

Level-balanced aggregation of sparse per-state score distributions (RDR's default readout).

**Parameters**

- `temperature` (`float`, default `0.05`): Softmax temperature `tau` over raw cosine scores.
- `top_k` (`int`, default `200`): Candidates retained per state, `|C_s|`.
- `level_balanced` (`bool`, default `True`): Average states within each level, then average non-empty levels (default). If `False` every state gets equal weight (flat CombSUM).
- `include_root` (`bool`, default `True`): Set `False` to aggregate levels >= 2 only.

**Advanced parameters (4)**

- `levels` (`Iterable[int] | None`, default `None`): Only aggregate these levels (prefix readouts such as `RDR(3,3)` of an `RDR(4,3)` run).
- `normalization` (`str`, default `'softmax'`): Per-state score map: `"softmax"` (default), `"raw"`, `"minmax"`, `"minmax_full"`.
- `output_top_k` (`int | None`, default `200`): Final sparse cut of the aggregated scores (`None` keeps everything).
- `view` (`str`, default `'primary'`): Which view of the traversal to read (`"primary"` or e.g. `"recovery"`).

### [rdr.RootReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-rootreadout)

`"root"` · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/global_readout.py)

`class rdr.RootReadout(top_k=None)`

The root query alone, `RDR(1,0)` / `q0`: its raw cosine ranking.

**Parameters (1)**

- `top_k` (`int | None`, default `None`): Cut the root's candidate list (`None` keeps the search's `candidate_k`).

## Realized paths

Rank only the documents the search selected, each by its own path. Request them explicitly.

### [rdr.PathProduct](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-pathproduct)

realized · request explicitly · `"path_product"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.PathProduct()`

`score(d) = max over selections of d of prod_i l_i` — the product of the selecting scores along the path (raw cosines, or min–max scores for `TreeSearch(path_score="minmax")`).

Raw cosines are below one, so a path product can only shrink along a path: the root's picks lead the list.

### [rdr.ChainOrder](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-chainorder)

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

### [rdr.SequenceSum](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-sequencesum)

realized · request explicitly · `"sequence_sum"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.SequenceSum()`

MDR's sequence score: complete chains ordered by the sum of raw cosines (`ChainOrder("sum")`).

### [rdr.ProbabilityChain](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-probabilitychain)

realized · request explicitly · `"probability_chain"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.ProbabilityChain()`

BeamDR's probability chain: complete chains ordered by the product of state softmax probabilities (`ChainOrder("logprob")`).

### [rdr.TerminalState](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-terminalstate)

`"terminal"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/realized.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.TerminalState()`

The last state of a chain alone (its raw cosine ranking). With several deepest states the one with the best path score is used.

### [rdr.SelectedSet](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-selectedset)

realized · request explicitly · `"selected_set"` · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/realized.py)

`class rdr.SelectedSet()`

The realized set `E` in selection order (TreeHop-style union output).

## Fusion rules over states

Classical fusion of the same states, as ablations.

### [rdr.RRF](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-rrf)

`"rrf"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/fusion.py)

`class rdr.RRF(k=60, level_balanced=False, top_k=200, output_top_k=200, view='primary')`

Reciprocal rank fusion of the states' ranked lists, `1/(k + rank)` with ranks from 1.

**Parameters**

- `k` (`int`, default `60`): RRF constant (60, as in Cormack et al.).
- `level_balanced` (`bool`, default `False`): Weight each state by `1 / (L |F_h|)` as the global readout does; `False` sums all states with weight one.

**Advanced parameters (3)**

- `top_k` (`int`, default `200`): Ranks of each state that are fused.
- `output_top_k` (`int | None`, default `200`): Length of the fused ranking (`None` keeps every candidate).
- `view` (`str`, default `'primary'`): Which view of the traversal to read (`"primary"` or e.g. `"recovery"`).

### [rdr.PostOrderRRF](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-postorderrrf)

`"rrf_postorder"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/fusion.py)

`class rdr.PostOrderRRF(k=60, top_k=200, output_top_k=200)`

COR-style post-order aggregation: each node's list is RRF-fused with its children's fused lists (recursively, leaves first) and the root's fused list is the output.

**Parameters**

- `k` (`int`, default `60`): RRF constant; COR's `1/(60 + r + 1)` with ranks `r` from 0 equals `k=60` with ranks from 1.

**Advanced parameters (2)**

- `top_k` (`int`, default `200`): Ranks of each node's own list that enter the fusion.
- `output_top_k` (`int | None`, default `200`): Length of the fused ranking (`None` keeps every candidate).

### [rdr.Borda](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-borda)

`"borda"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/fusion.py)

`class rdr.Borda(top_k=200, output_top_k=200, view='primary')`

Borda count over the states' top-K lists: `K - rank + 1` points per state.

**Parameters**

- `top_k` (`int`, default `200`): `K`, ranks of each state that receive points.

**Advanced parameters (2)**

- `output_top_k` (`int | None`, default `200`): Length of the fused ranking (`None` keeps every candidate).
- `view` (`str`, default `'primary'`): Which view of the traversal to read (`"primary"` or e.g. `"recovery"`).

### [rdr.CombMNZ](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-combmnz)

`"combmnz"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/fusion.py)

`class rdr.CombMNZ(level_balanced=True, temperature=0.05, top_k=200, normalization='softmax', output_top_k=200, view='primary')`

`(sum of normalized scores) x (number of states whose top-K contains the document)`.

`level_balanced=True` multiplies the global readout by the count (overlap-sensitive); `False` multiplies the flat sum.

**Parameters**

- `level_balanced` (`bool`, default `True`): Base score is the level-balanced global readout (`True`) or the flat mean.

**Advanced parameters (5)**

- `temperature` (`float`, default `0.05`): Softmax temperature of the per-state distributions.
- `top_k` (`int`, default `200`): Candidates retained per state; also defines the count.
- `normalization` (`str`, default `'softmax'`): Per-state score map, as in [GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-globalreadout).
- `output_top_k` (`int | None`, default `200`): Length of the fused ranking (`None` keeps every candidate).
- `view` (`str`, default `'primary'`): Which view of the traversal to read (`"primary"` or e.g. `"recovery"`).

### [rdr.MaxOverStates](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-maxoverstates)

`"max"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/fusion.py)

`class rdr.MaxOverStates(temperature=0.05, top_k=200, normalization='softmax', output_top_k=200, view='primary')`

`max_s p_s(d)`: the best normalized score any state gives the document.

**Parameters (5)**

- `temperature` (`float`, default `0.05`): Softmax temperature of the per-state distributions.
- `top_k` (`int`, default `200`): Candidates retained per state.
- `normalization` (`str`, default `'softmax'`): Per-state score map, as in [GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-globalreadout).
- `output_top_k` (`int | None`, default `200`): Length of the fused ranking (`None` keeps every candidate).
- `view` (`str`, default `'primary'`): Which view of the traversal to read (`"primary"` or e.g. `"recovery"`).

## Single state & model-based

Readouts that use one state, or encode and search again.

### [rdr.StateReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-statereadout)

`"state"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/model_based.py)

`class rdr.StateReadout(level=None)`

Ranking of the state at `level` (default: the deepest) — e.g. joint feedback, or the terminal state of a chain. With several states at that level the one with the best path score is used.

**Parameters**

- `level` (`int | None`, default `None`): Level whose state is read (1 = root; `None` = the deepest encoded level).

### [rdr.RootInterpolation](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-rootinterpolation)

`"root_interpolation"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/model_based.py)

`class rdr.RootInterpolation(lam=0.8, top_k=200)`

DC-PRF's readout on a chain: one extra lookup with `normalize(lam * z_root + (1 - lam) * z_last)`.

**Parameters**

- `lam` (`float`, default `0.8`): Root weight (DC-PRF: 0.8).

**Advanced parameters (1)**

- `top_k` (`int`, default `200`): Candidates returned.

### [rdr.Assembly](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-assembly)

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

## Views

Fuse readouts of several views of one traversal.

### [rdr.ZAgreement](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-zagreement)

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

### [rdr.recovery_fusion](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-recovery_fusion)

[guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/views.py)

`rdr.recovery_fusion(view='recovery')`

The primary global readout fused with the recovery view by z-agreement.

**Parameters (1)**

- `view` (`str`, default `'recovery'`): Name of the recovery view.

### [rdr.recovery_view_readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-recovery_view_readout)

[guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/views.py)

`rdr.recovery_view_readout(view='recovery')`

The recovery view read out alone: every recovery state contributes a sparse softmax of its full-column min–max scores, summed without level balancing and without the root.

**Parameters (1)**

- `view` (`str`, default `'recovery'`): Name of the recovery view (`SearchEngine` views are named `"recovery"` by default).

## Wrappers & protocol

Restrict a ranking to the selected documents or complete it with a fallback; the interface of custom readouts.

### [rdr.Restrict](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-restrict)

`"restrict"` · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/wrappers.py)

`class rdr.Restrict(readout=None)`

Keep only the documents some state selected (the realized set `E`), with the inner readout's scores.

**Parameters**

- `readout` (`Spec`, default `None`): Inner readout (default: [GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-globalreadout)), an instance, a name or a dict spec.

### [rdr.Backfill](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-backfill)

`"backfill"` · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/wrappers.py)

`class rdr.Backfill(readout=None, fallback=None)`

Complete a ranking with a fallback ranking: the inner ranking first, then the fallback's documents not yet listed, in the fallback's order (scores become `n, n-1, …`).

**Parameters**

- `readout` (`Spec`, default `None`): Inner readout (default: [GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-globalreadout)), an instance, a name or a dict spec.
- `fallback` (`Spec`, default `None`): Readout whose ranking completes the list (default: the root's ranking, [RootReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-rootreadout)).

### [rdr.Readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-readout)

`"readout"` · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/base.py)

`class rdr.Readout()`

Turns the states of one traversal into a ranking.

Every readout implements `__call__` for one traversal and reports what it needs with `requirements`; `batch` reads a list of traversals (readouts that encode again override it so their encoder calls stay batched).

### [rdr.ReadoutNeeds](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-readoutneeds)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/base.py)

`class rdr.ReadoutNeeds(views=frozenset(), needs_embeddings=False, needs_encoder=False)`

What a readout needs from the search and the retriever (`Readout.requirements`).

**Parameters**

- `views` (`frozenset[str]`, default `frozenset()`): Auxiliary views of the traversal to encode, e.g. `{"recovery"}`.
- `needs_embeddings` (`bool`, default `False`): Keep each state's query vector in the traversal.
- `needs_encoder` (`bool`, default `False`): The readout encodes or searches again, so it needs a `ReadoutContext`.

### [rdr.ReadoutContext](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-readoutcontext)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/base.py)

`class rdr.ReadoutContext(encoder, index, renderer)`

The encoder, index and state renderer of a retriever, passed to readouts that encode or search again.

**Parameters**

- `encoder` (`Any`, required): Object with `encode_queries` (see [rdr.encoder.Encoder](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/retriever.md#api-encoder)).
- `index` (`Any`, required): The [rdr.index.DenseIndex](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/dense-index.md#api-denseindex) the traversals were built on.
- `renderer` (`Any`, required): The retriever's [rdr.prompts.StateRenderer](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts.md#api-staterenderer).

## By name

### [rdr.make_readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout/#api-make_readout)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/registry.py)

`rdr.make_readout(spec)`

A readout from a name or a dict, e.g. `make_readout({"name": "rrf", "k": 60})`.

**Parameters**

- `spec` (`str | dict | Readout | None`, required): A name from `READOUTS`, a dict with `name` plus constructor arguments, or an instance (returned unchanged).

## Names

Wherever a readout is expected, a name or a dict with a name and constructor arguments works too, e.g. `readout={"name": "rrf", "k": 60}`.

| Name | Builds |
| --- | --- |
| "global" | [rdr.GlobalReadout()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-globalreadout) |
| "combsum" | GlobalReadout(level_balanced=False) |
| "root" | [rdr.RootReadout()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-rootreadout) |
| "path_product" | [rdr.PathProduct()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-pathproduct) |
| "sequence_sum" | [rdr.SequenceSum()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-sequencesum) |
| "probability_chain" | [rdr.ProbabilityChain()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-probabilitychain) |
| "chain_order" | [rdr.ChainOrder()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-chainorder) |
| "selected_set" | [rdr.SelectedSet()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-selectedset) |
| "terminal" | [rdr.TerminalState()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-terminalstate) |
| "state" | [rdr.StateReadout()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-statereadout) |
| "rrf" | [rdr.RRF()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-rrf) |
| "rrf_level" | RRF(level_balanced=True) |
| "rrf_postorder" | [rdr.PostOrderRRF()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-postorderrrf) |
| "borda" | [rdr.Borda()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-borda) |
| "combmnz" | [rdr.CombMNZ()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-combmnz) |
| "max" | [rdr.MaxOverStates()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-maxoverstates) |
| "root_interpolation" | [rdr.RootInterpolation()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-rootinterpolation) |
| "assembly" | [rdr.Assembly()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-assembly) |
| "z_agreement" | recovery_fusion() |
| "recovery_fusion" | recovery_fusion() |
| "recovery" | recovery_view_readout() |
| "path_recovery_fusion" | ZAgreement(PathProduct(), recovery_view_readout(), group_reduce=("max", "last")) |
| "minmax_combmnz" | MinMaxCombMNZ(GlobalReadout(), recovery_view_readout()) |
| "restrict" | [rdr.Restrict()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-restrict) |
| "backfill" | [rdr.Backfill()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-backfill) |

# Search strategies

> Which states form. Every strategy is read out by the global readout unless another readout is requested.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

[DenseSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-densesearch)[TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-treesearch)[ChainSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-chainsearch)[BreadthSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-breadthsearch)[BeamSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-beamsearch)[DocAsQuerySearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-docasquerysearch)[JointFeedback](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-jointfeedback)[make_search](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-make_search)

### [rdr.DenseSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-densesearch)

`"dense"` · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.DenseSearch()`

Plain dense retrieval: one encoder call, one lookup (`RDR(1,0)`, single-step).

### [rdr.TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-treesearch)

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

### [rdr.ChainSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-chainsearch)

`"chain"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/chain.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.ChainSearch(depth=4, dedup='level')`

A single chain of `H` states: `TreeSearch(H, branching=1)`.

**Parameters**

- `depth` (`int`, default `4`): `H`, encoded states of the chain including the root.

**Advanced parameters (1)**

- `dedup` (`str`, default `'level'`): Selection rule, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch); with one state per level `"level"` and `"sequential"` coincide (the chain never revisits a selected document).

### [rdr.BreadthSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-breadthsearch)

`"breadth"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/breadth.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.BreadthSearch(width=8, dedup='level')`

Shallow breadth `RDR(2, m)`: the root and `m` independently observed candidates (Eq. 3), `1 + m` encodings in two dependent rounds.

**Parameters**

- `width` (`int`, default `8`): `m`, the root's top-`m` candidates; each is observed by one level-2 state.

**Advanced parameters (1)**

- `dedup` (`str`, default `'level'`): Selection rule, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch) (only the root selects, so the modes coincide).

### [rdr.BeamSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-beamsearch)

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

### [rdr.DocAsQuerySearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-docasquerysearch)

`"doc_as_query"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/doc-as-query.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.DocAsQuerySearch(depth=4, branching=3, root_branching=None, dedup='level', beam=None, path_score='raw')`

Document-as-query expansion (COR-style, without COR's LLM aspect queries): same geometry, eligibility and deduplication as [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch), but each child searches with the selected document's own index vector instead of an encoded state.

Read it out with [PostOrderRRF](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/readout.md#api-postorderrrf) for COR's own aggregation, or with the default global readout.

**Parameters**

- `depth` (`int`, default `4`): `H`, levels including the root (the root is still an encoded query).
- `branching` (`int`, default `3`): `b`, documents each state promotes to queries.

**Advanced parameters (4)**

- `root_branching` (`int | None`, default `None`): Selections of the root (defaults to `branching`).
- `dedup` (`str`, default `'level'`): Selection rule, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch).
- `beam` (`int | None`, default `None`): Optional beam width, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch).
- `path_score` (`str`, default `'raw'`): `"raw"` path scores, as in [TreeSearch](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch).

### [rdr.JointFeedback](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-jointfeedback)

`"joint_feedback"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/joint-feedback.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.JointFeedback(m=3)`

Pseudo-relevance feedback as in ANCE-PRF: the query and the root's top-`m` documents are encoded jointly into one second query vector, read out alone (`StateReadout(level=2)`).

**Parameters**

- `m` (`int`, default `3`): Feedback documents, the root's top-`m`, observed together by the second state.

### [rdr.make_search](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search/#api-make_search)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/registry.py)

`rdr.make_search(spec)`

A search strategy from a name or a dict, e.g. `make_search({"name": "beam", "width": 13})`.

**Parameters**

- `spec` (`str | dict | SearchStrategy | None`, required): A name from `SEARCHES`, a dict with `name` plus constructor arguments, or an instance (returned unchanged).

## Names

Wherever a search is expected, a name or a dict with a name and constructor arguments works too, e.g. `search={"name": "beam", "width": 13}`.

| Name | Builds |
| --- | --- |
| "dense" | [rdr.DenseSearch()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-densesearch) |
| "root" | [rdr.DenseSearch()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-densesearch) |
| "tree" | [rdr.TreeSearch()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-treesearch) |
| "chain" | [rdr.ChainSearch()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-chainsearch) |
| "breadth" | [rdr.BreadthSearch()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-breadthsearch) |
| "beam" | [rdr.BeamSearch()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-beamsearch) |
| "doc_as_query" | [rdr.DocAsQuerySearch()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-docasquerysearch) |
| "joint_feedback" | [rdr.JointFeedback()](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/search.md#api-jointfeedback) |

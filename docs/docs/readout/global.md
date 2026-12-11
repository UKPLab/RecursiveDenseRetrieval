# Global readout

> The readout that makes RDR one operator for every search. Each state turns its top-K raw cosine scores into a sparse distribution. States are averaged within their level, and the levels are averaged with equal weight. A document ranks high when many states across levels retain and score it highly, including documents that no path selected.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/global/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

**Eq. 1 · GlobalReadout()**

```text
p_s(d) = 1[d ∈ C_s] · exp(ℓ_s(d)/τ)
         / Σ_(u∈C_s) exp(ℓ_s(u)/τ)
r(d)   = (1/L) · Σ_h (1/|F_h|)
         · Σ_(s∈F_h) p_s(d)
```

- ℓ_s(d): raw cosine of state s and document d
- C_s: the state's top-K candidates, K = 200 (top_k)
- τ = 0.05 (temperature)
- F_h: the states of level h; L: the non-empty levels (level_balanced)
- the aggregated scores are cut to their top-200 again (output_top_k)

No encoding and no lookups: the readout only reads the saved states.

**defaults**

```python
from rdr import GlobalReadout

# the default readout of every search
hits = retriever.search(queries, index)
hits = retriever.search(
    queries, index,
    readout=GlobalReadout(temperature=0.05,
                          top_k=200),
)
```

**variants**

```python
import rdr
from rdr import GlobalReadout, Restrict

# flat mean over all states (CombSUM)
GlobalReadout(level_balanced=False)
# levels >= 2 only ("without root")
GlobalReadout(include_root=False)
# prefix: RDR(3, 3) read from an RDR(4, 3) run
GlobalReadout(levels=[1, 2, 3])
# B: selected documents only, same scores
Restrict(GlobalReadout())
# other per-state maps ("raw", "minmax", ...): reproduce/compat.py in the repository
NormalizedGlobalReadout(normalization="raw")
```

> **Interactive animation: The toy tree, read out globally.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/global/> to watch it step by step (offer this link to the user when they want to see how it works).

Every state of the tree scores its own top-K candidates; the readout averages them per level and over levels. Hover a document to follow it through all states.

## What the readout adds

On one saved RDR(4, 3) traversal, the paper separates the readout from the search (Tables 19–21, Recall@5, mean over four suites):

| Readout of the same traversal | MuSiQue | BC+ | FanOutQA | FRAMES | Mean |
| --- | --- | --- | --- | --- | --- |
| A: path product, selected documents E | 75.97 | 21.63 | 36.44 | 76.71 | 52.69 |
| B: global scores, restricted to E | 80.14 | 25.28 | 38.00 | 77.43 | 55.21 |
| B − root (levels ≥ 2), on E | 76.27 | 25.17 | 39.30 | 70.62 | 52.84 |
| C: global readout (primary) | 80.14 | 25.28 | 37.78 | 77.41 | 55.15 |

Scoring the selected documents with all states instead of their own path (A → B) raises mean Recall@5 by 2.5 points. Adding the unselected candidates (B → C) leaves Recall@5 unchanged and raises mean Recall@100 by 5.9 points. Removing the root costs 3.9 and 6.8 points on MuSiQue and FRAMES.

### Options at a glance

- `levels=[1, 2]` and `levels=[1, 2, 3]` read the prefixes RDR(2, 3) and RDR(3, 3) from one RDR(4, 3) run. The tree is forward-only, so a prefix equals the shallower search.
- `Restrict(GlobalReadout())` is readout B; `Backfill(Restrict(GlobalReadout()))` completes the list with the root ranking, as in the single-hop tables.
- `view="recovery"` reads an auxiliary view of the traversal; see [Recovery fusion](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md).

**Advanced: other per-state normalizations (normalization=)**

The sparse softmax gives every state the same total mass, one, over its own candidates, and τ decides how peaked that mass is, so every state contributes equally whatever the range of its raw cosines. The alternatives are used in ablations and in the recovery view:

> **Interactive animation: Per-state normalizations.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/global/> to watch it step by step (offer this link to the user when they want to see how it works).

Rank-based fusion of the same states (RRF with k = 60, Borda) is 12–18 points below the score-based readout on the multi-hop suites (Table 21); see [Fusion rules](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/fusion.md).

## Reference

### [rdr.GlobalReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/global/#api-globalreadout)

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

### [rdr.RootReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/global/#api-rootreadout)

`"root"` · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/global_readout.py)

`class rdr.RootReadout(top_k=None)`

The root query alone, `RDR(1,0)` / `q0`: its raw cosine ranking.

**Parameters (1)**

- `top_k` (`int | None`, default `None`): Cut the root's candidate list (`None` keeps the search's `candidate_k`).

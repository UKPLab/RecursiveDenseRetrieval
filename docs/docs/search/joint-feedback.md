# Joint feedback

> Pseudo-relevance feedback as in ANCE-PRF: the root's top-`m` documents are rendered together into one second state, with the benchmark's instruction, and encoded into one query vector. Read out alone, that vector replaces the root ranking: one joint vector, one ranking.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/joint-feedback/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

- **Class:** `JointFeedback`
- **States:** 2
- **Readout (ANCE-PRF):** StateReadout(level=2)
- **As in:** ANCE-PRF

**as in ANCE-PRF**

```python
from rdr import JointFeedback, StateReadout

# the joint vector alone, as in ANCE-PRF
hits = retriever.search(
    queries, index,
    search=JointFeedback(m=3),
    readout=StateReadout(level=2),
)
```

**global readout**

```python
# root + joint state, global readout
hits = retriever.search(queries, index,
                        search=JointFeedback(m=3))
```

> **Interactive animation: JointFeedback.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/joint-feedback/> to watch it step by step (offer this link to the user when they want to see how it works).

## One vector for several observations

| Configuration | Multi-hop R@5 (mean) | Single-hop nDCG@10 (mean) |
| --- | --- | --- |
| Root query | 42.70 | 56.78 |
| Joint feedback, m = 3 (as in ANCE-PRF) | 38.15 | 52.71 |
| RDR(4, 3), global readout | 55.15 | 59.34 |

Table 3a. Per suite (Tables 24, 30): joint feedback helps on BrowseComp+ and FanOutQA and falls below the root on MuSiQue, FRAMES and TopiOCQA.

Here several observations share one query vector, and the root's own ranking is not part of the output. RDR encodes every observation as its own state and keeps the root in the readout.

## Reference

### [rdr.JointFeedback](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/joint-feedback/#api-jointfeedback)

`"joint_feedback"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/joint-feedback.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/search/strategies.py)

`class rdr.JointFeedback(m=3)`

Pseudo-relevance feedback as in ANCE-PRF: the query and the root's top-`m` documents are encoded jointly into one second query vector, read out alone (`StateReadout(level=2)`).

**Parameters**

- `m` (`int`, default `3`): Feedback documents, the root's top-`m`, observed together by the second state.

### [rdr.StateReadout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/joint-feedback/#api-statereadout)

`"state"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/model-based.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/readout/model_based.py)

`class rdr.StateReadout(level=None)`

Ranking of the state at `level` (default: the deepest) — e.g. joint feedback, or the terminal state of a chain. With several states at that level the one with the best path score is used.

**Parameters**

- `level` (`int | None`, default `None`): Level whose state is read (1 = root; `None` = the deepest encoded level).

"""The global (complete-child) readout.

Every state contributes a sparse softmax over its top-K candidates; states are averaged within a
level and the non-empty levels are averaged with equal weight::

    p_s(d) = 1[d in C_s] exp(l_s(d)/tau) / sum_{u in C_s} exp(l_s(u)/tau)
    r(d)   = 1/L * sum_h 1/|F_h| * sum_{s in F_h} p_s(d)

A candidate ranks high when many states across levels retain and score it highly, including
candidates that no state selected to extend the search.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable

from ..types import Ranking, Traversal
from .base import Readout, accumulate, state_weights


class GlobalReadout(Readout):
    """Level-balanced aggregation of sparse per-state score distributions (RDR's default readout).

    Args:
        temperature: Softmax temperature ``tau`` over raw cosine scores.
        top_k: Candidates retained per state, ``|C_s|``.
        level_balanced: Average states within each level, then average non-empty levels (default). If
            ``False`` every state gets equal weight (flat CombSUM).
        include_root: Set ``False`` to aggregate levels >= 2 only.
        levels: Only aggregate these levels (prefix readouts such as ``RDR(3,3)`` of an ``RDR(4,3)`` run).
        normalization: Per-state score map: ``"softmax"`` (default), ``"raw"``, ``"minmax"``, ``"minmax_full"``.
        output_top_k: Final sparse cut of the aggregated scores (``None`` keeps everything).
        view: Which view of the traversal to read (``"primary"`` or e.g. ``"recovery"``).
    """

    name = "global"

    def __init__(
        self,
        temperature: float = 0.05,
        top_k: int = 200,
        level_balanced: bool = True,
        include_root: bool = True,
        levels: Iterable[int] | None = None,
        normalization: str = "softmax",
        output_top_k: int | None = 200,
        view: str = "primary",
    ) -> None:
        if normalization in ("raw", "minmax", "minmax_full") and not getattr(self, "_compat", False):
            warnings.warn(f"normalization={normalization!r} is an ablation of the sparse softmax "
                          "(see reproduce/compat.py)", DeprecationWarning, stacklevel=2)
        self.temperature = temperature
        self.top_k = top_k
        self.level_balanced = level_balanced
        self.include_root = include_root
        self.levels = None if levels is None else sorted(set(levels))
        self.normalization = normalization
        self.output_top_k = output_top_k
        self.view = view

    def scores(self, traversal: Traversal) -> dict:
        by_level = traversal.levels(self.view)
        if self.view != "primary" and self.include_root and 1 not in by_level:
            # auxiliary views re-encode non-root states only; they are read together with the root
            by_level = {1: [traversal.root], **by_level}
        if not self.include_root:
            by_level = {h: s for h, s in by_level.items() if h != 1}
        if self.levels is not None:
            by_level = {h: s for h, s in by_level.items() if h in self.levels}
        pairs, weights = [], []
        if self.level_balanced:
            nonempty = [h for h, ss in by_level.items() if ss]
            L = len(nonempty)
            for h in nonempty:
                ss = by_level[h]
                for s in ss:
                    pairs.append(state_weights(s, self.normalization, self.temperature, self.top_k))
                    weights.append(1.0 / (L * len(ss)))
        else:
            allstates = [s for ss in by_level.values() for s in ss]
            for s in allstates:
                pairs.append(state_weights(s, self.normalization, self.temperature, self.top_k))
                weights.append(1.0 / max(1, len(allstates)))
        return accumulate(pairs, weights)

    def __call__(self, traversal: Traversal) -> Ranking:
        return Ranking.from_scores(self.scores(traversal), self.output_top_k)


class RootReadout(Readout):
    """The root query alone, ``RDR(1,0)`` / ``q0``: its raw cosine ranking.

    Args:
        top_k: Cut the root's candidate list (``None`` keeps the search's ``candidate_k``).
    """

    name = "root"

    def __init__(self, top_k: int | None = None) -> None:
        self.top_k = top_k

    def __call__(self, traversal: Traversal) -> Ranking:
        r = traversal.root
        ids, sc = (r.ids, r.scores) if self.top_k is None else (r.ids[: self.top_k], r.scores[: self.top_k])
        return Ranking(ids, sc)

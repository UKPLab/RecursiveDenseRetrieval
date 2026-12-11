"""Reproduction-only variants of the package's search and readout.

They preset options that exist only to rerun earlier tree implementations and score normalizations bit
for bit; the package itself keeps RDR's defaults. Importing this module registers them under ``compat.*``
names, e.g. ``rdr.make_search({"name": "compat.tree"})``.

* :class:`LegacyTreeSearch` — ``TreeSearch`` with GRITHopper-style frontier-order selection
  (``dedup="sequential"``: each selection is blocked for all later states) and full-column min–max path
  scores (``path_score="minmax"``).
* :class:`NormalizedGlobalReadout` — the level-balanced aggregation of ``GlobalReadout`` over per-state score
  maps other than the sparse softmax (``"raw"``, ``"minmax"``, ``"minmax_full"``).

Execution options for an exact batch composition (``encode_grouping="query"`` / ``"slot"`` and
``Encoder(sort_by_length=False)``) are retriever arguments; see ``REPRODUCE.md``, section 8.
"""

from __future__ import annotations

from collections.abc import Iterable

from rdr import GlobalReadout, TreeSearch
from rdr.registry import READOUTS, SEARCHES


class LegacyTreeSearch(TreeSearch):
    """``TreeSearch`` with GRITHopper-style tree options.

    Args:
        depth: ``H``, encoded levels including the root.
        branching: ``b``, selections per state.
        root_branching: Selections of the root (defaults to ``branching``).
        dedup: Selection rule (default ``"sequential"``); ``"level"`` and ``"none"`` also work.
        beam: Keep only the ``beam`` best children per level by cumulative path score.
        path_score: ``"minmax"`` (default: product of full-column min–max normalized scores) or ``"raw"``.
    """

    name = "compat.tree"
    _compat = True

    def __init__(self, depth: int = 4, branching: int = 3, root_branching: int | None = None,
                 dedup: str = "sequential", beam: int | None = None, path_score: str = "minmax") -> None:
        super().__init__(depth=depth, branching=branching, root_branching=root_branching, dedup=dedup, beam=beam,
                         path_score=path_score)


class NormalizedGlobalReadout(GlobalReadout):
    """The global readout over a per-state score map other than the sparse softmax.

    Args:
        normalization: ``"raw"`` (raw cosine), ``"minmax"`` (over the retained candidates) or ``"minmax_full"``
            (over the whole index column; needs ranges recorded by the search).
        temperature: Softmax temperature (only used by softmax normalizations).
        top_k: Candidates retained per state.
        level_balanced: Average states within each level, then average non-empty levels.
        include_root: Set ``False`` to read levels >= 2 only.
        levels: Only aggregate these levels.
        output_top_k: Final sparse cut of the aggregated scores.
        view: Which view of the traversal to read.
    """

    name = "compat.global"
    _compat = True

    def __init__(self, normalization: str = "minmax", temperature: float = 0.05, top_k: int = 200,
                 level_balanced: bool = True, include_root: bool = True, levels: Iterable[int] | None = None,
                 output_top_k: int | None = 200, view: str = "primary") -> None:
        super().__init__(temperature=temperature, top_k=top_k, level_balanced=level_balanced,
                         include_root=include_root, levels=levels, normalization=normalization,
                         output_top_k=output_top_k, view=view)


SEARCHES[LegacyTreeSearch.name] = LegacyTreeSearch
READOUTS[NormalizedGlobalReadout.name] = NormalizedGlobalReadout

__all__ = ["LegacyTreeSearch", "NormalizedGlobalReadout"]

"""Composable readout wrappers: restrict a ranking to the realized set, or complete it with a fallback.

* :class:`Restrict` — keep only the documents the search selected (``E``), with the
  inner readout's scores.
* :class:`Backfill` — complete a ranking with the documents of a fallback ranking (default: the root's), in the
  fallback's order. The single-hop protocol completes realized readouts this way before nDCG@10.

``Backfill(Restrict(GlobalReadout()))`` is the single-hop ``B`` readout; ``Backfill(PathProduct())`` the single-hop
path product. Both wrappers accept readout instances, names or dict specs (as :func:`rdr.make_readout`).
"""

from __future__ import annotations

from typing import Union
from collections.abc import Sequence

import numpy as np

from ..types import Ranking, Traversal
from .base import Readout, ReadoutContext, ReadoutNeeds, backfill
from .global_readout import GlobalReadout, RootReadout

Spec = Union[Readout, str, dict, None]


def _resolve(spec: Spec, default: Readout) -> Readout:
    if spec is None:
        return default
    if isinstance(spec, Readout):
        return spec
    from ..registry import make_readout

    return make_readout(spec)


class Restrict(Readout):
    """Keep only the documents some state selected (the realized set ``E``), with the inner readout's scores.

    Args:
        readout: Inner readout (default: :class:`GlobalReadout`), an instance, a name or a dict spec.
    """

    name = "restrict"

    def __init__(self, readout: Spec = None) -> None:
        self.readout = _resolve(readout, GlobalReadout())

    def requirements(self) -> ReadoutNeeds:
        return self.readout.requirements()

    @staticmethod
    def _restrict(ranking: Ranking, traversal: Traversal) -> Ranking:
        E = set(traversal.selected_documents())
        keep = np.array([i in E for i in ranking.ids.tolist()], dtype=bool)
        return Ranking(ranking.ids[keep], ranking.scores[keep])

    def __call__(self, traversal: Traversal) -> Ranking:
        return self._restrict(self.readout(traversal), traversal)

    def batch(self, traversals: Sequence[Traversal], ctx: ReadoutContext | None = None) -> list[Ranking]:
        return [self._restrict(r, t) for r, t in zip(self.readout.batch(traversals, ctx), traversals)]


class Backfill(Readout):
    """Complete a ranking with a fallback ranking: the inner ranking first, then the fallback's documents not yet
    listed, in the fallback's order (scores become ``n, n-1, …``).

    Args:
        readout: Inner readout (default: :class:`GlobalReadout`), an instance, a name or a dict spec.
        fallback: Readout whose ranking completes the list (default: the root's ranking, :class:`RootReadout`).
    """

    name = "backfill"

    def __init__(self, readout: Spec = None, fallback: Spec = None) -> None:
        self.readout = _resolve(readout, GlobalReadout())
        self.fallback = _resolve(fallback, RootReadout())

    def requirements(self) -> ReadoutNeeds:
        return self.readout.requirements() | self.fallback.requirements()

    def __call__(self, traversal: Traversal) -> Ranking:
        return self.batch([traversal])[0]

    def batch(self, traversals: Sequence[Traversal], ctx: ReadoutContext | None = None) -> list[Ranking]:
        inner = self.readout.batch(traversals, ctx)
        fill = self.fallback.batch(traversals, ctx)
        return [Ranking.from_order(backfill(r.ids.tolist(), f.ids.tolist())) for r, f in zip(inner, fill)]

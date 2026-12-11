"""Search strategies under one interface.

========================  ================================================================  =====================
Strategy                  States                                                            As in
========================  ================================================================  =====================
``DenseSearch()``         the root only, ``RDR(1,0)``                                       single-vector search
``TreeSearch(H, b)``      every state selects its ``b`` best candidates                     RDR (primary)
``ChainSearch(H)``        one successor per state, ``TreeSearch(H, 1)``                     DC-PRF chain
``BreadthSearch(m)``      root + ``m`` independently observed candidates, ``RDR(2, m)``       shallow breadth
``BeamSearch(W, H)``      the ``W`` best paths by path product survive each level           MDR / BeamDR
``DocAsQuerySearch(H,b)`` tree whose children search with the selected document's vector    COR (no LLM aspects)
``JointFeedback(m)``      root + one state observing the root's top-``m`` jointly             ANCE-PRF
========================  ================================================================  =====================

Every expansion-based strategy is a :class:`Geometry` (levels ``H``, selections ``b`` per state, an optional
root branching and beam width) plus a :class:`SelectionRule` (``dedup``: ``"level"``, ``"none"`` or
``"sequential"``), run by :class:`ExpansionSearch`. The classes below only fix these two parts.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Callable

from ..types import DOC_QUERY, FEEDBACK, Traversal
from .base import DEDUP_MODES, Proposal, SearchStrategy, StateSpec, state_probabilities, top_candidates


# ------------------------------------------------------------------ the two parts of a strategy
@dataclass(frozen=True)
class Geometry:
    """Shape of an expansion search.

    Attributes:
        depth: ``H``, encoded levels including the root.
        branching: ``b``, selections per state.
        root_branching: Selections of the root (``None``: ``branching``).
        beam: Keep only the ``beam`` best children per level by cumulative path score (``None``: keep all).
    """

    depth: int
    branching: int
    root_branching: int | None = None
    beam: int | None = None

    def selections(self, level: int) -> int:
        """Selections per state at ``level`` (1 = root)."""
        return self.root_branching if (level == 1 and self.root_branching is not None) else self.branching

    def max_states(self) -> int:
        total, frontier = 1, 1
        for h in range(1, self.depth):
            frontier = frontier * self.selections(h)
            if self.beam is not None:
                frontier = min(frontier, self.beam)
            total += frontier
        return total


ProposalFn = Callable[[int, int, float, dict[int, float] | None], Proposal]


class SelectionRule(ABC):
    """Which candidates the states of one level propose (see ``Selection rules`` in :mod:`rdr.search.base`)."""

    name: str = "rule"

    @abstractmethod
    def propose(self, traversal: Traversal, states: list[int], b: int, make: ProposalFn) -> list[Proposal]:
        """Proposals of the ``states`` (indices into ``traversal.states``), ``b`` per state.
        ``make(state_index, doc, score, probabilities)`` builds one proposal."""


class LevelDedup(SelectionRule):
    """Exclude documents selected at earlier levels; merge proposals of one document, keeping the best path."""

    name = "level"

    def propose(self, traversal, states, b, make):
        used = traversal.meta.setdefault("used", set())
        best: dict[int, Proposal] = {}
        for si in states:
            s = traversal.states[si]
            probs = state_probabilities(s)
            for d, v in top_candidates(s, b, used):
                p = make(si, d, v, probs)
                if d not in best or p.cum > best[d].cum:
                    best[d] = p
        used.update(best)
        return list(best.values())


class NoDedup(SelectionRule):
    """Every state selects its own ``b`` best candidates; nothing is excluded or merged."""

    name = "none"

    def propose(self, traversal, states, b, make):
        out = []
        for si in states:
            s = traversal.states[si]
            probs = state_probabilities(s)
            out.extend(make(si, d, v, probs) for d, v in top_candidates(s, b, set()))
        return out


class SequentialDedup(SelectionRule):
    """Frontier-order selection, as in GRITHopper-style trees: each selection is blocked for later states."""

    name = "sequential"

    def propose(self, traversal, states, b, make):
        used = traversal.meta.setdefault("used", set())
        out = []
        for si in states:
            s = traversal.states[si]
            probs = state_probabilities(s)
            picks = top_candidates(s, b, used)
            used.update(d for d, _ in picks)
            out.extend(make(si, d, v, probs) for d, v in picks)
        return out


RULES: dict[str, type] = {"level": LevelDedup, "none": NoDedup, "sequential": SequentialDedup}


# ------------------------------------------------------------------ the shared machinery
class ExpansionSearch(SearchStrategy):
    """Expansion search: from the root, every state proposes candidates under a selection rule; each selection
    becomes a child that appends the document to its parent's observations, up to the geometry's depth.

    Args:
        geometry: Levels, selections per state, root branching and beam width.
        dedup: Selection rule, a name (``"level"``, ``"none"``, ``"sequential"``) or a :class:`SelectionRule`.
        path_score: ``"raw"`` (product of raw cosines, default) or ``"minmax"`` (product of full-column
            min–max normalized scores).
    """

    name = "expansion"

    def __init__(self, geometry: Geometry, dedup: str | SelectionRule = "level", path_score: str = "raw") -> None:
        if isinstance(dedup, str) and dedup not in DEDUP_MODES:
            raise ValueError(f"dedup must be one of {DEDUP_MODES}")
        if path_score not in ("raw", "minmax"):
            raise ValueError("path_score must be 'raw' or 'minmax'")
        rule = RULES[dedup]() if isinstance(dedup, str) else dedup
        if (rule.name == "sequential" or path_score == "minmax") and not getattr(self, "_compat", False):
            warnings.warn("dedup='sequential' and path_score='minmax' reproduce GRITHopper-style trees "
                          "(see reproduce/compat.py)", DeprecationWarning, stacklevel=3)
        self.geometry = geometry
        self.rule = rule
        self.path_score = path_score

    # attribute views kept for code that reads them
    @property
    def depth(self) -> int:  # type: ignore[override]
        return self.geometry.depth

    @property
    def branching(self) -> int:
        return self.geometry.branching

    @property
    def root_branching(self) -> int | None:
        return self.geometry.root_branching

    @property
    def beam(self) -> int | None:
        return self.geometry.beam

    @property
    def dedup(self) -> str:
        return self.rule.name

    @property
    def needs_range(self) -> bool:
        return self.path_score == "minmax"

    def _proposal(self, traversal: Traversal, si: int, d: int, v: float, probs) -> Proposal:
        s = traversal.states[si]
        p = probs.get(d, 0.0) if probs is not None else 0.0
        if self.path_score == "minmax":
            lo, hi = s.meta["min"], s.meta["max"]
            v = (v - lo) / (hi - lo + 1e-12)
        return Proposal(doc=d, parent=si, level=s.level, path=s.path + (d,), score=v, cum=s.path_score * v,
                        path_sum=s.meta.get("path_sum", 0.0) + v,
                        logp=s.meta.get("path_logp", 0.0) + math.log(max(p, 1e-300)))

    def select(self, traversal: Traversal, level: int, states: list[int]) -> list[StateSpec]:
        props = self.rule.propose(traversal, states, self.geometry.selections(level),
                                  lambda si, d, v, probs: self._proposal(traversal, si, d, v, probs))
        base = len(traversal.proposals)
        traversal.proposals.extend(props)
        kept = list(range(len(props)))
        if self.geometry.beam is not None and len(kept) > self.geometry.beam:
            kept = sorted(kept, key=lambda k: -props[k].cum)[: self.geometry.beam]
        return [self._spec(props[k], base + k) for k in kept]

    def _spec(self, p: Proposal, pi: int) -> StateSpec:
        return StateSpec(parent=p.parent, path=p.path, role=self.role, path_score=p.cum, path_sum=p.path_sum,
                         path_logp=p.logp, meta={"proposal": pi})

    def max_states(self) -> int:
        return self.geometry.max_states()

    def _fields(self) -> dict[str, object]:
        return {"depth": self.depth, "branching": self.branching, "root_branching": self.root_branching,
                "dedup": self.dedup, "beam": self.beam, "path_score": self.path_score}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(" + ", ".join(f"{k}={v!r}" for k, v in self._fields().items()) + ")"


# ------------------------------------------------------------------ strategies
class TreeSearch(ExpansionSearch):
    """``RDR(H, b)``: from the root, every state selects up to ``b`` candidates; each selection becomes a
    child that appends the document to its parent's observations.

    Args:
        depth: ``H``, encoded levels including the root.
        branching: ``b``, selections per state.
        root_branching: Selections of the root (defaults to ``branching``).
        dedup: ``"level"`` (merge per level, exclude earlier levels; multi-hop) or ``"none"`` (single-hop).
            ``"sequential"`` (frontier order) reproduces GRITHopper-style trees. See :mod:`rdr.search.base`.
        beam: Keep only the ``beam`` best children per level by cumulative path score (beam search).
        path_score: ``"raw"`` (product of raw cosines, default) or ``"minmax"`` (GRITHopper-style full-column
            min–max). Only affects path scores.
    """

    name = "tree"

    def __init__(self, depth: int = 4, branching: int = 3, root_branching: int | None = None,
                 dedup: str = "level", beam: int | None = None, path_score: str = "raw") -> None:
        super().__init__(Geometry(depth, branching, root_branching, beam), dedup=dedup, path_score=path_score)


class DenseSearch(ExpansionSearch):
    """Plain dense retrieval: one encoder call, one lookup (``RDR(1,0)``, single-step)."""

    name = "dense"

    def __init__(self) -> None:
        super().__init__(Geometry(depth=1, branching=0))

    def _fields(self) -> dict[str, object]:
        return {}


class ChainSearch(ExpansionSearch):
    """A single chain of ``H`` states: ``TreeSearch(H, branching=1)``.

    Args:
        depth: ``H``, encoded states of the chain including the root.
        dedup: Selection rule, as in :class:`TreeSearch`; with one state per level ``"level"`` and
            ``"sequential"`` coincide (the chain never revisits a selected document).
    """

    name = "chain"

    def __init__(self, depth: int = 4, dedup: str = "level") -> None:
        super().__init__(Geometry(depth=depth, branching=1), dedup=dedup)

    def _fields(self) -> dict[str, object]:
        return {"depth": self.depth, "dedup": self.dedup}


class BreadthSearch(ExpansionSearch):
    """Shallow breadth ``RDR(2, m)``: the root and ``m`` independently observed candidates (Eq. 3),
    ``1 + m`` encodings in two dependent rounds.

    Args:
        width: ``m``, the root's top-``m`` candidates; each is observed by one level-2 state.
        dedup: Selection rule, as in :class:`TreeSearch` (only the root selects, so the modes coincide).
    """

    name = "breadth"

    def __init__(self, width: int = 8, dedup: str = "level") -> None:
        super().__init__(Geometry(depth=2, branching=width), dedup=dedup)
        self.width = width

    def _fields(self) -> dict[str, object]:
        return {"width": self.width, "dedup": self.dedup}


class BeamSearch(ExpansionSearch):
    """Beam search over observation paths, as in MDR / BeamDR.

    The root selects ``W`` candidates. At every level each path proposes its ``W`` best candidates not
    selected before; proposals of one document keep the path with the highest product of raw cosines,
    and the ``W`` best paths survive. Every proposed document counts as selected. A width-``W`` beam has
    at most ``1 + (H-1) W`` states (``W = 13`` matches the 40-state ceiling of ``RDR(4, 3)``).

    The default readout stays :class:`~rdr.readout.GlobalReadout`; the beam retrievers' own outputs are
    :class:`~rdr.readout.ProbabilityChain` (BeamDR) and :class:`~rdr.readout.SequenceSum` (MDR).

    Args:
        width: ``W``, surviving paths per level; also the root's selections.
        depth: ``H``, encoded levels including the root.
        proposals: Candidates each path proposes per level (defaults to ``width``).
    """

    name = "beam"

    def __init__(self, width: int = 5, depth: int = 4, proposals: int | None = None) -> None:
        super().__init__(Geometry(depth=depth, branching=proposals or width, root_branching=width, beam=width),
                         dedup="level")
        self.width = width

    def _fields(self) -> dict[str, object]:
        return {"width": self.width, "depth": self.depth, "proposals": self.branching}


class DocAsQuerySearch(TreeSearch):
    """Document-as-query expansion (COR-style, without COR's LLM aspect queries): same geometry,
    eligibility and deduplication as :class:`TreeSearch`, but each child searches with the selected
    document's own index vector instead of an encoded state.

    Read it out with :class:`~rdr.readout.PostOrderRRF` for COR's own aggregation, or with the default
    global readout.

    Args:
        depth: ``H``, levels including the root (the root is still an encoded query).
        branching: ``b``, documents each state promotes to queries.
        root_branching: Selections of the root (defaults to ``branching``).
        dedup: Selection rule, as in :class:`TreeSearch`.
        beam: Optional beam width, as in :class:`TreeSearch`.
        path_score: ``"raw"`` path scores, as in :class:`TreeSearch`.
    """

    name = "doc_as_query"

    def _spec(self, p, pi):
        spec = super()._spec(p, pi)
        spec.role = DOC_QUERY
        spec.embedding_from_document = p.doc
        return spec


class JointFeedback(SearchStrategy):
    """Pseudo-relevance feedback as in ANCE-PRF: the query and the root's top-``m`` documents are encoded
    jointly into one second query vector, read out alone (``StateReadout(level=2)``).

    Args:
        m: Feedback documents, the root's top-``m``, observed together by the second state.
    """

    name = "joint_feedback"
    depth = 2

    def __init__(self, m: int = 3) -> None:
        self.m = m

    def select(self, traversal, level, states):
        if level != 1:
            return []
        root = traversal.states[states[0]]
        docs = tuple(int(d) for d in root.ids[: self.m].tolist())
        return [StateSpec(parent=states[0], path=docs, role=FEEDBACK)]

    def max_states(self) -> int:
        return 2

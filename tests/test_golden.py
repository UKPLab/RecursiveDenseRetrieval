"""Golden numeric tests: hand-built traversals with fixed scores, expected values computed independently
from the paper's formulas (no model, no index). They pin the readout equations and the selection rules, so a
refactoring that changes any number fails here before it reaches the reproduction runs.
"""

import math

import numpy as np
import pytest

from rdr import (RRF, Backfill, Borda, ChainOrder, CombMNZ, GlobalReadout, MaxOverStates, PathProduct, ProbabilityChain,
                 Restrict, RootReadout, SelectedSet, SequenceSum, TreeSearch, ZAgreement, recovery_view_readout)
from rdr.readout.views import MinMaxCombMNZ, z_agreement
from rdr.search.base import Proposal
from rdr.types import Ranking, State, Traversal

TAU = 0.05


# ------------------------------------------------------------------ fixtures
def st(level, parent, path, ids, scores, path_score=1.0, **meta):
    return State(level=level, parent=parent, path=tuple(path), ids=np.array(ids, dtype=np.int64),
                 scores=np.array(scores, dtype=np.float32), path_score=path_score, meta=dict(meta))


def softmax(scores):
    e = [math.exp(float(np.float32(s)) / TAU) for s in scores]
    z = sum(e)
    return [x / z for x in e]


@pytest.fixture
def trav():
    """root -> {0, 1}; level 2: two states; level 3: one state. Scores are float32 like real states."""
    t = Traversal(query="q", query_index=0)
    t.states = [
        st(1, -1, [], [0, 1, 2, 3], [0.50, 0.45, 0.40, 0.30]),
        st(2, 0, [0], [1, 4, 2], [0.60, 0.55, 0.20], path_score=0.50),
        st(2, 0, [1], [4, 5, 0], [0.58, 0.50, 0.40], path_score=0.45),
        st(3, 1, [0, 1], [5, 2], [0.70, 0.10], path_score=0.30),
    ]
    t.proposals = [
        Proposal(doc=0, parent=0, level=1, path=(0,), score=0.50, cum=0.50, path_sum=0.50, logp=-1.0),
        Proposal(doc=1, parent=0, level=1, path=(1,), score=0.45, cum=0.45, path_sum=0.45, logp=-1.2),
        Proposal(doc=4, parent=1, level=2, path=(0, 4), score=0.55, cum=0.50 * 0.55, path_sum=1.05, logp=-2.5),
        Proposal(doc=4, parent=2, level=2, path=(1, 4), score=0.58, cum=0.45 * 0.58, path_sum=1.03, logp=-2.6),
        Proposal(doc=5, parent=2, level=2, path=(1, 5), score=0.50, cum=0.45 * 0.50, path_sum=0.95, logp=-2.0),
    ]
    return t


def per_state(t, view="primary"):
    """{level: [ {doc: p_s(doc)} ]} with the sparse softmax of each state's candidates."""
    out = {}
    for s in t.view(view):
        out.setdefault(s.level, []).append(dict(zip(s.ids.tolist(), softmax(s.scores.tolist()))))
    return out


def expected_global(t, levels=None, include_root=True, level_balanced=True):
    lv = per_state(t)
    if not include_root:
        lv.pop(1)
    if levels is not None:
        lv = {h: v for h, v in lv.items() if h in levels}
    r = {}
    if level_balanced:
        for h, states in lv.items():
            for p in states:
                for d, x in p.items():
                    r[d] = r.get(d, 0.0) + x / (len(lv) * len(states))
    else:
        n = sum(len(v) for v in lv.values())
        for states in lv.values():
            for p in states:
                for d, x in p.items():
                    r[d] = r.get(d, 0.0) + x / n
    return r


def assert_ranking(rk: Ranking, expected: dict, tol=1e-9):
    order = sorted(expected, key=lambda d: (-expected[d], d))
    assert rk.ids.tolist() == order
    np.testing.assert_allclose(rk.scores, [expected[d] for d in order], rtol=0, atol=tol)


# ------------------------------------------------------------------ Equation 1: the global readout
def test_global_readout_equation(trav):
    assert_ranking(GlobalReadout()(trav), expected_global(trav))


@pytest.mark.parametrize("kwargs", [
    {"include_root": False}, {"levels": [1, 2]}, {"levels": [1]}, {"level_balanced": False},
])
def test_global_readout_variants(trav, kwargs):
    assert_ranking(GlobalReadout(**kwargs)(trav), expected_global(trav, **kwargs))


def test_global_readout_scores_sum_to_one(trav):
    # each level's mean distribution sums to one, and levels are averaged: the readout is a distribution
    assert math.isclose(float(GlobalReadout()(trav).scores.sum()), 1.0, rel_tol=0, abs_tol=1e-12)


def test_global_readout_candidate_cut(trav):
    # |C_s| = 2: the softmax is taken over each state's top-2 only
    t2 = Traversal(query="q", query_index=0, states=[st(s.level, s.parent, s.path, s.ids[:2], s.scores[:2], s.path_score)
                                                     for s in trav.states])
    assert_ranking(GlobalReadout(top_k=2)(trav), expected_global(t2))


def test_global_readout_ties_break_by_index():
    t = Traversal(query="q", query_index=0, states=[st(1, -1, [], [7, 3, 5], [0.4, 0.4, 0.4])])
    assert GlobalReadout()(t).ids.tolist() == [3, 5, 7]


def test_root_readout(trav):
    rk = RootReadout()(trav)
    assert rk.ids.tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(rk.scores, np.float32([0.50, 0.45, 0.40, 0.30]))


def test_restrict_and_backfill(trav):
    full = expected_global(trav)
    E = {0, 1, 4, 5}
    assert_ranking(Restrict(GlobalReadout())(trav), {d: v for d, v in full.items() if d in E})
    rk = Backfill(Restrict(GlobalReadout()))(trav)
    restricted = sorted(E, key=lambda d: (-full[d], d))
    assert rk.ids.tolist() == restricted + [d for d in [0, 1, 2, 3] if d not in E]
    np.testing.assert_allclose(rk.scores, np.arange(len(rk), 0, -1))   # backfilled lists are order-only


# ------------------------------------------------------------------ realized readouts
def test_path_product(trav):
    rk = PathProduct()(trav)
    assert rk.ids.tolist() == [0, 1, 4, 5]
    np.testing.assert_allclose(rk.scores, [0.50, 0.45, max(0.50 * 0.55, 0.45 * 0.58), 0.45 * 0.50])
    assert Backfill(PathProduct())(trav).ids.tolist() == [0, 1, 4, 5, 2, 3]


def test_chain_order(trav):
    # complete chains = the deepest selections (level 2), emitted in hop order, duplicates skipped
    assert SequenceSum()(trav).ids.tolist() == [0, 4, 1, 5]            # path sums 1.05 > 1.03 > 0.95
    assert ChainOrder("product")(trav).ids.tolist() == [0, 4, 1, 5]    # 0.275 > 0.261 > 0.225
    assert ProbabilityChain()(trav).ids.tolist() == [1, 5, 0, 4]       # logp -2.0 > -2.5 > -2.6
    assert Backfill(SequenceSum())(trav).ids.tolist() == [0, 4, 1, 5, 2, 3]


def test_selected_set(trav):
    assert SelectedSet()(trav).ids.tolist() == [0, 1, 4, 5]


# ------------------------------------------------------------------ fusion rules
def test_rrf_flat_and_level_balanced(trav):
    k = 60
    flat, bal = {}, {}
    lv = {}
    for s in trav.states:
        lv.setdefault(s.level, []).append(s)
    for h, ss in lv.items():
        for s in ss:
            for r, d in enumerate(s.ids.tolist(), start=1):
                flat[d] = flat.get(d, 0.0) + 1.0 / (k + r)
                bal[d] = bal.get(d, 0.0) + 1.0 / (k + r) / (len(lv) * len(ss))
    assert_ranking(RRF(k=k)(trav), flat)
    assert_ranking(RRF(k=k, level_balanced=True)(trav), bal)


def test_borda(trav):
    exp = {}
    for s in trav.states:
        K = len(s.ids)
        for r, d in enumerate(s.ids.tolist(), start=1):
            exp[d] = exp.get(d, 0.0) + (K - r + 1)
    assert_ranking(Borda()(trav), exp)


def test_combmnz_level_balanced(trav):
    base = expected_global(trav)
    count = {}
    for s in trav.states:
        for d in s.ids.tolist():
            count[d] = count.get(d, 0) + 1
    assert_ranking(CombMNZ()(trav), {d: v * count[d] for d, v in base.items()})


def test_max_over_states(trav):
    exp = {}
    for states in per_state(trav).values():
        for p in states:
            for d, x in p.items():
                exp[d] = max(exp.get(d, 0.0), x)
    assert_ranking(MaxOverStates()(trav), exp)


class _Fixed:
    """A stand-in readout returning a fixed ranking."""

    def __init__(self, scores):
        self.scores = scores

    def __call__(self, traversal):
        return Ranking.from_scores(self.scores)


def test_minmax_combmnz_paper_operator(trav):
    # (m(a) + lam * m_2(a)) * #views retaining a, min-max over each view's top-K; lam = 0.5, K = 100
    a = {0: 0.9, 1: 0.5, 2: 0.1}
    b = {1: 4.0, 3: 2.0, 4: 1.0}
    ma = {d: (v - 0.1) / (0.9 - 0.1 + 1e-12) for d, v in a.items()}
    mb = {d: (v - 1.0) / (4.0 - 1.0 + 1e-12) for d, v in b.items()}
    exp = {d: (ma.get(d, 0.0) + 0.5 * mb.get(d, 0.0)) * ((d in ma) + (d in mb)) for d in set(ma) | set(mb)}
    assert_ranking(MinMaxCombMNZ(_Fixed(a), _Fixed(b), lam=0.5, k=100)(trav), exp)


# ------------------------------------------------------------------ z-agreement (Equations 4-8)
def test_z_agreement_formula():
    v1 = {0: 3.0, 1: 2.0, 2: 1.0}        # mean 2, sample sd 1
    v2 = {1: 5.0, 3: 1.0}                # mean 3, sample sd sqrt(8)
    z1 = {0: 1.0, 1: 0.0, 2: -1.0}
    s2 = math.sqrt(8.0)
    z2 = {1: 2.0 / s2, 3: -2.0 / s2}
    m1, m2 = min(z1.values()), min(z2.values())   # a document missing from a view gets that view's minimum
    exp = {d: z1.get(d, m1) + z2.get(d, m2) for d in (0, 1, 2, 3)}
    got = z_agreement([v1, v2])
    assert set(got) == set(exp)
    for d in exp:
        assert math.isclose(got[d], exp[d], abs_tol=1e-12)
    w = z_agreement([v1, v2], weights=[1.0, 0.5])
    assert math.isclose(w[1], z1[1] + 0.5 * z2[1], abs_tol=1e-12)


def test_z_agreement_readout_cuts_each_view(trav):
    a = {0: 3.0, 1: 2.0, 2: 1.0}
    b = {1: 5.0, 3: 1.0}
    rk = ZAgreement(_Fixed(a), _Fixed(b))(trav)
    exp = z_agreement([a, b])
    assert_ranking(rk, exp)
    # view_top_k=2 drops document 2 from the first view before standardization
    rk2 = ZAgreement(_Fixed(a), _Fixed(b), view_top_k=2)(trav)
    assert_ranking(rk2, z_agreement([{0: 3.0, 1: 2.0}, b]))


def test_recovery_view_readout_normalization(trav):
    # the recovery view alone: sparse softmax of full-column min-max scores, flat sum, no root
    trav.views["recovery"] = [
        st(2, 0, [0], [2, 6], [0.50, 0.30], min=0.10, max=0.60),
        st(3, 1, [0, 4], [6, 1], [0.40, 0.35], min=0.05, max=0.45),
    ]
    exp = {}
    for s in trav.views["recovery"]:
        lo, hi = s.meta["min"], s.meta["max"]
        mm = [(float(np.float32(x)) - lo) / (hi - lo + 1e-12) for x in s.scores.tolist()]
        e = [math.exp(x / TAU) for x in mm]
        for d, x in zip(s.ids.tolist(), e):
            exp[d] = exp.get(d, 0.0) + x / sum(e) / 2
    assert_ranking(recovery_view_readout()(trav), exp)


# ------------------------------------------------------------------ selection rules (dedup)
@pytest.fixture
def two_level():
    """Root selects {0, 1}; the two level-2 states observe 0 and 1."""
    t = Traversal(query="q", query_index=0)
    t.states = [st(1, -1, [], [0, 1, 2, 3], [0.9, 0.8, 0.7, 0.6])]
    return t


def _expand(t, search):
    specs = search.select(t, 1, [0])
    assert [s.path for s in specs] == [(0,), (1,)]
    t.states += [st(2, 0, [0], [1, 4, 5], [0.50, 0.45, 0.40], path_score=0.9),
                 st(2, 0, [1], [4, 6, 0], [0.60, 0.30, 0.20], path_score=0.8)]
    return sorted(s.path for s in search.select(t, 2, [1, 2]))


def test_dedup_level(two_level):
    # earlier selections excluded; proposals of one document merged, keeping the best cumulative path:
    # doc 4 via (0, 4) = 0.9 * 0.45 = 0.405 < via (1, 4) = 0.8 * 0.6 = 0.48
    assert _expand(two_level, TreeSearch(3, 2, dedup="level")) == [(0, 5), (1, 4), (1, 6)]


def test_dedup_none(two_level):
    # every state selects its own top-2; nothing excluded or merged
    assert _expand(two_level, TreeSearch(3, 2, dedup="none")) == [(0, 1), (0, 4), (1, 4), (1, 6)]


def _reproduce_compat():
    """reproduce/compat.py (reproduction-only variants, not part of the package)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "reproduce" / "compat.py"
    spec = importlib.util.spec_from_file_location("reproduce_compat", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dedup_sequential(two_level):
    # frontier order: (0)'s picks {4, 5} are blocked for (1), which can only take 6 (reproduce/compat.py)
    LegacyTreeSearch = _reproduce_compat().LegacyTreeSearch

    assert _expand(two_level, LegacyTreeSearch(3, 2, dedup="sequential", path_score="raw")) == [(0, 4), (0, 5), (1, 6)]
    with pytest.warns(DeprecationWarning):
        TreeSearch(3, 2, dedup="sequential")


def test_beam_keeps_best_cumulative_paths(two_level):
    search = TreeSearch(3, 2, dedup="level", beam=2)
    paths = _expand(two_level, search)
    # level-2 proposals: (1, 4) 0.48, (0, 5) 0.36, (1, 6) 0.24 -> the two best survive
    assert paths == [(0, 5), (1, 4)]

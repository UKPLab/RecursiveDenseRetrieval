"""The readout protocol (requirements / batch) and strategies that stay unchanged across retrievers."""
import pytest

from rdr import (Assembly, GlobalReadout, RecursiveRetriever, RootInterpolation, TreeSearch, ZAgreement,
                 recovery_fusion, recovery_view_readout)
from rdr.readout import MinMaxCombMNZ, ReadoutNeeds

from conftest import CORPUS, FakeEncoder

QUERIES = ["Who is the uncle of Clio Goldsmith?", "Where is the Eiffel Tower?"]


def test_requirements_of_plain_and_composite_readouts():
    assert GlobalReadout().requirements() == ReadoutNeeds()
    assert recovery_view_readout().requirements().views == frozenset({"recovery"})
    assert recovery_fusion().requirements().views == frozenset({"recovery"})
    assert MinMaxCombMNZ(GlobalReadout(), recovery_view_readout()).requirements().views == frozenset({"recovery"})
    ri = RootInterpolation().requirements()
    assert ri.needs_embeddings and ri.needs_encoder and not ri.views
    asm = Assembly(base=ZAgreement(GlobalReadout(), recovery_view_readout())).requirements()
    assert asm.needs_encoder and asm.views == frozenset({"recovery"})


def test_model_readout_needs_a_context(fake_retriever):
    r, index, _ = fake_retriever
    travs = r.traverse(QUERIES, index, search=TreeSearch(3, 2))
    with pytest.raises(ValueError):
        Assembly(pool=10, n=3)(travs[0])
    ranks = r.read(travs, index, Assembly(pool=10, n=3))
    assert [len(x) for x in ranks] and all(len(x) >= 3 for x in ranks)


def test_default_batch_equals_per_traversal_calls(fake_retriever):
    r, index, _ = fake_retriever
    travs = r.traverse(QUERIES, index, search=TreeSearch(3, 2))
    ro = GlobalReadout()
    batched = ro.batch(travs)
    for t, b in zip(travs, batched):
        one = ro(t)
        assert one.ids.tolist() == b.ids.tolist() and one.scores.tolist() == b.scores.tolist()


def _roles_and_ranks(retr, index, search):
    travs = retr.traverse(QUERIES, index, search=search, instruction="Given a question, retrieve documents")
    roles = {s.role for t in travs for s in t.states if s.level > 1}
    return roles, [rk.ids.tolist() for rk in retr.read(travs, index, GlobalReadout())]


def test_shared_strategy_is_not_mutated():
    enc = FakeEncoder()
    multi = RecursiveRetriever(enc, prompts="multi-hop", query_batch_size=2, inflight=1)
    single = RecursiveRetriever(enc, prompts="single-hop", query_batch_size=2, inflight=1)
    index = multi.build_index(CORPUS, show_progress_bar=False)
    shared = TreeSearch(3, 2, dedup="none")
    s1 = _roles_and_ranks(single, index, shared)
    m1 = _roles_and_ranks(multi, index, shared)
    s2 = _roles_and_ranks(single, index, shared)
    assert s1[0] == {"recovery"} and m1[0] == {"continuation"}
    assert s1 == s2                                                  # independent of the call order
    assert s1 == _roles_and_ranks(single, index, TreeSearch(3, 2, dedup="none"))
    assert shared.role == "primary"


def test_explicit_role_is_honoured():
    enc = FakeEncoder()
    single = RecursiveRetriever(enc, prompts="single-hop", query_batch_size=2, inflight=1)
    index = single.build_index(CORPUS, show_progress_bar=False)
    forced = TreeSearch(3, 2, dedup="none")
    forced.role = "continuation"
    roles, _ = _roles_and_ranks(single, index, forced)
    assert roles == {"continuation"}

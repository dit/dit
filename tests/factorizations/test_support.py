"""
Tests for dit.factorizations.support.
"""

from itertools import product

import numpy as np
import pytest

import dit
from dit.example_dists import Xor, dyadic, giant_bit, triadic
from dit.factorizations import flattening_ranks, fooling_set, fooling_set_bound, support_tensor
from dit.factorizations.support import _fools


def _qary_dyadic(q):
    """Three q-ary wires: X = (a, b), Y = (a, c), Z = (b, c)."""
    return dit.uniform([((a, b), (a, c), (b, c)) for a, b, c in product(range(q), repeat=3)])


def test_support_tensor():
    """Support and probability tensors, including grouped variables."""
    t = support_tensor(Xor())
    assert t.shape == (2, 2, 2)
    assert t.sum() == 4
    w = support_tensor(Xor(), weighted=True)
    assert np.isclose(w.sum(), 1.0)
    assert support_tensor(dyadic, rvs=[[0, 1], [2]]).shape == (8, 4)


@pytest.mark.parametrize("weighted", [False, True])
def test_dyadic_triadic_flattenings(weighted):
    """Both have full flattening ranks 4, 4, 4."""
    assert flattening_ranks(dyadic, weighted=weighted) == (4, 4, 4)
    assert flattening_ranks(triadic, weighted=weighted) == (4, 4, 4)


def test_qary_flattenings_and_fooling():
    """The q-ary wires have flattening rank q^2 and fooling sets of size q^3."""
    d = _qary_dyadic(3)
    assert flattening_ranks(d) == (9, 9, 9)
    assert fooling_set_bound(d) == 27


def test_products_have_rank_one():
    """A product distribution has rank-one flattenings and a fooling set of one point."""
    d = dit.Distribution([(a, b) for a in "01" for b in "012"], np.outer([0.25, 0.75], [0.2, 0.3, 0.5]).ravel())
    assert flattening_ranks(d) == (1, 1)
    assert flattening_ranks(d, weighted=True) == (1, 1)
    assert fooling_set_bound(d) == 1


def test_irrational_probabilities_use_svd():
    """Probabilities that are not simple fractions fall back to a numerical rank."""
    rng = np.random.default_rng(0)
    d = dit.Distribution(list(product("01", repeat=3)), rng.dirichlet(np.ones(8)))
    assert flattening_ranks(d, weighted=True) == (2, 2, 2)
    p = np.outer([1 / np.pi, 1 - 1 / np.pi], [np.e / 10, 1 - np.e / 10]).ravel()
    assert flattening_ranks(dit.Distribution(["00", "01", "10", "11"], p), weighted=True) == (1, 1)


def test_fooling_sets():
    """Fooling sets are pairwise fooling; the greedy search gives a valid smaller-or-equal set."""
    for d in (dyadic, triadic, giant_bit(3, 2)):
        points = fooling_set(d)
        support = {tuple(o) for o in d.outcomes}
        assert all(_fools(tuple(a), tuple(b), support) for a in points for b in points if a != b)
    assert fooling_set_bound(giant_bit(3, 2)) == 2
    assert fooling_set_bound(dyadic) == fooling_set_bound(triadic) == 8
    assert fooling_set_bound(dyadic, exact_cap=0) <= 8
    assert len(fooling_set(dyadic, exact_cap=0)) >= 1
    assert fooling_set_bound(dit.uniform(["00", "01", "10", "11"]), exact_cap=0) == 1

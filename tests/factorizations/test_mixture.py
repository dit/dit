"""
Tests for dit.factorizations.mixture.
"""

import numpy as np
import pytest

import dit
from dit.example_dists import dyadic, giant_bit, triadic
from dit.exceptions import ditException
from dit.factorizations import mixture_factorization, nonnegative_rank_bounds, subvariable_factorization
from dit.multivariate import total_correlation
from dit.params import ditParams


def test_copy_is_two_products():
    """giant_bit is an even mixture of two point masses."""
    f = mixture_factorization(giant_bit(3, 2), 2)
    assert f.exact
    assert f.kind == "mixture"
    assert len(f) == 2
    assert np.allclose(sorted(f.weights), [0.5, 0.5])
    for c in f.components:
        assert total_correlation(c) == pytest.approx(0.0, abs=1e-6)
    assert f.reconstruct().is_approx_equal(giant_bit(3, 2), atol=1e-6)


def test_one_component_is_the_product_of_marginals():
    """With one component the defect is the total correlation."""
    f = mixture_factorization(dyadic, 1)
    assert f.defect == pytest.approx(3.0, abs=1e-6)
    assert not f.exact


def test_bad_k():
    """At least one component is needed."""
    with pytest.raises(ditException, match="at least 1"):
        mixture_factorization(dyadic, 0)


def test_strings():
    """Tables and reprs."""
    f = mixture_factorization(giant_bit(3, 2), 2)
    assert "2 products" in str(f)
    assert "MixtureFactorization" in repr(f)
    old = ditParams["repr.print"]
    ditParams["repr.print"] = True
    try:
        assert "2 products" in repr(f)
    finally:
        ditParams["repr.print"] = old


@pytest.mark.parametrize("dist", [dyadic, triadic])
def test_dyadic_triadic_rank(dist):
    """Both need all eight support points."""
    b = nonnegative_rank_bounds(dist)
    assert (b.lower, b.upper, b.fooling, b.flattening) == (8, 8, 8, (4, 4, 4))
    assert b.exact
    assert b.mixture is None


def test_rank_from_em():
    """When the lower bound is below the support size, an exact EM fit closes the gap."""
    b = nonnegative_rank_bounds(giant_bit(3, 2))
    assert (b.lower, b.upper, b.mixture) == (2, 2, None)
    product = dit.uniform([f"{a}{b}{c}" for a in "01" for b in "01" for c in "01"])
    assert nonnegative_rank_bounds(product).mixture == 1
    p, q = np.array([0.8, 0.2]), np.array([0.3, 0.7])
    pmf = 0.4 * np.einsum("i,j,k->ijk", p, p, p) + 0.6 * np.einsum("i,j,k->ijk", q, q, q)
    mix = dit.Distribution([f"{a}{b}{c}" for a in "01" for b in "01" for c in "01"], pmf.ravel())
    b = nonnegative_rank_bounds(mix)
    assert (b.fooling, b.flattening, b.upper, b.mixture) == (1, (2, 2, 2), 2, 2)
    assert b.exact


def test_rank_bounds_can_differ():
    """A generic 2 x 2 x 2 distribution: rank-2 flattenings, but EM needs three components."""
    from itertools import product as cartesian

    rng = np.random.default_rng(0)
    d = dit.Distribution(["".join(o) for o in cartesian("01", repeat=3)], rng.dirichlet(np.ones(8)))
    b = nonnegative_rank_bounds(d)
    assert (b.lower, b.upper) == (2, 3)
    assert not b.exact


def test_rank_search_limit():
    """With no fits allowed the upper bound is the support size."""
    d = dit.Distribution(["000", "011", "101", "110", "111"], [0.2] * 5)
    b = nonnegative_rank_bounds(d, k_max=0)
    assert b.upper == 5
    assert b.mixture is None
    assert b.lower <= b.upper


def test_hypergraph_weights():
    """Weights of wires, copies and parities; None for generic factors; nothing for local ones."""
    assert subvariable_factorization(dyadic).hypergraph_weights() == {(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0}
    assert subvariable_factorization(triadic).hypergraph_weights() == {(0, 1, 2): 2.0}
    assert subvariable_factorization(giant_bit(3, 3)).hypergraph_weights() == {(0, 1, 2): pytest.approx(np.log2(3))}
    assert subvariable_factorization(dit.uniform(["00", "01", "10", "11"])).hypergraph_weights() == {}
    generic = dit.Distribution(["00", "01", "10"], [0.5, 0.25, 0.25])
    assert subvariable_factorization(generic).hypergraph_weights() is None

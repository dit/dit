"""
Tests for dit.factorizations.network.
"""

import numpy as np
import pytest

import dit
from dit.example_dists import Xor, dyadic, giant_bit, triadic
from dit.exceptions import ditException
from dit.factorizations import network_factorization, network_obstructions
from dit.params import ditParams

TRIANGLE = [(0, 1), (0, 2), (1, 2)]


def test_dyadic_is_a_triangle():
    """Dyadic fits the triangle with three uniform bits, exactly."""
    f = network_factorization(dyadic, TRIANGLE, 2)
    assert f.exact
    assert f.kind == "network"
    assert f.hypergraph() == TRIANGLE
    assert f.bond_dims == (2, 2, 2)
    assert f.reconstruct().is_approx_equal(dyadic, atol=1e-6)
    for pi in f.source_dists:
        assert np.allclose(pi, [0.5, 0.5], atol=1e-4)
    assert [c.shape for c in f.conditionals] == [(2, 2, 4), (2, 2, 4), (2, 2, 4)]


def test_triadic_is_not_a_triangle():
    """EM cannot fit triadic on the triangle, and the obstruction proves no fit exists."""
    f = network_factorization(triadic, TRIANGLE, 2)
    assert not f.exact
    assert network_obstructions(triadic, TRIANGLE) == [((0, 1, 2), pytest.approx(1.0), 0.0)]
    assert network_obstructions(triadic, TRIANGLE, [4, 4, 4]) == [((0, 1, 2), pytest.approx(1.0), 0.0)]


def test_triadic_with_a_common_source():
    """Adding a source on all three variables removes the obstruction and allows an exact fit."""
    sources = [(0, 1, 2), (0, 1, 2)]
    assert network_obstructions(triadic, sources, 2) == []
    assert network_factorization(triadic, sources, [2, 4], n_init=20).exact


def test_star_is_a_mixture():
    """One source on every variable is a mixture of products."""
    f = network_factorization(giant_bit(3, 2), [(0, 1, 2)], 2)
    assert f.exact
    assert network_obstructions(giant_bit(3, 2), [(0, 1, 2)], 1) == [
        ((0, 1), pytest.approx(1.0), 0.0),
        ((0, 2), pytest.approx(1.0), 0.0),
        ((1, 2), pytest.approx(1.0), 0.0),
        ((0, 1, 2), pytest.approx(1.0), 0.0),
    ]


def test_obstructions_need_capacity():
    """A common part larger than the sources that carry it is an obstruction."""
    copy = giant_bit(2, 4)
    assert network_obstructions(copy, [(0, 1)], 2) == [((0, 1), pytest.approx(2.0), 1.0)]
    assert network_obstructions(copy, [(0, 1)], 4) == []
    assert network_obstructions(copy, [(0, 1)]) == []
    assert network_obstructions(Xor(), TRIANGLE) == []


def test_unfed_variables():
    """A variable fed by no source is modeled by its marginal."""
    d = dit.uniform(["00", "01", "10", "11"])
    f = network_factorization(d, [(0,)], 1)
    assert f.exact
    assert f.conditionals[1].shape == (2,)


def test_iteration_cap():
    """A single EM step is a valid, if poor, fit."""
    f = network_factorization(dyadic, TRIANGLE, 2, n_init=1, maxiter=1)
    assert f.defect > 0


def test_bad_arguments():
    """Bad sources and bond dimensions are refused."""
    with pytest.raises(ditException, match="source"):
        network_factorization(dyadic, [(0, 3)])
    with pytest.raises(ditException, match="source"):
        network_factorization(dyadic, [()])
    with pytest.raises(ditException, match="bond"):
        network_factorization(dyadic, TRIANGLE, [2, 2])
    with pytest.raises(ditException, match="bond"):
        network_obstructions(dyadic, TRIANGLE, [0, 2, 2])


def test_strings():
    """Tables and reprs."""
    f = network_factorization(giant_bit(3, 2), [(0, 1, 2)], 2)
    assert "network" in str(f)
    assert "NetworkFactorization" in repr(f)
    old = ditParams["repr.print"]
    ditParams["repr.print"] = True
    try:
        assert "network" in repr(f)
    finally:
        ditParams["repr.print"] = old

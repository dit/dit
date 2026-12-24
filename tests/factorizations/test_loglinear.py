"""
Tests for dit.factorizations.loglinear.
"""

import numpy as np
import pytest

import dit
from dit.example_dists import dyadic, giant_bit, triadic
from dit.exceptions import ditException
from dit.factorizations import loglinear_factorization, minimal_hypergraph
from dit.params import ditParams

PAIRS = [(0, 1), (0, 2), (1, 2)]


def test_pairwise_models():
    """Dyadic is pairwise; triadic loses its bit of third-order connected information."""
    a = loglinear_factorization(dyadic, PAIRS)
    b = loglinear_factorization(triadic, PAIRS)
    assert a.exact
    assert a.kind == "loglinear"
    assert not b.exact
    assert np.isclose(b.defect, 1.0, atol=1e-6)
    assert (
        b.reconstruct().is_approx_equal(
            dit.uniform([o for o in (f"{x}{y}{z}" for x in "0123" for y in "0123" for z in "0123")]).copy()
        )
        is False
    )
    assert np.isclose(sum(b.reconstruct().pmf), 1.0)


def test_edges_are_normalized():
    """Edges are sorted, non-maximal edges dropped, and uncovered variables added."""
    f = loglinear_factorization(dyadic, [(1, 0), (0,)])
    assert f.hypergraph() == [(2,), (0, 1)]
    assert np.isclose(f.defect, 2.0, atol=1e-6)


def test_bad_edges():
    """Out-of-range, repeated and empty edges are refused."""
    for bad in ([(0, 3)], [(0, 0)], [()]):
        with pytest.raises(ditException, match="hyperedge"):
            loglinear_factorization(dyadic, bad)


@pytest.mark.parametrize(
    ("dist", "edges"),
    [(dyadic, PAIRS), (triadic, [(0, 1, 2)]), (dit.uniform(["000", "001", "010", "011"]), [(0,), (1,), (2,)])],
)
def test_minimal_hypergraph(dist, edges):
    """The minimal models of the standard examples."""
    f = minimal_hypergraph(dist)
    assert f.hypergraph() == edges
    assert f.exact


def test_minimal_hypergraph_of_a_copy():
    """Copies are Markov: two of the three pairs suffice."""
    f = minimal_hypergraph(giant_bit(3, 2))
    assert len(f.hypergraph()) == 2
    assert all(len(e) == 2 for e in f.hypergraph())


def test_strings():
    """Tables and reprs."""
    f = loglinear_factorization(dyadic, PAIRS)
    assert "log-linear" in str(f)
    assert "LogLinearFactorization" in repr(f)
    old = ditParams["repr.print"]
    ditParams["repr.print"] = True
    try:
        assert "log-linear" in repr(f)
    finally:
        ditParams["repr.print"] = old

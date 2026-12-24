"""
Tests for dit.factorizations.pareto.
"""

import numpy as np
import pytest

import dit
from dit.example_dists import dyadic, triadic
from dit.exceptions import ditException
from dit.factorizations import factorization_pareto, kronecker_defect

NOISE = dit.uniform([(a, b, c) for a in "0123" for b in "0123" for c in "0123"])


def _clean_defect(f, clean):
    """The defect of the clean distribution under the encodings and grouping of `f`."""
    from dit.factorizations._system import _System

    system = _System(clean)
    micro = {}
    for v in range(system.n):
        codes = f.encodings[v]
        n = len(next(iter(codes.values())))
        for j in range(n):
            micro[(v, j)] = (v, tuple(codes[s][j] for s in system.alphabets[v]))
    total = system.entropy([system.identity(v) for v in range(system.n)])
    return sum(system.entropy([micro[m] for m in factor.micro]) for factor in f.factors) - total


@pytest.mark.parametrize(("clean", "k", "defect"), [(dyadic, 3, 0.1239), (triadic, 2, 0.0768)])
def test_noisy_front_contains_true_structure(clean, k, defect):
    """Five percent noise: the front keeps the true structure at a small defect."""
    noisy = dit.mixture_distribution([clean, NOISE], [0.95, 0.05])
    front = factorization_pareto(noisy)
    f = front[k - 1]
    assert len(f) == k
    assert np.isclose(f.defect, defect, atol=1e-4)
    assert np.isclose(_clean_defect(f, clean), 0.0)
    assert not f.exact


def test_defects_nondecreasing_and_match_kronecker():
    """The front is monotone, and its three-factor point is the wires' Kronecker defect."""
    noisy = dit.mixture_distribution([dyadic, NOISE], [0.95, 0.05])
    front = factorization_pareto(noisy)
    defects = [f.defect for f in front]
    assert defects == sorted(defects)
    assert [len(f) for f in front] == list(range(1, 7))
    wires = kronecker_defect(noisy, [(2, 2, 1), (1, 2, 2), (2, 1, 2)])
    assert np.isclose(front[2].defect, wires.defect)


def test_exact_front():
    """Without noise the finest factorization appears with zero defect."""
    front = factorization_pareto(triadic)
    assert front[1].exact
    assert sorted(front[1].types()) == ["copy", "parity"]


def test_non_uniform_product():
    """A scrambled non-uniform Q x R on 4-symbol variables has an exact two-factor point."""
    rng = np.random.default_rng(4)
    q, r = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4))
    outcomes, probs = [], []
    for (a, b), (c, d) in ((divmod(i, 2), divmod(j, 2)) for i in range(4) for j in range(4)):
        outcomes.append((2 * a + c, 2 * b + d))
        probs.append(q[2 * a + b] * r[2 * c + d])
    dist = dit.Distribution(outcomes, probs)
    front = factorization_pareto(dist)
    assert front[1].exact
    assert front[1].hypergraph() == [(0, 1), (0, 1)]
    assert not front[2].exact


def test_budget():
    """Searches beyond the budget are refused."""
    with pytest.raises(ditException, match="budget"):
        factorization_pareto(dyadic, budget=10)
    with pytest.raises(ditException, match="grouping"):
        factorization_pareto(dyadic, budget=100)
    with pytest.raises(ditException, match="budget"):
        factorization_pareto(dit.uniform([(a, b) for a in range(8) for b in range(8) if a == b]), budget=100)

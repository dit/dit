"""
Tests for dit.algorithms.broja_barrier.
"""

import numpy as np
import pytest
from numpy.linalg import LinAlgError

from dit import Distribution
from dit.algorithms import broja_barrier
from dit.algorithms.broja_barrier import _barrier, _uniques, broja_barrier_solve
from dit.algorithms.broja_method import broja_solve_bivariate
from dit.pid.distributions import bivariates

SOURCES = [(0,), (1,)]
TARGET = [2]

SHAPES = [(2, 2, 2), (2, 3, 4), (3, 3, 3), (4, 2, 3), (4, 4, 2)]


def _random_joint(shape, seed, sparse):
    """
    A random joint distribution of two sources and a target, with about a third of its entries
    zero if `sparse`.
    """
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(np.prod(shape), 0.5))
    if sparse:
        p[rng.random(p.size) < 1 / 3] = 0
        p[rng.integers(p.size)] += 0.1
        p /= p.sum()
    return p.reshape(shape)


def _coupling(p):
    """p(y) p(x0 | y) p(x1 | y), the sources independent given the target."""
    py = p.sum(axis=(0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(p.sum(axis=1)[:, None, :] * p.sum(axis=0)[None, :, :] / py)


LAWS = [(shape, seed, sparse) for shape in SHAPES for seed in range(3) for sparse in (False, True)]


@pytest.mark.parametrize(("shape", "seed", "sparse"), LAWS)
def test_certified_and_marginal(shape, seed, sparse):
    """
    The result has the source-target marginals of the distribution, its unique informations
    are certified to within 1e-9 nats, and the coupling has the same ones.
    """
    p = _random_joint(shape, seed, sparse)
    q, gap, _ = _barrier(p)
    assert q.min() >= 0
    assert q.sum(axis=1) == pytest.approx(p.sum(axis=1), abs=1e-12)
    assert q.sum(axis=0) == pytest.approx(p.sum(axis=0), abs=1e-12)
    assert gap <= 1e-9
    coupled, gap_coupled, _ = _barrier(_coupling(p))
    assert gap_coupled <= 1e-9
    assert _uniques(coupled) == pytest.approx(_uniques(q), abs=1e-9)


@pytest.mark.parametrize(("shape", "seed", "sparse"), LAWS)
def test_matches_cone(shape, seed, sparse):
    """
    The barrier method agrees with the exponential cone program, which ECOS solves to about
    1e-6 bits.
    """
    pytest.importorskip("ecos")
    from dit.algorithms.broja_cone import broja_cone_solve

    d = Distribution.from_ndarray(_random_joint(shape, seed, sparse))
    _, barrier = broja_barrier_solve(d, SOURCES, TARGET)
    _, cone = broja_cone_solve(d, SOURCES, TARGET)
    assert barrier["ui_source0"] == pytest.approx(cone["ui_source0"], abs=1e-5)
    assert barrier["ui_source1"] == pytest.approx(cone["ui_source1"], abs=1e-5)


def test_no_freedom():
    """
    When the target determines both sources the marginals determine the distribution, which
    the method returns without a Newton step.
    """
    q_dist, meta = broja_barrier_solve(bivariates["cat"], SOURCES, TARGET)
    assert meta["newton_steps"] == 0
    assert meta["converged"]
    assert meta["gap"] <= 1e-12
    assert meta["ui_source0"] == pytest.approx(1.0, abs=1e-12)
    assert meta["ui_source1"] == pytest.approx(1.0, abs=1e-12)
    assert q_dist.pmf.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("tiny", [1e-50, 1e-200, 2.2250738585072014e-308])
def test_negligible_probabilities(tiny):
    """
    Probabilities far below rounding leave the unique informations, and their certificate,
    as they would be without them, even where their barrier terms would overflow.
    """
    p = _random_joint((2, 2, 2), 4, sparse=False)
    p.flat[[1, 6]] = tiny
    p /= p.sum()
    zeroed = p.copy()
    zeroed.flat[[1, 6]] = 0
    q, gap, _ = _barrier(p)
    assert gap <= 1e-9
    assert _uniques(q) == pytest.approx(_uniques(_barrier(zeroed)[0]), abs=1e-12)
    _, meta = broja_solve_bivariate(Distribution.from_ndarray(p), SOURCES, TARGET, method="barrier")
    assert meta["method"] == "barrier"


def test_cut_short(monkeypatch):
    """
    A solve cut short says so: its certified gap, still a valid bound, exceeds the threshold for
    convergence, and the unique informations are within it of their exact values.
    """
    d = Distribution.from_ndarray(_random_joint((3, 3, 3), 0, sparse=False))
    _, exact = broja_barrier_solve(d, SOURCES, TARGET)
    monkeypatch.setattr(broja_barrier, "_MAX_STEPS", 1)
    _, short = broja_barrier_solve(d, SOURCES, TARGET)
    assert not short["converged"]
    for key in ("ui_source0", "ui_source1"):
        excess = short[key] - exact[key]
        assert -1e-12 <= excess <= short["gap"] / np.log(2) + 1e-12


@pytest.mark.parametrize("seed", [0, 1])
def test_newton_systems_definite(monkeypatch, seed):
    """
    The Newton systems stay positive definite when blocks (x0, x1) vanish at the optimum, as
    on these laws. In absolute coordinates a third of their systems were indefinite after
    rounding, and failed to factor with some linear algebra libraries.
    """
    smallest = []
    factor = broja_barrier.cho_factor

    def checked(hess):
        smallest.append(np.linalg.eigvalsh(hess).min())
        return factor(hess)

    monkeypatch.setattr(broja_barrier, "cho_factor", checked)
    _, gap, _ = _barrier(_random_joint((4, 4, 2), seed, sparse=True))
    assert gap <= 1e-9
    assert min(smallest) > 0


def test_least_squares_fallback(monkeypatch):
    """
    A Newton system that fails to factor is solved as least squares, to the same result.
    """
    p = _random_joint((3, 3, 3), 0, sparse=False)
    q, _, _ = _barrier(p)

    def fail(hess):
        msg = "not positive definite"
        raise LinAlgError(msg)

    monkeypatch.setattr(broja_barrier, "cho_factor", fail)
    q_lstsq, gap, _ = _barrier(p)
    assert gap <= 1e-9
    assert _uniques(q_lstsq) == pytest.approx(_uniques(q), abs=1e-9)

"""
Tests for the seeded, peeling and annealing searches.
"""

import numpy as np
import pytest

import dit
from dit.example_dists import Xor, dyadic, giant_bit, triadic
from dit.exceptions import ditException
from dit.factorizations import subvariable_factorization
from dit.factorizations._system import _System
from dit.factorizations.search import _grid_from_bijection, anneal, meet_seeds, peel, seeded_options


def _scramble(dist, seed):
    """Relabel every variable by an independent random bijection of its alphabet."""
    rng = np.random.default_rng(seed)
    maps = [dict(zip(a, rng.permutation(len(a)).tolist(), strict=True)) for a in dist.alphabet]
    return dit.Distribution([tuple(maps[i][s] for i, s in enumerate(o)) for o in dist.outcomes], dist.pmf)


def _widen(dist):
    """Pair every 4-symbol variable with its own independent uniform bit."""
    outcomes, probs = [], []
    for o, p in dist.zipped():
        for e in range(8):
            bits = [(e >> i) & 1 for i in range(3)]
            outcomes.append(tuple(2 * int(s) + b for s, b in zip(o, bits, strict=True)))
            probs.append(p / 8)
    return dit.Distribution(outcomes, probs)


@pytest.mark.parametrize("seed", range(5))
def test_wide_dyadic(seed):
    """8-symbol variables are beyond exhaustive search but are found by peeling meets."""
    f = subvariable_factorization(_scramble(_widen(dyadic), seed), budget=3000)
    assert f.status == "best found"
    assert f.exact
    assert f.types() == ["local", "local", "local", "wire", "wire", "wire"]
    assert f.hypergraph() == [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]


@pytest.mark.parametrize("seed", range(5))
def test_wide_triadic(seed):
    """Peeling the copied bit leaves a 4-symbol problem with the parity bit."""
    f = subvariable_factorization(_scramble(_widen(triadic), seed), method="seeded", budget=3000)
    assert f.exact
    assert sorted(f.types()) == ["copy", "local", "local", "local", "parity"]


def test_wide_giant_bit():
    """A uniform 8-valued copy splits into three copied bits."""
    f = subvariable_factorization(_scramble(giant_bit(3, 8), 2), budget=1000)
    assert f.types() == ["copy", "copy", "copy"]


def test_seeded_without_meets():
    """Without meets, the seeded search falls back to every grid."""
    f = subvariable_factorization(Xor(), method="seeded")
    assert f.types() == ["parity"]
    assert f.status == "best found"


def test_seeded_over_budget():
    """The seeded search refuses problems beyond its budget."""
    xx = dit.uniform([(a, b, c) for a in range(8) for b in range(8) for c in [(a + b) % 8]])
    with pytest.raises(ditException, match="budget"):
        subvariable_factorization(xx, method="seeded", budget=100)


def test_anneal_returns_exact_factorization():
    """Annealing is a fallback: its answer is exact but not necessarily finest."""
    w = _scramble(_widen(dyadic), 1)
    f = subvariable_factorization(w, method="anneal", budget=300, rng=0)
    assert f.status == "best found"
    assert f.exact
    assert len(f) >= 1
    assert f.reconstruct().is_approx_equal(w)


def test_auto_falls_back_to_anneal():
    """With nothing to peel and too many grids, auto anneals."""
    xx = dit.uniform([(a, b, c) for a in range(8) for b in range(8) for c in [(a + b) % 8]])
    f = subvariable_factorization(xx, budget=50, rng=1)
    assert f.status == "best found"
    assert f.exact


def test_anneal_binary_only():
    """Binary variables cannot be split, so annealing returns its start."""
    system = _System(Xor())
    choice, score, _ = anneal(system, 1e-9, 10, np.random.default_rng(0))
    assert score[0] == -1
    assert len(choice) == 3


def test_anneal_start():
    """Annealing can start from given bijections."""
    system = _System(_scramble(dyadic, 0))
    start = [((2, 2), np.arange(4))] * 3
    choice, _, _ = anneal(system, 1e-9, 50, np.random.default_rng(0), start=start)
    assert all(len(g) in (1, 2) for g in choice)


def test_meet_seeds_and_options():
    """Dyadic has two seeds per variable, and they pin down its grid."""
    system = _System(dyadic)
    seeds = meet_seeds(system)
    assert [len(s) for s in seeds] == [2, 2, 2]
    options = seeded_options(system, seeds)
    assert [len(o) for o in options] == [1, 1, 1]


def test_grid_from_bijection_is_canonical():
    """Bijections differing by a relabeling of micro values give the same grid."""
    assert _grid_from_bijection([0, 1, 2, 3], (2, 2)) == _grid_from_bijection([3, 2, 1, 0], (2, 2))


def _never(outcomes, probs, sizes):
    """A search that declines every problem, to force peeling."""
    return None


def _table(pairs):
    outcomes = [o for o, _ in pairs]
    probs = [p for _, p in pairs]
    return outcomes, probs


def test_peel_nonuniform_meet_and_outside_variable():
    """A biased shared bit is peeled; the rest has no meets and stays trivial."""
    pairs = []
    for m, pm in ((0, 0.3), (1, 0.7)):
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    pairs.append(((2 * m + a, 2 * m + b, c), pm / 8))
    choice = peel(*_table(pairs), [4, 4, 2], 1e-9, 1000, _never)
    assert [len(g) for g in choice] == [2, 2, 1]


def test_peel_unequal_blocks():
    """Meet blocks of different sizes cannot be peeled."""
    pairs = [((0, 0), 0.25)] + [((i, j), 0.75 / 9) for i in (1, 2, 3) for j in (1, 2, 3)]
    assert peel(*_table(pairs), [4, 4], 1e-9, 1000, _never) is None


def test_peel_different_supports():
    """Slices with supports of different sizes are not isomorphic."""
    pairs = [((0, 0), 0.15), ((0, 1), 0.15), ((1, 0), 0.2)] + [((i, j), 0.125) for i in (2, 3) for j in (2, 3)]
    assert peel(*_table(pairs), [4, 4], 1e-9, 1000, _never) is None


def test_peel_isomorphism_search():
    """Slices that match only after relabeling are peeled, unless the node budget runs out."""
    a = {(0, 0): 0.1, (0, 1): 0.2, (1, 0): 0.3, (1, 1): 0.4}
    swap = {0: 3, 1: 2}
    b = {(swap[x], swap[y]): p for (x, y), p in a.items()}
    pairs = [(o, p / 2) for o, p in a.items()] + [(o, p / 2) for o, p in b.items()]
    assert peel(*_table(pairs), [4, 4], 1e-9, 1000, _never) is not None
    assert peel(*_table(pairs), [4, 4], 1e-9, 1, _never) is None
    c = {(2, 2): 0.25, (2, 3): 0.25, (3, 2): 0.25, (3, 3): 0.25}
    pairs = [(o, p / 2) for o, p in a.items()] + [(o, p / 2) for o, p in c.items()]
    assert peel(*_table(pairs), [4, 4], 1e-9, 1000, _never) is None

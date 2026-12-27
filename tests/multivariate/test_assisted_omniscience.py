"""
Tests for dit.multivariate.assisted_omniscience.
"""

from itertools import product

import numpy as np
import pytest
from hypothesis import given, settings

import dit
from dit.example_dists import Xor, giant_bit
from dit.exceptions import ditException
from dit.multivariate import assisted_omniscience, entropy
from dit.multivariate.assisted_omniscience import _minimum_entropy_coloring
from dit.utils.testing import distributions


def _set_partitions(items):
    """Yield every partition of ``items`` into nonempty blocks."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for partition in _set_partitions(rest):
        yield [[first], *partition]
        for i in range(len(partition)):
            yield [*partition[:i], [first, *partition[i]], *partition[i + 1 :]]


def _brute_force(outcomes, pmf):
    """Minimum entropy over partitions into sets differing in every coordinate."""
    best = np.inf
    for partition in _set_partitions(list(range(len(outcomes)))):
        if all(
            all(x != y for x, y in zip(outcomes[a], outcomes[b], strict=True))
            for block in partition
            for a in block
            for b in block
            if a < b
        ):
            masses = [sum(pmf[a] for a in block) for block in partition]
            best = min(best, -sum(q * np.log2(q) for q in masses))
    return best


def _random_sparse(seed, alphabets=(3, 3, 2), size=7):
    rng = np.random.default_rng(seed)
    support = [tuple(o) for o in rng.permutation(list(product(*map(range, alphabets))))[:size]]
    return dit.Distribution(support, rng.dirichlet(np.ones(size)))


def _lower_bound(dist, rvs):
    flat = [i for rv in rvs for i in rv]
    return max(entropy(dist, [i for i in flat if i not in rv], rv) for rv in rvs)


@pytest.mark.parametrize(
    ("dist", "value"),
    [
        (Xor(), 2.0),
        (dit.uniform(["".join(o) for o in product("01", repeat=3)]), 2.0),
        (dit.uniform(["00", "01", "10", "11"]), 1.0),
        (dit.uniform(["00", "11"]), 0.0),
        (giant_bit(3, 2), 0.0),
        (dit.uniform([(0, 0), (1, 1), (2, 0), (3, 1)]), 1.0),
    ],
)
def test_known_values(dist, value):
    """Closed-form values."""
    assert assisted_omniscience(dist) == pytest.approx(value)


def test_xor_exceeds_rate():
    """
    One copy of xor needs every outcome told apart, but two copies need only
    one bit per copy: U = a + w b over GF(4).
    """
    d = Xor()
    assert _lower_bound(d, [[0], [1], [2]]) == pytest.approx(1.0)
    assert assisted_omniscience(d) == pytest.approx(2.0)
    pair = (d @ d).coalesce([[0, 3], [1, 4], [2, 5]])
    assert assisted_omniscience(pair) == pytest.approx(2.0)


@pytest.mark.parametrize("seed", range(10))
def test_brute_force(seed):
    """The integer program matches enumeration of all set partitions."""
    d = _random_sparse(seed)
    outcomes, pmf = zip(*d.zipped(), strict=True)
    assert assisted_omniscience(d) == pytest.approx(_brute_force(outcomes, pmf), abs=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_witness(seed):
    """The optimal coloring is a valid U with the reported entropy."""
    d = _random_sparse(seed, alphabets=(3, 3, 3), size=12)
    outcomes, pmf = zip(*d.zipped(), strict=True)
    value, blocks = _minimum_entropy_coloring(outcomes, pmf)
    color = {outcomes[a]: str(c) for c, block in enumerate(blocks) for a in block}
    du = dit.Distribution([(*o, color[o]) for o in outcomes], pmf)
    assert entropy(du, [3]) == pytest.approx(value)
    for i in range(3):
        others = [j for j in range(3) if j != i]
        assert entropy(du, others, [i, 3]) == pytest.approx(0.0, abs=1e-12)


@settings(deadline=None, max_examples=25)
@given(dist=distributions(alphabets=((2, 3),) * 3))
def test_bounds(dist):
    """max_i H(X_{-i} | X_i) <= A <= H(X)."""
    rvs = [[0], [1], [2]]
    value = assisted_omniscience(dist)
    assert _lower_bound(dist, rvs) - 1e-9 <= value <= entropy(dist) + 1e-9


def test_two_terminals_match_rook_graph():
    """For a pair the graph is the rook's graph on the support."""
    d = dit.Distribution(["00", "01", "10", "12", "21"], [0.3, 0.2, 0.2, 0.2, 0.1])
    outcomes, pmf = zip(*d.zipped(), strict=True)
    assert assisted_omniscience(d) == pytest.approx(_brute_force(outcomes, pmf))


def test_rvs_groups_and_names():
    """Terminals can observe several variables, and unused variables are marginalized."""
    d = Xor()
    d.set_rv_names("XYZ")
    assert assisted_omniscience(d, [["X", "Y"], ["Z"]]) == pytest.approx(1.0)
    assert assisted_omniscience(d, [[0], [1]]) == pytest.approx(1.0)
    assert assisted_omniscience(d, [[0, 1, 2]]) == pytest.approx(0.0)


def test_conditional():
    """Conditioning averages the measure over the values of the condition."""
    # Given Z = 0, (X, Y) is a uniform pair of bits (1 bit); given Z = 1, X = 0
    # and Y is 0 with probability 3/4 (h(3/4) bits).
    d = dit.Distribution(["000", "010", "100", "110", "001", "011"], [1 / 8] * 4 + [3 / 8, 1 / 8])
    expected = 0.5 * 1.0 + 0.5 * entropy(dit.Distribution(["0", "1"], [3 / 4, 1 / 4]))
    assert assisted_omniscience(d, [[0], [1]], [2]) == pytest.approx(expected)
    assert assisted_omniscience(Xor(), [[0], [1]], [2]) == pytest.approx(0.0)


def test_log_base():
    """Values follow the distribution's log base."""
    d = Xor()
    d.set_base("e")
    assert assisted_omniscience(d) == pytest.approx(2 * np.log(2))


def test_symbolic_raises():
    """Symbolic distributions are rejected."""
    pytest.importorskip("sympy")
    from dit.symbolic import symbolic_distribution, symbols

    p = symbols("p")
    d = symbolic_distribution(["00", "11"], [p, 1 - p])
    with pytest.raises(ditException):
        assisted_omniscience(d)

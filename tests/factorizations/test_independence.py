"""
Tests for dit.factorizations.independence and dit.factorizations.classify.
"""

from itertools import product

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import dit
from dit.example_dists import Xor, dyadic, giant_bit
from dit.factorizations import factor_type, finest_independent_partition
from dit.multivariate import entropy


def _set_partitions(items):
    """All set partitions of a list."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in _set_partitions(rest):
        for i in range(len(part)):
            yield [*part[:i], [first, *part[i]], *part[i + 1 :]]
        yield [[first], *part]


def _independent(dist, partition, tol=1e-9):
    blocks = [entropy(dist, block) for block in partition]
    return sum(blocks) - entropy(dist) <= tol


def _planted(n, blocks, seed):
    """A distribution over n bits that is a product over the given blocks."""
    rng = np.random.default_rng(seed)
    tables = [rng.dirichlet(np.ones(2 ** len(b)) * 0.5) for b in blocks]
    outcomes, probs = [], []
    for values in product((0, 1), repeat=n):
        p = 1.0
        for b, t in zip(blocks, tables, strict=True):
            p *= t[int("".join(str(values[i]) for i in b), 2)]
        outcomes.append(values)
        probs.append(p)
    return dit.Distribution(outcomes, probs)


@st.composite
def planted_partitions(draw):
    n = draw(st.integers(min_value=2, max_value=5))
    labels = draw(st.lists(st.integers(min_value=0, max_value=n - 1), min_size=n, max_size=n))
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    return n, sorted(groups.values()), draw(st.integers(min_value=0, max_value=2**16))


@given(planted_partitions())
def test_finest_matches_brute_force(case):
    """The result is the meet of every independence partition found by brute force."""
    n, blocks, seed = case
    d = _planted(n, blocks, seed)
    found = finest_independent_partition(d)
    valid = [p for p in _set_partitions(list(range(n))) if _independent(d, p)]
    assert _independent(d, found)
    for p in valid:
        for block in found:
            assert any(set(block) <= set(other) for other in p)
    # generic random blocks are not further separable
    assert sorted(map(sorted, found)) == sorted(map(sorted, blocks))


def test_xor_is_one_block():
    """Pairwise independence is not enough."""
    assert finest_independent_partition(Xor()) == [[0, 1, 2]]


def test_rvs_groups():
    """Coalesced variables are reported by their specification."""
    d = dit.Distribution(["00", "11", "01", "10"], [1 / 4] * 4)
    assert finest_independent_partition(d, [[0], [1]]) == [[[0]], [[1]]]
    assert finest_independent_partition(dyadic, [[0, 1], [2]]) == [[[0, 1], [2]]]


@pytest.mark.parametrize(
    ("dist", "kind"),
    [
        (Xor(), "parity"),
        (giant_bit(3, 2), "copy"),
        (giant_bit(2, 3), "wire"),
        (dit.Distribution(["0", "1"], [1 / 2, 1 / 2]), "local"),
        (dit.Distribution(["00", "01", "11"], [1 / 3] * 3), "generic"),
        (dyadic, "generic"),
        (dit.Distribution(["000", "011", "101", "110"], [0.4, 0.1, 0.1, 0.4]), "generic"),
    ],
)
def test_factor_type(dist, kind):
    """Factor types of single-factor distributions."""
    assert factor_type(dist) == kind


def test_parity_of_four():
    """Four-way parity is a parity factor."""
    outcomes = ["".join(map(str, (*v, sum(v) % 2))) for v in product((0, 1), repeat=3)]
    assert factor_type(dit.uniform(outcomes)) == "parity"


def test_ternary_parity():
    """Z = X + Y mod 3 is a parity factor."""
    outcomes = [f"{x}{y}{(x + y) % 3}" for x in range(3) for y in range(3)]
    assert factor_type(dit.uniform(outcomes)) == "parity"

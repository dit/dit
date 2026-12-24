"""
Tests for dit.factorizations.linear.
"""

from itertools import product

import numpy as np
import pytest

import dit
from dit.example_dists import Xor, dyadic, triadic
from dit.exceptions import ditException
from dit.factorizations import local_function_rank, support_parity_checks


def _scramble(dist, seed):
    rng = np.random.default_rng(seed)
    maps = [dict(zip(a, rng.permutation(len(a)).tolist(), strict=True)) for a in dist.alphabet]
    return dit.Distribution([tuple(maps[i][s] for i, s in enumerate(o)) for o in dist.outcomes], dist.pmf)


@pytest.mark.parametrize(
    ("dist", "q", "rank"), [(dyadic, 2, 7), (triadic, 2, 6), (dyadic, 3, 7), (triadic, 3, 8), (Xor(), 2, 3)]
)
def test_ranks(dist, q, rank):
    """Ranks are invariant under relabeling."""
    assert local_function_rank(dist, q=q) == rank
    assert local_function_rank(_scramble(dist, 11), q=q) == rank


@pytest.mark.parametrize("dist", [dyadic, triadic, Xor()])
def test_checks_hold_on_support(dist):
    """Every parity check vanishes on every outcome, and their number is the corank."""
    checks = support_parity_checks(dist)
    n_rows = sum(len(a) for a in dist.alphabet)
    assert len(checks) == n_rows - local_function_rank(dist)
    for check in checks:
        for o in dist.outcomes:
            assert sum(check.get((i, s), 0) for i, s in enumerate(o)) % 2 == 0


def test_xor_check():
    """XOR's check x + y + z = 0, on indicators of the value one, is in the span of the basis."""
    from dit.factorizations.linear import _rref

    keys = [(i, s) for i in range(3) for s in "01"]
    basis = [[c.get(k, 0) for k in keys] for c in support_parity_checks(Xor())]
    target = [1 if s == "1" else 0 for _, s in keys]
    assert len(_rref(basis, 2)[1]) == len(_rref([*basis, target], 2)[1])


def test_ternary_checks():
    """Z = X + Y mod 3 has full rank over GF(2) but not over GF(3)."""
    d = dit.uniform([(x, y, (x + y) % 3) for x, y in product(range(3), repeat=2)])
    assert local_function_rank(d, q=3) < len(d.outcomes)
    for check in support_parity_checks(d, q=3):
        for o in d.outcomes:
            assert sum(check.get((i, s), 0) for i, s in enumerate(o)) % 3 == 0


def test_q_must_be_prime():
    """Composite q is refused."""
    with pytest.raises(ditException, match="prime"):
        local_function_rank(dyadic, q=4)

"""Numerical regressions for the positive exact finite PID verdicts.

The Lean proofs quantify over all finite laws. These tests exercise the same
identities on small generated laws; in particular, the regularity tests probe
paths, not arbitrary neighborhoods or limiting derivatives.
"""

from itertools import product
from math import isfinite

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dit import Distribution
from dit.pid._utils import _conditionals
from dit.pid.measures import __all_pids
from dit.shannon import mutual_information

BITS = tuple(product(range(2), repeat=3))
PAIR = ((0,), (1,))
TOL = 5e-5
# A nonconvex auxiliary optimization can settle at different values after
# relabeling, despite exact EI. This is the numerical tolerance of the fixture.
SOLVER_TOL = {"PID_DeltaLambda": 1e-3}
EXPENSIVE = {"PID_DeltaLambda", "PID_IPID", "PID_LN", "PID_MC", "PID_SKAR_owa_UI", "PID_SKAR_owb_UI"}


def _positive_cases():
    for pid in __all_pids:
        for key, claim in pid.claims().items():
            if claim.holds and claim.formal_revision:
                slow = pid.__name__ in EXPENSIVE and key != "SR"
                yield pytest.param(pid, key, id=f"{pid.__name__}-{key}", marks=[pytest.mark.slow] if slow else [])


def _law(rows, pmf):
    table = {}
    for row, p in zip(rows, pmf, strict=True):
        table[row] = table.get(row, 0) + p
    return Distribution(table)


def _pair(pid, dist, sources=PAIR, target=(2,)):
    value = pid(dist, sources, target).get_red(tuple(sources))
    assert isfinite(value)
    return value


def _check(pid, key, dist, sources=PAIR, target=(2,), **kwargs):
    atol = SOLVER_TOL.get(pid.__name__, TOL)
    check = pid(dist, sources, target).check(key, atol=atol, **kwargs)
    assert check.tested > 0 and check.holds is True, str(check)


def _continuity(pid, law, pmf, bias):
    # Interior perturbation and approach to the boundary where off-diagonal
    # outcomes disappear. Both comparisons are smoke tests at a fixed step.
    boundary = _law([(0, 0, 0), (1, 1, 1)], [bias, 1 - bias])
    anchor = [bias, 0, 0, 0, 0, 0, 0, 1 - bias]
    epsilon = 2**-17
    near = _law(BITS, [(1 - epsilon) * a + epsilon * b for a, b in zip(anchor, pmf, strict=True)])
    assert _pair(pid, near) == pytest.approx(_pair(pid, boundary), abs=2e-3)
    near = _law(BITS, [(1 - epsilon) * b + epsilon * a for a, b in zip(anchor, pmf, strict=True)])
    assert _pair(pid, near) == pytest.approx(_pair(pid, law), abs=2e-3)


def _differentiability(pid, pmf, first, offset):
    # Move mass in opposite directions between two arbitrary sample cells.
    second = (first + offset) % len(BITS)
    center = _pair(pid, _law(BITS, pmf))
    step = min(pmf[first], pmf[second]) / 8

    def slope(h):
        weights = list(pmf)
        weights[first] -= h
        weights[second] += h
        return (_pair(pid, _law(BITS, weights)) - center) / h

    # Extrapolate each one-sided estimate to cancel the leading curvature term.
    assert 2 * slope(step / 2) - slope(step) == pytest.approx(2 * slope(-step / 2) - slope(-step), abs=6e-3)


@pytest.mark.parametrize(("pid", "key"), list(_positive_cases()))
@settings(max_examples=4)
@given(
    weights=st.lists(st.integers(1, 3), min_size=7, max_size=7),
    numerator=st.integers(2, 6),
    first=st.integers(0, 7),
    offset=st.integers(1, 7),
)
def test_exact_pid_property(pid, key, weights, numerator, first, offset):
    """Exercise every proved property on a generated law appropriate to its scope."""
    # Dyadic inputs keep exact polyhedral solvers' rational coefficients small.
    pmf = [w / 32 for w in [*weights, 32 - sum(weights)]]
    law = _law(BITS, pmf)
    bias = numerator / 8
    if key == "CO":
        _continuity(pid, law, pmf, bias)
    elif key == "DI":
        _differentiability(pid, pmf, first, offset)
    elif key == "SCR":
        # Attach the same context to both sources, including in the bivariate RA law.
        dist = _law([(2 * c + a, 2 * c + b, a & b if c else a ^ b, c) for a, b, c in BITS], pmf)
        strata, (*sources, target) = _conditionals(dist, (3,), [*PAIR, (2,)])
        rhs = mutual_information(dist, (3,), (2,)) + sum(p * _pair(pid, sub, sources, target) for _, p, sub in strata)
        assert _pair(pid, dist) == pytest.approx(rhs, abs=TOL)
    elif key in {"TC", "TM"}:
        dist = _law([(a, b, t, a ^ b) for a, b, t in BITS], pmf)
        _check(pid, key, dist, target=(2, 3))
    elif key in {"ID", "IID"}:
        joint = (
            [p * q for p, q in product((bias, 1 - bias), (0.25, 0.75))]
            if key == "IID"
            else [pmf[2 * i] + pmf[2 * i + 1] for i in range(4)]
        )
        dist = _law([(a, b, a, b) for a, b in product(range(2), repeat=2)], joint)
        assert _pair(pid, dist, target=(2, 3)) == pytest.approx(mutual_information(dist, (0,), (1,)), abs=TOL)
    elif key == "LB":
        dist = _law([(2 * c + a, 2 * c + b, c ^ (a & b)) for a, b, c in BITS], pmf)
        _check(pid, key, dist)
    elif key == "BP":
        # B reveals the target and A only observes its noisy copy. This tests
        # both directions of the iff (one positive unique and one zero unique).
        dist = _law([(a, t, t) for a, _, t in BITS], pmf)
        _check(pid, key, dist)
    elif key == "AD":
        # Independent, generally nonidentical pair laws, with just three cells
        # each to keep product cone enumeration tractable.
        first_law = _law([(0, 0, 0), (1, 0, 0), (1, 1, 1)], [bias / 2, bias / 2, 1 - bias])
        second_law = _law([(0, 0, 0), (0, 0, 1), (1, 1, 1)], [0.25, (1 - bias) / 2, 0.75 - (1 - bias) / 2])
        _check(pid, key, first_law, other=second_law)
    elif key in {"SE", "M0", "M1", "TE"}:
        if key != "SE":
            _check(pid, key, law)
        if key in {"SE", "M0", "M1"}:
            dist = _law([(a, 2 * a + b, t) for a, b, t in BITS], pmf)
            _check(pid, key, dist)
        if key in {"TE", "M1"}:
            dist = _law([(a, 2 * t + b, t) for a, b, t in BITS], pmf)
            assert _pair(pid, dist) == pytest.approx(mutual_information(dist, (0,), (2,)), abs=TOL)
    elif key in {"LP1", "LP"} and pid.claims()[key].formal_scope == "list":
        dist = _law([(a, b, t, a ^ (b & t)) for a, b, t in BITS], pmf)
        _check(pid, key, dist, sources=(*PAIR, (2,)), target=(3,))
        if key == "LP":
            _check(pid, key, law)
    else:
        _check(pid, key, law)

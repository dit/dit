"""
Tests for dit.divergences.kullback_leibler_divergence.
"""

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from dit import Distribution
from dit.divergences import (
    cross_entropy,
    jeffreys_divergence,
    kullback_leibler_divergence,
    renyi_divergence,
    tsallis_divergence,
)
from dit.divergences.pmf import relative_entropy
from dit.exceptions import ditException
from dit.helpers import normalize_pmfs
from dit.shannon import mutual_information
from dit.utils.testing import distributions

d1 = Distribution(["0", "1"], [1 / 2, 1 / 2])
d2 = Distribution(["0", "2"], [1 / 2, 1 / 2])
d3 = Distribution(["0", "1", "2"], [1 / 3, 1 / 3, 1 / 3])
d4 = Distribution(["00", "11"], [2 / 5, 3 / 5])
d5 = Distribution(["00", "11"], [1 / 2, 1 / 2])


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([d1, d3], 0.5849625007211563),
        ([d1, d4], 0.0294468445267841),
        ([d1, d3, [0]], 0.5849625007211563),
        ([d1, d4, [0]], 0.0294468445267841),
        ([d4, d1, [0]], 0.029049405545331419),
        ([d4, d5], 0.029049405545331419),
        ([d5, d4], 0.0294468445267841),
        ([d4, d5, [0], [1]], 0),
        ([d4, d5, [1], [0]], 0),
        ([d1, d2], np.inf),
        ([d2, d1], np.inf),
        ([d3, d1], np.inf),
    ],
)
def test_dkl_1(args, expected):
    """
    Test against several known values.
    """
    assert kullback_leibler_divergence(*args) == pytest.approx(expected)


@pytest.mark.parametrize("d", [d1, d2, d3, d4, d5])
def test_dkl_2(d):
    """
    Test that DKL(d, d) = 0.
    """
    assert kullback_leibler_divergence(d, d) == pytest.approx(0)


@pytest.mark.parametrize(
    "args",
    [
        [d4, d1, None, None],
        [d4, d2, None, None],
        [d4, d3, None, None],
        [d1, d2, [0, 1], None],
        [d3, d4, [1], None],
        [d5, d1, [0], [1]],
        [d4, d3, [1], [0]],
    ],
)
def test_dkl_3(args):
    """
    Test that when p has outcomes that q doesn't have, that we raise an exception.
    """
    first, second, rvs, crvs = args
    with pytest.raises(ditException):
        kullback_leibler_divergence(first, second, rvs, crvs)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([d4, d5], 0.029049405545331419 + 0.0294468445267841),
        ([d4, d5, [0], [1]], 0),
        # d3 has support d1 lacks, so the reverse direction diverges.
        ([d1, d3], np.inf),
        ([d1, d2], np.inf),
    ],
)
def test_jeffreys_known(args, expected):
    """
    The Jeffreys divergence is the sum of the two Kullback-Leibler divergences.
    """
    assert jeffreys_divergence(*args) == pytest.approx(expected)


def test_jeffreys_identical():
    """
    The Jeffreys divergence is zero for identical distributions.
    """
    assert jeffreys_divergence(d1, d1) == pytest.approx(0.0)


@given(dist1=distributions(alphabets=(4,)), dist2=distributions(alphabets=(4,)))
def test_jeffreys_symmetry(dist1, dist2):
    """
    Unlike the Kullback-Leibler divergence, the Jeffreys divergence is symmetric.
    """
    assert jeffreys_divergence(dist1, dist2) == pytest.approx(jeffreys_divergence(dist2, dist1))


@given(dist1=distributions(alphabets=(4,), zeros=False), dist2=distributions(alphabets=(4,), zeros=False))
def test_jeffreys_is_sum_of_kls(dist1, dist2):
    """
    The Jeffreys divergence decomposes into the two Kullback-Leibler divergences.
    """
    expected = kullback_leibler_divergence(dist1, dist2) + kullback_leibler_divergence(dist2, dist1)
    assert jeffreys_divergence(dist1, dist2) == pytest.approx(expected)


@given(dist1=distributions(alphabets=(4,)), dist2=distributions(alphabets=(4,)))
def test_jeffreys_nonnegative(dist1, dist2):
    """
    The Jeffreys divergence is non-negative.
    """
    assert jeffreys_divergence(dist1, dist2) >= -1e-9


# The axiomatic characterization: monotonicity, additivity, superadditivity
# against product references, and lower semicontinuity single out the
# Kullback-Leibler divergence, and each of the four is needed.


def _products_keep_support(*dists):
    """
    Whether products of these distributions keep every outcome; a product of
    tiny probabilities can underflow to zero.
    """
    return all(((d.pmf == 0) | (d.pmf > 1e-150)).all() for d in dists)


@given(
    dist1=distributions(alphabets=(3,)),
    dist2=distributions(alphabets=(3,)),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_dkl_monotone(dist1, dist2, seed):
    """
    Processing both distributions by the same channel cannot increase the
    divergence.
    """
    p, q = normalize_pmfs(dist1, dist2)
    channel = np.random.default_rng(seed).dirichlet(np.full(3, 0.5), size=len(p))
    assert relative_entropy(p @ channel, q @ channel) <= relative_entropy(p, q) + 1e-9


@given(
    p0=distributions(alphabets=(2,)),
    q0=distributions(alphabets=(2,), zeros=False),
    p1=distributions(alphabets=(3,)),
    q1=distributions(alphabets=(3,), zeros=False),
)
def test_dkl_additive(p0, q0, p1, q1):
    """
    The divergence adds over independent pairs.
    """
    assume(_products_keep_support(p0, q0, p1, q1))
    expected = kullback_leibler_divergence(p0, q0) + kullback_leibler_divergence(p1, q1)
    assert kullback_leibler_divergence(p0 @ p1, q0 @ q1) == pytest.approx(expected, abs=1e-9)


@given(
    pxy=distributions(alphabets=(2, 3)),
    qx=distributions(alphabets=(2,), zeros=False),
    qy=distributions(alphabets=(3,), zeros=False),
)
def test_dkl_superadditive(pxy, qx, qy):
    """
    Against a product reference, the divergence exceeds the sum for the
    marginals by exactly the mutual information.
    """
    assume(_products_keep_support(qx, qy))
    ref = qx @ qy
    marginals = kullback_leibler_divergence(pxy, ref, rvs=[0]) + kullback_leibler_divergence(pxy, ref, rvs=[1])
    expected = marginals + mutual_information(pxy, [0], [1])
    assert kullback_leibler_divergence(pxy, ref) == pytest.approx(expected, abs=1e-9)


@given(pxy=distributions(alphabets=(2, 3)), qxy=distributions(alphabets=(2, 3), zeros=False))
def test_dkl_chain_rule(pxy, qxy):
    """
    The divergence of a joint distribution is that of the first marginal plus
    the conditional divergence of the second.
    """
    expected = kullback_leibler_divergence(pxy, qxy, rvs=[0]) + kullback_leibler_divergence(pxy, qxy, rvs=[1], crvs=[0])
    assert kullback_leibler_divergence(pxy, qxy) == pytest.approx(expected, abs=1e-9)


def test_cross_entropy_not_monotone():
    """
    The cross entropy has every property but monotonicity: a channel that
    outputs a fair coin raises it from 0 to 1.
    """
    delta = Distribution(["0", "1"], [1, 0])
    fair = Distribution(["0", "1"], [1 / 2, 1 / 2])
    assert cross_entropy(delta, delta) == pytest.approx(0)
    assert cross_entropy(fair, fair) == pytest.approx(1)


def test_chi_squared_not_additive():
    """
    The chi-squared divergence has every property but additivity.
    """
    p = Distribution(["0", "1"], [3 / 4, 1 / 4])
    q = Distribution(["0", "1"], [1 / 2, 1 / 2])
    chi2 = tsallis_divergence(p, q, 2)
    assert chi2 == pytest.approx(1 / 4)
    assert tsallis_divergence(p @ p, q @ q, 2) == pytest.approx((1 + chi2) ** 2 - 1)


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.75])
def test_renyi_not_superadditive_below_one(alpha):
    """
    Correlated fair bits against a pair of point masses: the gap is
    -alpha / (1 - alpha).
    """
    corr = Distribution(["00", "11"], [1 / 2, 1 / 2])
    point = Distribution(["1"], [1])
    ref = point @ point
    marginals = renyi_divergence(corr, ref, alpha, rvs=[0]) + renyi_divergence(corr, ref, alpha, rvs=[1])
    assert renyi_divergence(corr, ref, alpha) - marginals == pytest.approx(-alpha / (1 - alpha))


@pytest.mark.parametrize(
    ("alpha", "s", "gap"),
    [
        (1.5, 0.01, None),
        (2, 0.1, np.log2(8 * 0.1 * 0.9)),
        (5, 0.2, None),
        (np.inf, 0.2, -1),
    ],
)
def test_renyi_not_superadditive_above_one(alpha, s, gap):
    """
    A joint uniform on an L-shaped support, against a product reference that
    makes the corner unlikely.
    """
    joint = Distribution(["01", "02", "10", "20"], [1 / 4] * 4)
    marginal = Distribution(["0", "1", "2"], [s, (1 - s) / 2, (1 - s) / 2])
    ref = marginal @ marginal
    marginals = renyi_divergence(joint, ref, alpha, rvs=[0]) + renyi_divergence(joint, ref, alpha, rvs=[1])
    difference = renyi_divergence(joint, ref, alpha) - marginals
    assert difference < 0
    if gap is not None:
        assert difference == pytest.approx(gap)


def test_renyi_zero_not_lower_semicontinuous():
    """
    The Renyi divergence of order 0 has every property but lower
    semicontinuity in its first argument.
    """
    fair = Distribution(["0", "1"], [1 / 2, 1 / 2])
    for k in [10, 1000, 10**6]:
        assert renyi_divergence(Distribution(["0", "1"], [1 - 1 / k, 1 / k]), fair, 0) == pytest.approx(0)
    assert renyi_divergence(Distribution(["0"], [1]), fair, 0) == pytest.approx(1)


@pytest.mark.parametrize("alpha", [0, 0.5, 2, np.inf])
@given(
    p0=distributions(alphabets=(2,)),
    q0=distributions(alphabets=(2,), zeros=False),
    p1=distributions(alphabets=(3,)),
    q1=distributions(alphabets=(3,), zeros=False),
)
def test_renyi_additive(alpha, p0, q0, p1, q1):
    """
    Every Renyi divergence adds over independent pairs.
    """
    assume(_products_keep_support(p0, q0, p1, q1))
    expected = renyi_divergence(p0, q0, alpha) + renyi_divergence(p1, q1, alpha)
    assert renyi_divergence(p0 @ p1, q0 @ q1, alpha) == pytest.approx(expected, abs=1e-9)


@given(
    pxy=distributions(alphabets=(2, 3)),
    qx=distributions(alphabets=(2,), zeros=False),
    qy=distributions(alphabets=(3,), zeros=False),
)
def test_chi_squared_and_renyi_zero_superadditive(pxy, qx, qy):
    """
    The chi-squared divergence and the Renyi divergence of order 0 are
    superadditive against product references.
    """
    ref = qx @ qy
    chi2 = tsallis_divergence(pxy, ref, 2, rvs=[0]) + tsallis_divergence(pxy, ref, 2, rvs=[1])
    assert tsallis_divergence(pxy, ref, 2) >= chi2 - 1e-9
    d0 = renyi_divergence(pxy, ref, 0, rvs=[0]) + renyi_divergence(pxy, ref, 0, rvs=[1])
    assert renyi_divergence(pxy, ref, 0) >= d0 - 1e-9

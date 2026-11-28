"""
Tests for dit.divergences.one_shot_divergences.
"""

from itertools import chain, combinations, product

import numpy as np
import pytest
from scipy.optimize import brentq, linprog
from scipy.stats import binom

from dit import Distribution
from dit.divergences import (
    hockey_stick_divergence,
    hypothesis_testing_divergence,
    renyi_divergence,
    smooth_max_divergence,
    variational_distance,
)
from dit.divergences import pmf as pmf_divergences
from dit.divergences.one_shot_divergences import (
    hockey_stick_divergence_pmf,
    hypothesis_testing_divergence_pmf,
    smooth_max_divergence_pmf,
)
from dit.divergences.pmf import relative_entropy
from dit.exceptions import ditException


def _random_pairs(seed, count, max_size=7):
    """Random pmf pairs over shared outcomes; either may have zeros, and some pairs tie."""
    rng = np.random.default_rng(seed)
    pairs = 0
    while pairs < count:
        n = rng.integers(1, max_size + 1)
        p = rng.dirichlet(np.full(n, 0.5))
        p[p < 0.05] = 0
        q = rng.dirichlet(np.full(n, 0.7))
        q[rng.random(n) < 0.15] = 0
        if p.sum() == 0 or q.sum() == 0:
            continue
        p, q = p / p.sum(), q / q.sum()
        if rng.random() < 0.1:
            q = p.copy()
        pairs += 1
        yield p, q


def _random_channel(rng, n, m):
    return rng.dirichlet(np.full(m, 0.5), size=n)


def _type_two_error_lp(p, q, epsilon):
    """The type-II error as a linear program over randomized tests."""
    result = linprog(q, A_ub=[-p], b_ub=[-(1 - epsilon)], bounds=[(0, 1)] * len(p), method="highs")
    return result.fun


def test_aliases():
    assert pmf_divergences.hypothesis_testing_divergence is hypothesis_testing_divergence_pmf
    assert pmf_divergences.hockey_stick_divergence is hockey_stick_divergence_pmf
    assert pmf_divergences.smooth_max_divergence is smooth_max_divergence_pmf


@pytest.mark.parametrize(
    ("epsilon", "expected"),
    [
        (0, 0.0),
        (0.1, np.log2(5 / 4)),
        (0.25, 1.0),
        (0.5, np.log2(3)),
        (1, np.inf),
    ],
)
def test_hypothesis_testing_known(epsilon, expected):
    """
    A biased coin against a fair one: the optimal test decides for the bias on
    heads, and on tails with just enough probability.
    """
    assert hypothesis_testing_divergence_pmf([3 / 4, 1 / 4], [1 / 2, 1 / 2], epsilon) == pytest.approx(expected)


@pytest.mark.parametrize("epsilon", [0, 0.1, 0.25, 0.4999])
def test_hypothesis_testing_off_support(epsilon):
    """
    The outcome `q` cannot produce costs nothing to accept, so the divergence is
    finite until that outcome alone meets the type-I constraint.
    """
    assert hypothesis_testing_divergence_pmf([0.5, 0.5], [1, 0], epsilon) == pytest.approx(-np.log2(1 - 2 * epsilon))
    assert hypothesis_testing_divergence_pmf([0.5, 0.5], [1, 0], 0.5) == np.inf
    assert hypothesis_testing_divergence_pmf([0.5, 0.5, 0], [0, 0, 1], epsilon) == np.inf


@pytest.mark.parametrize("epsilon", [0, 1e-9, 0.05, 0.3, 0.7, 0.999])
def test_hypothesis_testing_matches_linear_program(epsilon):
    for p, q in _random_pairs(0, 150):
        beta = 2.0 ** -hypothesis_testing_divergence_pmf(p, q, epsilon)
        assert beta == pytest.approx(_type_two_error_lp(p, q, epsilon), abs=1e-9)


@pytest.mark.parametrize("epsilon", [0.05, 0.3, 0.7])
def test_hockey_stick_duality(epsilon):
    """
    The type-II error is the Lagrangian dual of the hockey-stick divergence,
    and the optimal weight is one of the likelihood ratios.
    """
    for p, q in _random_pairs(1, 150):
        beta = 2.0 ** -hypothesis_testing_divergence_pmf(p, q, epsilon)
        weights = [a / b for a, b in zip(p, q, strict=True) if a > 0 and b > 0]
        dual = max([0.0] + [(1 - epsilon - hockey_stick_divergence_pmf(p, q, g)) / g for g in weights])
        assert beta == pytest.approx(dual, abs=1e-12)


def test_hypothesis_testing_order_zero():
    """
    At epsilon = 0 the hypothesis-testing divergence is the Rényi divergence of
    order 0.
    """
    d1 = Distribution(["00", "01", "11"], [1 / 2, 1 / 4, 1 / 4])
    d2 = Distribution(["00", "01", "10", "11"], [0.1, 0.2, 0.3, 0.4])
    assert hypothesis_testing_divergence(d1, d2, 0) == pytest.approx(renyi_divergence(d1, d2, 0))
    assert hypothesis_testing_divergence(d2, d1, 0) == pytest.approx(renyi_divergence(d2, d1, 0))


@pytest.mark.parametrize("epsilon", [0.01, 0.2, 0.6, 0.9])
def test_hypothesis_testing_relative_entropy_bound(epsilon):
    """
    D_H^eps <= (D + h(eps)) / (1 - eps), eq. (2) of Wang and Renner.
    """
    h = -epsilon * np.log2(epsilon) - (1 - epsilon) * np.log2(1 - epsilon)
    for p, q in _random_pairs(2, 150):
        bound = (relative_entropy(p, q) + h) / (1 - epsilon)
        assert hypothesis_testing_divergence_pmf(p, q, epsilon) <= bound + 1e-9


def test_hypothesis_testing_monotone_in_epsilon():
    epsilons = [0, 0.01, 0.1, 0.3, 0.5, 0.8, 0.99, 1]
    for p, q in _random_pairs(3, 100):
        values = [hypothesis_testing_divergence_pmf(p, q, eps) for eps in epsilons]
        assert all(a <= b + 1e-12 for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize("epsilon", [0, 0.1, 0.5])
def test_data_processing(epsilon):
    """
    Processing both distributions by the same channel cannot separate them more.
    """
    rng = np.random.default_rng(4)
    for p, q in _random_pairs(4, 100):
        channel = _random_channel(rng, len(p), rng.integers(1, 6))
        pt, qt = p @ channel, q @ channel
        assert (
            hypothesis_testing_divergence_pmf(pt, qt, epsilon)
            <= hypothesis_testing_divergence_pmf(p, q, epsilon) + 1e-9
        )
        gamma = rng.exponential(2)
        assert hockey_stick_divergence_pmf(pt, qt, gamma) <= hockey_stick_divergence_pmf(p, q, gamma) + 1e-12


def test_type_classes_are_sufficient():
    """
    For i.i.d. pairs, the number of ones is a sufficient statistic, so the
    binomial pmfs give the same divergence as the 2**n sequences.
    """
    n, p1, q1 = 8, 0.3, 0.6
    sequences = list(product([0, 1], repeat=n))
    pn = np.array([np.prod([p1 if x else 1 - p1 for x in s]) for s in sequences])
    qn = np.array([np.prod([q1 if x else 1 - q1 for x in s]) for s in sequences])
    k = np.arange(n + 1)
    for epsilon in [0, 0.1, 0.5]:
        brute = hypothesis_testing_divergence_pmf(pn, qn, epsilon)
        types = hypothesis_testing_divergence_pmf(binom.pmf(k, n, p1), binom.pmf(k, n, q1), epsilon)
        assert types == pytest.approx(brute, abs=1e-10)


def test_stein_lemma():
    """
    The normalized divergence approaches the relative entropy from below.
    """
    p1, q1 = 0.3, 0.6
    kl = relative_entropy([1 - p1, p1], [1 - q1, q1])
    rates = []
    for n in [10, 100, 1000]:
        k = np.arange(n + 1)
        rates.append(hypothesis_testing_divergence_pmf(binom.pmf(k, n, p1), binom.pmf(k, n, q1), 0.1) / n)
    assert rates[0] < rates[1] < rates[2] < kl
    assert rates[2] == pytest.approx(0.238056, abs=1e-6)


@pytest.mark.parametrize("epsilon", [-0.1, 1.1, np.nan])
def test_hypothesis_testing_invalid_epsilon(epsilon):
    with pytest.raises(ditException, match="epsilon"):
        hypothesis_testing_divergence_pmf([1 / 2, 1 / 2], [1 / 2, 1 / 2], epsilon)


def test_hypothesis_testing_distributions():
    d1 = Distribution(["00", "01", "11"], [1 / 2, 1 / 4, 1 / 4])
    d2 = Distribution(["00", "01", "10", "11"], [0.1, 0.2, 0.3, 0.4])
    assert hypothesis_testing_divergence(d1, d1, 0.1) == pytest.approx(-np.log2(0.9))
    assert hypothesis_testing_divergence(d1, d2, 0.2, rvs=[0]) == pytest.approx(
        hypothesis_testing_divergence_pmf([3 / 4, 1 / 4], [0.3, 0.7], 0.2)
    )
    assert hypothesis_testing_divergence(d1, d2, 0.2) == pytest.approx(-np.log2(0.1 + 0.2 + 0.4 * 0.05 / 0.25))


@pytest.mark.parametrize("gamma", [0.5, 1, 2])
def test_hockey_stick_events(gamma):
    """
    The hockey-stick divergence is the largest gap P(A) - gamma Q(A).
    """
    for p, q in _random_pairs(5, 60):
        events = chain.from_iterable(combinations(range(len(p)), r) for r in range(len(p) + 1))
        best = max(p[list(a)].sum() - gamma * q[list(a)].sum() for a in events)
        assert hockey_stick_divergence_pmf(p, q, gamma) == pytest.approx(best, abs=1e-12)


@pytest.mark.parametrize("gamma", [0.1, 0.5, 0.9])
def test_hockey_stick_reciprocal(gamma):
    """
    E_gamma(P || Q) = 1 - gamma + gamma E_{1/gamma}(Q || P).
    """
    for p, q in _random_pairs(6, 60):
        expected = 1 - gamma + gamma * hockey_stick_divergence_pmf(q, p, 1 / gamma)
        assert hockey_stick_divergence_pmf(p, q, gamma) == pytest.approx(expected, abs=1e-12)


def test_hockey_stick_known():
    assert hockey_stick_divergence_pmf([1 / 2, 1 / 2], [1, 0], 1 / 4) == pytest.approx(3 / 4)
    assert hockey_stick_divergence_pmf([3 / 4, 1 / 4], [1 / 2, 1 / 2], 0) == pytest.approx(1)
    assert hockey_stick_divergence_pmf([3 / 4, 1 / 4], [1 / 2, 1 / 2], 2) == pytest.approx(0)


def test_hockey_stick_distributions():
    """
    At gamma = 1 the hockey-stick divergence is the variational distance.
    """
    d1 = Distribution(["00", "01", "11"], [1 / 2, 1 / 4, 1 / 4])
    d2 = Distribution(["00", "01", "10", "11"], [0.1, 0.2, 0.3, 0.4])
    assert hockey_stick_divergence(d1, d2, 1) == pytest.approx(variational_distance(d1, d2))
    assert hockey_stick_divergence(d1, d2, 1, rvs=[1]) == pytest.approx(0.1)
    assert hockey_stick_divergence(d1, d2, 0.5) == pytest.approx(0.45 + 0.15 + 0.05)


@pytest.mark.parametrize("gamma", [-1, np.inf, np.nan])
def test_hockey_stick_invalid_gamma(gamma):
    with pytest.raises(ditException, match="gamma"):
        hockey_stick_divergence_pmf([1 / 2, 1 / 2], [1 / 2, 1 / 2], gamma)


def _best_fidelity(p, q, c):
    """
    The largest fidelity to `p` of a subnormalized distribution below `c q`, by
    water-filling.
    """
    support = p > 0
    p, cap = p[support], c * q[support]
    if cap.sum() <= 1:
        return np.sqrt(cap * p).sum()
    t = brentq(lambda t: np.minimum(cap, t * p).sum() - 1, 0, (cap / p).max(), xtol=1e-300)
    return np.sqrt(np.minimum(cap, t * p) * p).sum()


def _smooth_max_bisection(p, q, epsilon):
    """The smooth max-divergence, by bisection on the logarithm of the bound."""
    fidelity = np.sqrt(1 - epsilon**2)
    lo, hi = -60.0, 60.0
    if _best_fidelity(p, q, 2.0**hi) < fidelity:
        return np.inf
    for _ in range(100):
        mid = (lo + hi) / 2
        if _best_fidelity(p, q, 2.0**mid) >= fidelity:
            hi = mid
        else:
            lo = mid
    return hi


def _renyi(p, q, alpha):
    """The Renyi divergence of order alpha > 1 between pmfs."""
    support = p > 0
    if (q[support] == 0).any():
        return np.inf
    return np.log2((p[support] ** alpha * q[support] ** (1 - alpha)).sum()) / (alpha - 1)


@pytest.mark.parametrize("epsilon", [0.1, 0.5, 0.9])
def test_smooth_max_known(epsilon):
    """
    Smoothing a distribution toward itself, or a point mass, only lowers its
    mass.
    """
    p = np.array([0.5, 0.3, 0.2])
    assert smooth_max_divergence_pmf(p, p, epsilon) == pytest.approx(np.log2(1 - epsilon**2))
    assert smooth_max_divergence_pmf([1, 0, 0], p, epsilon) == pytest.approx(np.log2((1 - epsilon**2) / 0.5))


def test_smooth_max_off_support():
    """
    The smoothing must remove the mass that `q` cannot produce.
    """
    assert smooth_max_divergence_pmf([0.5, 0.5], [1, 0], 0.8) == pytest.approx(np.log2(0.72))
    assert smooth_max_divergence_pmf([0.5, 0.5], [1, 0], 0.7) == np.inf
    assert smooth_max_divergence_pmf([0.5, 0.5], [0, 1], 1) == -np.inf


@pytest.mark.parametrize("epsilon", [1e-6, 0.05, 0.3, 0.7, 0.95])
def test_smooth_max_matches_bisection(epsilon):
    for p, q in _random_pairs(7, 100):
        expected = _smooth_max_bisection(p, q, epsilon)
        assert smooth_max_divergence_pmf(p, q, epsilon) == pytest.approx(expected, abs=1e-8)


def test_smooth_max_tiny_epsilon():
    """
    The divergence stays accurate when 1 - epsilon**2 rounds to 1.
    """
    p = np.array([0.28, 0.4, 0.09, 0.23])
    assert smooth_max_divergence_pmf(p, p, 1e-9) == pytest.approx(np.log2(1 - 1e-18), abs=1e-15)
    q = np.array([0.2, 0.3, 0.1, 0.4])
    assert smooth_max_divergence_pmf(p, q, 1e-9) == pytest.approx(np.log2(1.4), abs=1e-7)
    assert smooth_max_divergence_pmf(p, q, 1e-9) < np.log2(1.4)


def test_smooth_max_order_infinity():
    """
    At epsilon = 0 the smooth max-divergence is the Renyi divergence of order
    infinity.
    """
    d1 = Distribution(["00", "01", "11"], [1 / 2, 1 / 4, 1 / 4])
    d2 = Distribution(["00", "01", "10", "11"], [0.1, 0.2, 0.3, 0.4])
    assert smooth_max_divergence(d1, d2, 0) == pytest.approx(renyi_divergence(d1, d2, np.inf))
    assert smooth_max_divergence(d2, d1, 0) == renyi_divergence(d2, d1, np.inf) == np.inf


def test_smooth_max_hockey_stick_bound():
    """
    D_max^eps <= log2(gamma) once eps = sqrt(2 E - E**2) for E = E_gamma
    (Tomamichel, Lemma 6.21).
    """
    rng = np.random.default_rng(8)
    for p, q in _random_pairs(8, 150):
        gamma = rng.exponential(2)
        e = hockey_stick_divergence_pmf(p, q, gamma)
        if 0 < e < 1:
            assert smooth_max_divergence_pmf(p, q, np.sqrt(2 * e - e**2)) <= np.log2(gamma) + 1e-9


@pytest.mark.parametrize("alpha", [1.5, 2, 5])
def test_smooth_max_renyi_bound(alpha):
    """
    D_max^eps <= D_alpha + log2(1 / (1 - sqrt(1 - eps**2))) / (alpha - 1)
    (Tomamichel, Proposition 6.22).
    """
    rng = np.random.default_rng(9)
    for p, q in _random_pairs(9, 150):
        epsilon = rng.uniform(0.01, 0.99)
        bound = _renyi(p, q, alpha) - np.log2(1 - np.sqrt(1 - epsilon**2)) / (alpha - 1)
        assert smooth_max_divergence_pmf(p, q, epsilon) <= bound + 1e-9


def test_smooth_max_monotone():
    """
    The smooth max-divergence decreases as the smoothing grows, and processing
    both distributions by the same channel cannot increase it.
    """
    rng = np.random.default_rng(10)
    epsilons = [0, 0.01, 0.1, 0.3, 0.5, 0.8, 0.99, 1]
    for p, q in _random_pairs(10, 100):
        values = [smooth_max_divergence_pmf(p, q, eps) for eps in epsilons]
        assert all(a >= b - 1e-12 for a, b in zip(values, values[1:], strict=False))
        channel = _random_channel(rng, len(p), rng.integers(1, 6))
        for epsilon in [0, 0.2, 0.6]:
            processed = smooth_max_divergence_pmf(p @ channel, q @ channel, epsilon)
            assert processed <= smooth_max_divergence_pmf(p, q, epsilon) + 1e-9


def test_smooth_max_type_classes_and_aep():
    """
    The number of ones is a sufficient statistic, and the normalized divergence
    approaches the relative entropy.
    """
    n, p1, q1 = 8, 0.3, 0.6
    sequences = list(product([0, 1], repeat=n))
    pn = np.array([np.prod([p1 if x else 1 - p1 for x in s]) for s in sequences])
    qn = np.array([np.prod([q1 if x else 1 - q1 for x in s]) for s in sequences])
    k = np.arange(n + 1)
    for epsilon in [0.1, 0.5]:
        brute = smooth_max_divergence_pmf(pn, qn, epsilon)
        types = smooth_max_divergence_pmf(binom.pmf(k, n, p1), binom.pmf(k, n, q1), epsilon)
        assert types == pytest.approx(brute, abs=1e-10)
    kl = relative_entropy([1 - p1, p1], [1 - q1, q1])
    rates = []
    for n in [10, 100, 1000]:
        k = np.arange(n + 1)
        rates.append(smooth_max_divergence_pmf(binom.pmf(k, n, p1), binom.pmf(k, n, q1), 0.1) / n)
    assert rates[0] > rates[1] > rates[2] > kl
    assert rates[2] == pytest.approx(0.321650, abs=1e-6)


def test_smooth_max_distributions():
    d1 = Distribution(["00", "01", "11"], [1 / 2, 1 / 4, 1 / 4])
    d2 = Distribution(["00", "01", "10", "11"], [0.1, 0.2, 0.3, 0.4])
    assert smooth_max_divergence(d1, d2, 0.2, rvs=[0]) == pytest.approx(
        smooth_max_divergence_pmf([3 / 4, 1 / 4], [0.3, 0.7], 0.2)
    )
    assert smooth_max_divergence(d1, d2, 0.2) == pytest.approx(
        smooth_max_divergence_pmf([1 / 2, 1 / 4, 0, 1 / 4], [0.1, 0.2, 0.3, 0.4], 0.2)
    )


@pytest.mark.parametrize("epsilon", [-0.1, 1.1, np.nan])
def test_smooth_max_invalid_epsilon(epsilon):
    with pytest.raises(ditException, match="epsilon"):
        smooth_max_divergence_pmf([1 / 2, 1 / 2], [1 / 2, 1 / 2], epsilon)

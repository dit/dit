"""
Unit tests for dit.channelorder.erasure.
"""

import numpy as np
import pytest

from dit.channelorder.erasure import (
    doeblin_coefficient,
    erasure_threshold,
    kl_contraction_coefficient,
)
from dit.channelorder.orderings import is_less_noisy, is_more_capable, is_output_degraded
from dit.divergences.maximum_correlation import maximum_correlation_pmf
from dit.exceptions import ditException

ORDERS = ("degraded", "less noisy", "more capable")

# ── Helpers ────────────────────────────────────────────────────────────────


def bsc(p):
    return np.array([[1 - p, p], [p, 1 - p]])


def bec(eps):
    return np.array([[1 - eps, 0, eps], [0, 1 - eps, eps]])


def erasure(n, eps):
    """Erasure channel on *n* inputs; the last output is the erasure."""
    return np.hstack([(1 - eps) * np.eye(n), eps * np.ones((n, 1))])


def h(p):
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def z_channel():
    return np.array([[1.0, 0.0], [0.5, 0.5]])


def random_channel(n_in, n_out, seed):
    return np.random.default_rng(seed).dirichlet(np.ones(n_out), size=n_in)


# ── Doeblin coefficient ────────────────────────────────────────────────────


class TestDoeblinCoefficient:
    def test_bsc(self):
        assert doeblin_coefficient(bsc(0.11)) == pytest.approx(0.22)

    def test_bec(self):
        assert doeblin_coefficient(bec(0.3)) == pytest.approx(0.3)

    def test_extremes(self):
        assert doeblin_coefficient(np.eye(3)) == pytest.approx(0.0)
        assert doeblin_coefficient(np.full((3, 2), 0.5)) == pytest.approx(1.0)

    def test_degradation_threshold(self):
        # The erasure channel degrades to W exactly when eps <= tau(W).
        W = random_channel(3, 4, seed=3)
        tau = doeblin_coefficient(W)
        assert 0.05 < tau < 0.95
        assert is_output_degraded(erasure(3, tau - 0.01), W)
        assert not is_output_degraded(erasure(3, tau + 0.01), W)


# ── KL contraction coefficient ─────────────────────────────────────────────


class TestKLContractionCoefficient:
    def test_bsc(self):
        assert kl_contraction_coefficient(bsc(0.11)) == pytest.approx((1 - 2 * 0.11) ** 2)

    def test_bec(self):
        assert kl_contraction_coefficient(bec(0.3)) == pytest.approx(0.7)

    def test_z_channel(self):
        # The supremum, 1/2, is approached as the input concentrates on the
        # noiseless input, and is not attained.
        assert kl_contraction_coefficient(z_channel()) == pytest.approx(0.5)

    def test_extremes(self):
        assert kl_contraction_coefficient(np.eye(3)) == pytest.approx(1.0)
        assert kl_contraction_coefficient(np.full((3, 2), 0.5)) == pytest.approx(0.0)
        assert kl_contraction_coefficient(np.array([[0.2, 0.8]])) == 0.0

    def test_binary_inputs_exact(self):
        # For two inputs the coefficient is the largest squared maximal
        # correlation over input distributions.
        W = random_channel(2, 3, seed=5)
        grid = np.linspace(0.0005, 0.9995, 2000)
        best = max(maximum_correlation_pmf(np.array([b, 1 - b])[:, None] * W) ** 2 for b in grid)
        eta = kl_contraction_coefficient(W)
        assert best <= eta + 1e-9
        assert eta == pytest.approx(best, abs=1e-4)

    def test_dominates_every_input(self):
        W = random_channel(3, 3, seed=11)
        eta = kl_contraction_coefficient(W)
        rng = np.random.default_rng(0)
        for p in rng.dirichlet(np.ones(3), size=20):
            assert maximum_correlation_pmf(p[:, None] * W) ** 2 <= eta + 1e-9

    def test_dobrushin_bound(self):
        # Every contraction coefficient is at most Dobrushin's coefficient,
        # the largest total variation distance between two rows.
        W = random_channel(3, 3, seed=13)
        dobrushin = max(0.5 * np.abs(W[i] - W[j]).sum() for i in range(3) for j in range(3))
        assert kl_contraction_coefficient(W) <= dobrushin + 1e-9


# ── Erasure thresholds ─────────────────────────────────────────────────────


class TestErasureThreshold:
    def test_bsc(self):
        # Nair 2010, Claim 4: 2p, 4p(1-p) and h(p).
        p = 0.11
        thresholds = [erasure_threshold(bsc(p), order) for order in ORDERS]
        assert thresholds == pytest.approx([2 * p, 4 * p * (1 - p), h(p)], abs=1e-7)

    def test_bec(self):
        thresholds = [erasure_threshold(bec(0.3), order) for order in ORDERS]
        assert thresholds == pytest.approx([0.3, 0.3, 0.3], abs=1e-7)

    def test_z_channel(self):
        thresholds = [erasure_threshold(z_channel(), order) for order in ORDERS]
        assert thresholds == pytest.approx([0.5, 0.5, 0.5], abs=1e-7)

    def test_default_order(self):
        W = random_channel(3, 3, seed=1)
        assert erasure_threshold(W) == doeblin_coefficient(W)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_ordered(self, seed):
        W = random_channel(3, 3, seed=seed)
        degraded, less_noisy, more_capable = (erasure_threshold(W, order) for order in ORDERS)
        assert degraded <= less_noisy + 1e-9
        assert less_noisy <= more_capable + 1e-9

    def test_bsc_matches_order_checks(self):
        W = bsc(0.11)
        checks = (is_output_degraded, is_less_noisy, is_more_capable)
        for order, check in zip(ORDERS, checks, strict=True):
            eps = erasure_threshold(W, order)
            assert check(bec(eps - 0.01), W)
            assert not check(bec(eps + 0.01), W)

    def test_more_capable_matches_order_check(self):
        W = random_channel(3, 3, seed=7)
        eps = erasure_threshold(W, "more capable")
        assert is_more_capable(erasure(3, eps - 0.02), W)
        assert not is_more_capable(erasure(3, eps + 0.02), W)

    @pytest.mark.parametrize(("n_in", "seed"), [(3, 7), (4, 0), (4, 2)])
    def test_less_noisy_matches_order_check(self, n_in, seed):
        # Just above the threshold the divergence form of the order fails by only about 1e-4 bits.
        W = random_channel(n_in, 3, seed=seed)
        eps = erasure_threshold(W, "less noisy")
        assert is_less_noisy(erasure(n_in, eps - 0.002), W)
        assert not is_less_noisy(erasure(n_in, eps + 0.002), W)

    def test_invalid_order(self):
        with pytest.raises(ditException, match="order must be one of"):
            erasure_threshold(bsc(0.1), "noisier")

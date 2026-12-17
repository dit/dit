"""
Unit tests for dit.channelorder.deficiency.
"""

import numpy as np
import pytest

from dit.channelorder._utils import reverse_channels_from_joint
from dit.channelorder.deficiency import (
    _kl_divergence_vec,
    _optimize_over_stochastic,
    _output_garbling,
    _params_to_stochastic,
    le_cam_deficiency,
    le_cam_distance,
    output_kl_deficiency,
    shannon_deficiency,
    weighted_input_kl_deficiency,
    weighted_le_cam_deficiency,
    weighted_output_kl_deficiency,
    weighted_output_kl_deficiency_joint,
)
from dit.exceptions import ditException
from dit.multivariate import coinformation
from dit.pid.distributions import bivariates
from dit.pid.measures.iproj import projected_information

# ── Helpers ────────────────────────────────────────────────────────────────


def multistart(rows, cols, divergence):
    """
    The smallest divergence(lam) found by multistart L-BFGS over softmax-parametrized
    row-stochastic matrices lam of shape (rows, cols), the former solver.
    """
    return _optimize_over_stochastic(lambda x: divergence(_params_to_stochastic(x, rows, cols)), rows, cols)


def bsc(p):
    return np.array([[1 - p, p], [p, 1 - p]])


def bec(eps):
    return np.array([[1 - eps, 0, eps], [0, 1 - eps, eps]])


def identity(n):
    return np.eye(n)


def constant(n_in, n_out):
    return np.ones((n_in, n_out)) / n_out


# ── Le Cam deficiency ──────────────────────────────────────────────────────


class TestLeCamDeficiency:
    def test_pairwise_equivalence_does_not_imply_global_equivalence(self):
        """Bertschinger and Rauh, Example 18 (arXiv:1401.3146), up to output order."""
        reveal = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]) / 2
        exclude = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
        for pair in ([0, 1], [0, 2], [1, 2]):
            assert le_cam_deficiency(reveal[pair], exclude[pair]) == pytest.approx(0, abs=1e-7)
            assert le_cam_deficiency(exclude[pair], reveal[pair]) == pytest.approx(0, abs=1e-7)
        assert le_cam_deficiency(reveal, exclude) == pytest.approx(1 / 6, abs=1e-7)
        assert le_cam_deficiency(exclude, reveal) == pytest.approx(1 / 4, abs=1e-7)
        assert le_cam_distance(reveal, exclude) == pytest.approx(1 / 4, abs=1e-7)

    def test_zero_when_degraded(self):
        # Identity >= BSC, so delta(identity, bsc) = 0
        d = le_cam_deficiency(identity(2), bsc(0.3))
        assert d == pytest.approx(0.0, abs=1e-7)

    def test_positive_when_not_degraded(self):
        d = le_cam_deficiency(bsc(0.3), identity(2))
        assert d > 0

    def test_nonneg(self):
        d = le_cam_deficiency(bsc(0.2), bsc(0.3))
        assert d >= -1e-10

    def test_self_zero(self):
        d = le_cam_deficiency(bsc(0.2), bsc(0.2))
        assert d == pytest.approx(0.0, abs=1e-7)

    def test_constant_channel(self):
        d = le_cam_deficiency(bsc(0.3), constant(2, 2))
        assert d == pytest.approx(0.0, abs=1e-7)


class TestShannonDeficiency:
    def test_zero_for_relabelings(self):
        W = np.random.default_rng(0).dirichlet(np.ones(3), size=3)
        assert shannon_deficiency(W, W) == pytest.approx(0.0, abs=1e-7)
        assert shannon_deficiency(W, W[[2, 0, 1]][:, [1, 2, 0]]) == pytest.approx(0.0, abs=1e-7)

    def test_z_channel_swap(self):
        # Swapping the inputs of a Z channel is a Shannon equivalence, but
        # not a Blackwell one.
        z = np.array([[1.0, 0.0], [0.5, 0.5]])
        assert shannon_deficiency(z, z[::-1]) == pytest.approx(0.0, abs=1e-7)
        assert le_cam_deficiency(z, z[::-1]) == pytest.approx(1 / 6, abs=1e-7)

    def test_bec_bsc(self):
        # Any binary-input channel included in a BEC is degraded from it, so
        # the two deficiencies agree: max(0, eps/2 - p).
        assert shannon_deficiency(bec(0.3), bsc(0.11)) == pytest.approx(0.04, abs=1e-7)
        assert le_cam_deficiency(bec(0.3), bsc(0.11)) == pytest.approx(0.04, abs=1e-7)

    def test_constant_first_channel(self):
        # Raginsky 2011: for a constant first channel the Shannon and Le Cam
        # deficiencies agree, inf_Q max_x TV(Q, kappa_x) (1 - 1/n here).
        assert shannon_deficiency(constant(2, 2), identity(2)) == pytest.approx(0.5, abs=1e-7)
        assert le_cam_deficiency(constant(2, 2), identity(2)) == pytest.approx(0.5, abs=1e-7)
        assert shannon_deficiency(constant(2, 2), identity(3)) == pytest.approx(2 / 3, abs=1e-7)

    def test_different_alphabets_included(self):
        assert shannon_deficiency(bsc(0.2), constant(3, 2)) == pytest.approx(0.0, abs=1e-7)
        assert shannon_deficiency(identity(3), bsc(0.2)) == pytest.approx(0.0, abs=1e-7)

    @pytest.mark.parametrize("seed", range(4))
    def test_at_most_le_cam(self, seed):
        rng = np.random.default_rng(seed)
        mu = rng.dirichlet(np.ones(3), size=3)
        kappa = rng.dirichlet(np.ones(2), size=3)
        assert shannon_deficiency(mu, kappa) <= le_cam_deficiency(mu, kappa) + 1e-7

    def test_max_vars(self):
        rng = np.random.default_rng(0)
        mu = rng.dirichlet(np.ones(5), size=5)
        kappa = rng.dirichlet(np.ones(5), size=5)
        with pytest.raises(ditException, match="max_vars"):
            shannon_deficiency(mu, kappa)


class TestLeCamDistance:
    def test_symmetric(self):
        d1 = le_cam_distance(bsc(0.1), bsc(0.3))
        d2 = le_cam_distance(bsc(0.3), bsc(0.1))
        assert d1 == pytest.approx(d2, abs=1e-7)

    def test_zero_self(self):
        assert le_cam_distance(bsc(0.2), bsc(0.2)) == pytest.approx(0.0, abs=1e-7)

    def test_positive_for_different(self):
        assert le_cam_distance(bsc(0.1), bsc(0.4)) > 0


# ── Weighted Le Cam deficiency ─────────────────────────────────────────────


class TestWeightedLeCamDeficiency:
    def test_zero_when_degraded(self):
        pi = np.array([0.5, 0.5])
        d = weighted_le_cam_deficiency(identity(2), bsc(0.3), pi)
        assert d == pytest.approx(0.0, abs=1e-7)

    def test_nonneg(self):
        pi = np.array([0.3, 0.7])
        d = weighted_le_cam_deficiency(bsc(0.2), bsc(0.4), pi)
        assert d >= -1e-10


# ── Output KL deficiency ──────────────────────────────────────────────────


class TestOutputKLDeficiency:
    def test_zero_when_degraded(self):
        d = output_kl_deficiency(identity(2), bsc(0.3))
        assert d == pytest.approx(0.0, abs=1e-5)

    def test_positive_when_not_degraded(self):
        d = output_kl_deficiency(bsc(0.4), identity(2))
        assert d > 0

    def test_nonneg(self):
        d = output_kl_deficiency(bsc(0.1), bsc(0.3))
        assert d >= -1e-10


# ── Weighted output KL deficiency ─────────────────────────────────────────


class TestWeightedOutputKLDeficiency:
    def test_zero_when_degraded(self):
        pi = np.array([0.5, 0.5])
        d = weighted_output_kl_deficiency(identity(2), bsc(0.3), pi)
        assert d == pytest.approx(0.0, abs=1e-10)

    @pytest.mark.parametrize("seed", range(5))
    def test_zero_for_garblings(self, seed):
        # kappa is mu followed by a garbling, with a deterministic row so that the minimum
        # lies on the boundary, where the former multistart left residuals near 1e-5
        rng = np.random.default_rng(seed)
        mu = rng.dirichlet(np.ones(3), size=3)
        garbling = rng.dirichlet(np.ones(2), size=3)
        garbling[0] = [1.0, 0.0]
        pi = rng.dirichlet(np.ones(3))
        assert weighted_output_kl_deficiency(mu, mu @ garbling, pi) == pytest.approx(0.0, abs=1e-10)

    @pytest.mark.parametrize("seed", range(5))
    def test_certified_minimum(self, seed):
        # the Frank-Wolfe bound certifies the minimum, and the former multistart never beats it
        rng = np.random.default_rng(seed)
        mu = rng.dirichlet(np.ones(3) * 0.5, size=3)
        kappa = rng.dirichlet(np.ones(4) * 0.5, size=3)
        pi = rng.dirichlet(np.ones(3))
        _, gap = _output_garbling(mu, pi[:, None] * kappa)
        assert gap <= 1e-12

        def divergence(lam):
            return sum(pi[s] * _kl_divergence_vec(kappa[s], mu[s] @ lam) for s in range(3))

        assert weighted_output_kl_deficiency(mu, kappa, pi) <= multistart(3, 4, divergence) + 1e-12

    def test_nonneg(self):
        pi = np.array([0.4, 0.6])
        d = weighted_output_kl_deficiency(bsc(0.1), bsc(0.3), pi)
        assert d >= -1e-10

    def test_pinsker_bound(self):
        """Eq. 25: weighted_le_cam <= sqrt(ln2/2 * weighted_output_kl)."""
        mu = bsc(0.2)
        kappa = bsc(0.4)
        pi = np.array([0.5, 0.5])
        tv = weighted_le_cam_deficiency(mu, kappa, pi)
        kl = weighted_output_kl_deficiency(mu, kappa, pi)
        assert tv <= np.sqrt(np.log(2) / 2 * kl) + 1e-5

    def test_zero_weight_input_ignored(self):
        # An input with zero weight is skipped, so the result matches the
        # deficiency computed over the supported inputs only.
        mu = bsc(0.1)
        kappa = bsc(0.3)
        d = weighted_output_kl_deficiency(mu, kappa, np.array([1.0, 0.0]))
        assert d >= -1e-10


# ── Weighted input KL deficiency ──────────────────────────────────────────


class TestWeightedInputKLDeficiency:
    def test_nonneg(self):
        mu_bar = np.array([[0.7, 0.3], [0.2, 0.8]])
        kappa_bar = np.array([[0.6, 0.4], [0.4, 0.6]])
        pi_y = np.array([0.5, 0.5])
        d = weighted_input_kl_deficiency(mu_bar, kappa_bar, pi_y)
        assert d >= -1e-10

    def test_zero_when_input_degraded(self):
        # kappa_bar rows in convex hull of mu_bar rows
        mu_bar = np.array([[1.0, 0.0], [0.0, 1.0]])
        lam = np.array([[0.6, 0.4], [0.3, 0.7]])
        kappa_bar = lam @ mu_bar
        pi_y = np.array([0.5, 0.5])
        d = weighted_input_kl_deficiency(mu_bar, kappa_bar, pi_y)
        assert d == pytest.approx(0.0, abs=1e-10)

    @pytest.mark.parametrize("seed", range(5))
    def test_never_above_multistart(self, seed):
        # the minimum separates into one reverse I-projection per output
        rng = np.random.default_rng(seed)
        mu_bar = rng.dirichlet(np.ones(3) * 0.5, size=3)
        kappa_bar = rng.dirichlet(np.ones(3) * 0.5, size=2)
        pi_y = rng.dirichlet(np.ones(2))

        def divergence(lam):
            return sum(pi_y[y] * _kl_divergence_vec(kappa_bar[y], lam[y] @ mu_bar) for y in range(2))

        assert weighted_input_kl_deficiency(mu_bar, kappa_bar, pi_y) <= multistart(2, 3, divergence) + 1e-12

    def test_infinite_outside_support(self):
        # no mixture of the rows of mu_bar reaches the second input
        d = weighted_input_kl_deficiency(np.array([[1.0, 0.0]]), np.array([[0.5, 0.5]]), np.array([1.0]))
        assert d == np.inf

    def test_zero_weight_output_ignored(self):
        # An output with zero weight is skipped during the inner sum.
        mu_bar = np.array([[0.7, 0.3], [0.2, 0.8]])
        kappa_bar = np.array([[0.6, 0.4], [0.4, 0.6]])
        d = weighted_input_kl_deficiency(mu_bar, kappa_bar, np.array([1.0, 0.0]))
        assert d >= -1e-10

    @pytest.mark.parametrize("name", sorted(bivariates))
    def test_projected_information(self, name):
        # Proposition 8 of Banerjee (2025): the projected information of Harder et al. is
        # I(T : X0) less the weighted input deficiency of X0 with respect to X1
        dist = bivariates[name]
        for x0, x1 in [(0, 1), (1, 0)]:
            kappa_bar, mu_bar, pi, _ = reverse_channels_from_joint(dist, [2], [x0], [x1])
            expected = coinformation(dist, [[x0], [2]]) - weighted_input_kl_deficiency(mu_bar, kappa_bar, pi)
            assert projected_information(dist, [x0], [x1], [2]) == pytest.approx(expected, abs=1e-10)


# ── Joint distribution convenience ────────────────────────────────────────


class TestJointConvenience:
    def test_weighted_output_kl_joint(self):
        from dit import Distribution

        # Build a simple joint where S-Z-Y is a Markov chain
        ps = np.array([0.5, 0.5])
        pz_given_s = np.array([[0.9, 0.1], [0.1, 0.9]])
        py_given_z = np.array([[0.8, 0.2], [0.2, 0.8]])

        outcomes = []
        pmf = []
        for s in range(2):
            for z in range(2):
                for y in range(2):
                    p = ps[s] * pz_given_s[s, z] * py_given_z[z, y]
                    outcomes.append((s, z, y))
                    pmf.append(p)

        d = Distribution(outcomes, pmf, rv_names=["S", "Z", "Y"])
        val = weighted_output_kl_deficiency_joint(d, ["S"], ["Y"], ["Z"])
        assert val == pytest.approx(0.0, abs=1e-10)

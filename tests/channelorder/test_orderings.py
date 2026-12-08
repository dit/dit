"""
Unit tests for dit.channelorder.orderings, and for the search of dit.channelorder._order_search
that it uses.

Uses concrete channel examples from [Banerjee 2025] and standard
information-theoretic constructions.
"""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from dit.channelorder._order_search import MAX_ROWS, _channel_values, _simplex_points, largest_violation
from dit.channelorder.orderings import (
    _is_c_symmetric,
    blackwell_order_joint,
    is_essentially_less_noisy,
    is_essentially_more_capable,
    is_input_degraded,
    is_less_noisy,
    is_more_capable,
    is_output_degraded,
    is_shannon_included,
    less_noisy_gap,
    more_capable_gap,
)
from dit.exceptions import ditException

# ── Helper channel constructors ────────────────────────────────────────────


def bsc(p):
    """Binary symmetric channel with crossover probability *p*."""
    return np.array([[1 - p, p], [p, 1 - p]])


def bec(eps):
    """Binary erasure channel with erasure probability *eps*.  Output alphabet {0, 1, e}."""
    return np.array([[1 - eps, 0, eps], [0, 1 - eps, eps]])


def identity(n):
    """Noiseless identity channel on *n* symbols."""
    return np.eye(n)


def constant(n_in, n_out):
    """Constant channel: every input maps to a uniform output."""
    return np.ones((n_in, n_out)) / n_out


def erasure(n, eps):
    """Erasure channel on *n* inputs; the last output is the erasure."""
    return np.hstack([(1 - eps) * np.eye(n), eps * np.ones((n, 1))])


# ── Blackwell (output-degraded) order ──────────────────────────────────────


class TestOutputDegraded:
    def test_identity_dominates_bsc(self):
        assert is_output_degraded(identity(2), bsc(0.3))

    def test_identity_dominates_bec(self):
        assert is_output_degraded(identity(2), bec(0.4))

    def test_constant_dominated_by_anything(self):
        assert is_output_degraded(bsc(0.3), constant(2, 2))

    def test_constant_does_not_dominate_bsc(self):
        assert not is_output_degraded(constant(2, 2), bsc(0.3))

    def test_self_degraded(self):
        ch = bsc(0.2)
        assert is_output_degraded(ch, ch)

    def test_bsc_composition(self):
        # BSC(p1) o BSC(p2) = BSC(p1+p2-2*p1*p2)
        # So BSC(0.1) >= BSC(0.1+0.2-2*0.1*0.2) = BSC(0.26)
        assert is_output_degraded(bsc(0.1), bsc(0.26))

    def test_bsc_not_degraded_to_less_noisy(self):
        # BSC(0.3) does not output-degrade to BSC(0.1)
        assert not is_output_degraded(bsc(0.3), bsc(0.1))

    def test_bec_hierarchy(self):
        # BEC(eps1) >= BEC(eps2) iff eps1 <= eps2
        assert is_output_degraded(bec(0.2), bec(0.5))
        assert not is_output_degraded(bec(0.5), bec(0.2))

    def test_alias(self):
        from dit.channelorder.orderings import is_blackwell_sufficient

        assert is_blackwell_sufficient is is_output_degraded


# ── Input-degraded order ───────────────────────────────────────────────────


class TestInputDegraded:
    def test_trivial(self):
        # If kappa_bar has rows that are rows of mu_bar, it's input-degraded
        mu_bar = np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]])
        kappa_bar = np.array([[0.5, 0.5]])  # row of mu_bar
        assert is_input_degraded(mu_bar, kappa_bar)

    def test_convex_hull(self):
        mu_bar = np.array([[1.0, 0.0], [0.0, 1.0]])
        # Any distribution on {0,1} is in conv of rows of mu_bar
        kappa_bar = np.array([[0.6, 0.4], [0.3, 0.7]])
        assert is_input_degraded(mu_bar, kappa_bar)

    def test_outside_hull(self):
        mu_bar = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1]])
        kappa_bar = np.array([[0.1, 0.1, 0.8]])
        assert not is_input_degraded(mu_bar, kappa_bar)

    def test_mismatched_output_alphabet_raises(self):
        mu_bar = np.array([[0.8, 0.2], [0.3, 0.7]])  # output alphabet size 2
        kappa_bar = np.array([[0.5, 0.3, 0.2]])  # output alphabet size 3
        with pytest.raises(ValueError, match="output alphabet"):
            is_input_degraded(mu_bar, kappa_bar)


# ── BSC/BEC broadcast channel (Example 2 from paper) ──────────────────────


class TestBscBecHierarchy:
    """
    Example 2: broadcast channel with BSC(p) and BEC(eps).
    For p=0.1:
      - eps <= 2p=0.2: Y is output-degraded from Z
      - 2p < eps <= 4p(1-p)=0.36: Z less noisy than Y, not output-degraded
      - 4p(1-p) < eps <= h(p)≈0.469: Z more capable than Y, not less noisy
      - h(p) < eps: none of the orderings hold
    """

    p = 0.1

    def test_regime_1_output_degraded(self):
        eps = 0.15  # < 2*0.1 = 0.2
        assert is_output_degraded(bec(eps), bsc(self.p))

    def test_regime_2_less_noisy_not_output_degraded(self):
        eps = 0.3  # 0.2 < 0.3 < 0.36
        assert not is_output_degraded(bec(eps), bsc(self.p))
        assert is_less_noisy(bec(eps), bsc(self.p))

    def test_regime_3_more_capable_not_less_noisy(self):
        eps = 0.4  # 0.36 < 0.4 < 0.469
        assert not is_less_noisy(bec(eps), bsc(self.p))
        assert is_more_capable(bec(eps), bsc(self.p))

    def test_regime_4_nothing(self):
        eps = 0.9  # > h(0.1) ≈ 0.469
        assert not is_more_capable(bec(eps), bsc(self.p))


# ── More capable order ─────────────────────────────────────────────────────


class TestMoreCapable:
    def test_identity_more_capable(self):
        assert is_more_capable(identity(2), bsc(0.3))

    def test_noisier_not_more_capable(self):
        assert not is_more_capable(bsc(0.4), bsc(0.1))

    def test_small_gap_at_tied_inputs(self):
        """
        mu cannot tell inputs 0 and 1 apart and kappa can, so mu is not more capable; the gap is
        small (about 6e-5 bits). Earlier versions of dit, which searched from random starts only,
        answered that mu is more capable.
        """
        mu = np.array([[0.95, 0.05], [0.95, 0.05], [0.89, 0.11], [0.22, 0.78]])
        kappa = np.array([[0.257, 0.743], [0.249, 0.751], [0.264, 0.736], [0.431, 0.569]])
        assert more_capable_gap(mu, kappa)[0] > 3e-5
        assert not is_more_capable(mu, kappa)


# ── Less noisy order ──────────────────────────────────────────────────────


def broad_violation():
    """
    A more capable pair for which I(S;Y) - I(S;Z) curves down almost
    everywhere; the best binary U gains about 0.0082 nats, and the
    divergence form of the order checked by less_noisy_gap is violated by
    about 0.051 bits.
    """
    mu = np.array(
        [
            [0.470, 0.086, 0.171, 0.273],
            [0.003, 0.251, 0.127, 0.619],
            [0.094, 0.465, 0.129, 0.312],
            [0.246, 0.006, 0.093, 0.655],
        ]
    )
    kappa = np.array([[0.215, 0.126, 0.659], [0.246, 0.288, 0.466], [0.296, 0.456, 0.248], [0.238, 0.188, 0.574]])
    return mu, kappa


class TestLessNoisy:
    def test_identity_less_noisy(self):
        assert is_less_noisy(identity(2), bsc(0.3))

    def test_output_degraded_implies_less_noisy(self):
        # BSC(0.1) >= BSC(0.26) in Blackwell, so also less noisy
        assert is_less_noisy(bsc(0.1), bsc(0.26))

    def test_failure_near_a_vertex(self):
        # Input 2 never produces outputs 0 and 2, which input 3 produces with
        # probability 0.597.  The less noisy threshold of the erasure channel,
        # 1 - 0.597 = 0.403, is approached as P(S) concentrates on input 2,
        # so just above it every violation lies near that vertex.
        W = np.array(
            [
                [0.146, 0.036, 0.067, 0.751],
                [0.397, 0.380, 0.163, 0.060],
                [0.0, 0.405, 0.0, 0.595],
                [0.007, 0.155, 0.590, 0.248],
            ]
        )
        assert is_less_noisy(erasure(4, 0.393), W)
        assert not is_less_noisy(erasure(4, 0.413), W)

    def test_failure_across_the_simplex(self):
        mu, kappa = broad_violation()
        assert is_more_capable(mu, kappa)
        assert not is_less_noisy(mu, kappa)

    def test_tolerance(self):
        """atol bounds the violation found by less_noisy_gap, about 0.051 bits here."""
        mu, kappa = broad_violation()
        assert not is_less_noisy(mu, kappa, atol=0.04)
        assert is_less_noisy(mu, kappa, atol=0.06)

    def test_single_input(self):
        assert is_less_noisy(np.array([[0.3, 0.7]]), np.array([[0.5, 0.5]]))

    def test_identical_channels(self):
        ch = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.3, 0.3, 0.4]])
        assert is_less_noisy(ch, ch)

    def test_unused_output(self):
        padded = np.hstack([bsc(0.1), np.zeros((2, 1))])
        assert is_less_noisy(padded, bsc(0.2))
        assert not is_less_noisy(bsc(0.2), padded)

    def test_more_capable_but_not_less_noisy_small_gap(self):
        """
        mu is more capable than kappa but not less noisy, by a small gap (about 3e-5 bits). Earlier
        versions of dit, which looked for a binary U along directions of negative curvature, answered
        that mu is less noisy.
        """
        mu = np.array([[0.02, 0.57, 0.41], [0.17, 0.77, 0.06], [0.33, 0.65, 0.02]])
        kappa = np.array([[0.534, 0.37, 0.096], [0.498, 0.43, 0.072], [0.491, 0.345, 0.164]])
        assert is_more_capable(mu, kappa)
        assert less_noisy_gap(mu, kappa)[0] > 1.5e-5
        assert not is_less_noisy(mu, kappa)

    def test_degraded_within_tolerance(self):
        """
        kappa is output-degraded from mu up to an entry of 1e-12 where kappa has an exact 0. The
        less-noisy order then fails without bound as b approaches the face b_2 = 0 (D(a kappa || b
        kappa) diverges while D(a mu || b mu) stays finite); less_noisy_gap, whose b is mixed with
        the uniform distribution by 1e-10, reports about 0.02 bits. is_less_noisy accepts the pair
        through is_output_degraded, as degradation implies the order. (Found by test_properties.py.)
        """
        mu = np.array([[1.0, 1e-12, 2.04285479e-190], [2.04285479e-190, 2.04285479e-190, 1.0], [1 / 3, 1 / 3, 1 / 3]])
        kappa = np.array([[0.0, 0.5, 0.5], [0.0, 0.5, 0.5], [1 / 3, 1 / 3, 1 / 3]])
        assert is_output_degraded(mu, kappa)
        assert less_noisy_gap(mu, kappa)[0] > 0.01
        assert is_less_noisy(mu, kappa)
        assert is_more_capable(mu, kappa)


# ── Essentially less noisy and essentially more capable orders ────────────


def h(p):
    """Binary entropy in bits."""
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def nair_example():
    """
    Claim 2(vi) of Nair 2010: four inputs; the first channel is clean on
    inputs {0, 1} and useless on {2, 3}, the second is BSC(0.1) on {0, 1} and
    BSC(0.4) on {2, 3}.  The uniform distribution on {0, 1} is a sufficient
    class.
    """
    y1 = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.5]])
    y2 = np.array([[0.9, 0.1], [0.1, 0.9], [0.6, 0.4], [0.4, 0.6]])
    return y1, y2, [[0.5, 0.5, 0.0, 0.0]]


def biso_mixture(a=0.4, p1=0.05, p2=0.3):
    """Binary-input output-symmetric channel: BSC(p1) w.p. a, else BSC(p2), with the component revealed."""
    return np.array(
        [
            [a * (1 - p1), a * p1, (1 - a) * (1 - p2), (1 - a) * p2],
            [a * p1, a * (1 - p1), (1 - a) * p2, (1 - a) * (1 - p2)],
        ]
    )


class TestCSymmetric:
    def test_symmetric_channels(self):
        assert _is_c_symmetric(bsc(0.2))
        assert _is_c_symmetric(bec(0.3))
        assert _is_c_symmetric(biso_mixture())
        assert _is_c_symmetric(0.8 * np.eye(3) + 0.1 * (1 - np.eye(3)))

    def test_asymmetric_channels(self):
        assert not _is_c_symmetric(np.array([[1.0, 0.0], [0.5, 0.5]]))
        assert not _is_c_symmetric(nair_example()[0])


class TestEssentiallyLessNoisy:
    def test_bsc_bec(self):
        # Claim 4 in Nair 2010: BSC(p) is essentially less noisy than BEC(e)
        # iff e >= h(p); h(0.11) is about 0.4999.
        assert is_essentially_less_noisy(bsc(0.11), bec(0.6))
        assert not is_essentially_less_noisy(bsc(0.11), bec(0.45))

    def test_less_noisy_implies_essentially_less_noisy(self):
        # 2p < 0.3 <= 4p(1 - p): BEC(0.3) is less noisy than BSC(0.11).
        assert is_less_noisy(bec(0.3), bsc(0.11))
        assert is_essentially_less_noisy(bec(0.3), bsc(0.11))

    def test_more_capable_does_not_imply(self):
        # Claim 2(v) in Nair 2010.
        assert is_more_capable(bec(0.5), bsc(0.1101))
        assert not is_essentially_less_noisy(bec(0.5), bsc(0.1101))

    def test_does_not_imply_more_capable(self):
        # Claim 2(iii) in Nair 2010.
        assert is_essentially_less_noisy(bsc(0.11), bec(0.6))
        assert not is_more_capable(bsc(0.11), bec(0.6))

    def test_equal_capacity_biso(self):
        # Geng et al. 2013: with a common capacity, BEC >=mc F >=mc BSC, and
        # mu >=mc kappa iff kappa is essentially less noisy than mu.
        mix = biso_mixture()
        capacity = 0.4 * (1 - h(0.05)) + 0.6 * (1 - h(0.3))
        p = brentq(lambda q: 1 - h(q) - capacity, 1e-9, 0.5, xtol=1e-15)
        sym, era = bsc(p), bec(1 - capacity)
        assert is_more_capable(era, mix)
        assert is_more_capable(mix, sym)
        assert is_essentially_less_noisy(sym, mix)
        assert is_essentially_less_noisy(mix, era)
        assert not is_essentially_less_noisy(era, mix)
        assert not is_essentially_less_noisy(mix, sym)

    def test_explicit_class(self):
        y1, y2, cls = nair_example()
        assert is_essentially_less_noisy(y1, y2, sufficient_class=cls)
        assert not is_essentially_less_noisy(y1, y2, sufficient_class=[[0, 0, 0.5, 0.5]])

    def test_point_mass_class(self):
        assert is_essentially_less_noisy(bsc(0.4), bsc(0.1), sufficient_class=[1.0, 0.0])

    def test_requires_class_without_c_symmetry(self):
        y1, y2, _ = nair_example()
        with pytest.raises(ditException, match="sufficient class"):
            is_essentially_less_noisy(y1, y2)

    @pytest.mark.parametrize(
        "cls", [[[0.5, 0.6]], [[1.5, -0.5]], [[0.5, 0.25, 0.25]], [[np.nan, 1.0]], np.empty((0, 2))]
    )
    def test_invalid_class(self, cls):
        with pytest.raises(ditException, match="sufficient_class"):
            is_essentially_less_noisy(bsc(0.1), bsc(0.2), sufficient_class=cls)

    def test_mismatched_inputs(self):
        with pytest.raises(ditException, match="input alphabet"):
            is_essentially_less_noisy(bsc(0.1), np.full((3, 2), 0.5), sufficient_class=[[0.5, 0.5]])


class TestEssentiallyMoreCapable:
    def test_bsc_bec(self):
        # For binary inputs essentially more capable is more capable.
        assert is_essentially_more_capable(bec(0.45), bsc(0.11))
        assert not is_essentially_more_capable(bec(0.55), bsc(0.11))

    def test_more_capable_without_essentially_less_noisy(self):
        # Claim 2(v) in Nair 2010.
        assert is_essentially_more_capable(bec(0.5), bsc(0.1101))

    def test_essentially_less_noisy_does_not_imply(self):
        # Claim 2(iv) in Nair 2010.
        assert not is_essentially_more_capable(bsc(0.11), bec(0.6))

    def test_does_not_imply_more_capable(self):
        # Claim 2(vi) in Nair 2010.
        y1, y2, cls = nair_example()
        assert is_essentially_more_capable(y1, y2, sufficient_class=cls)
        assert not is_more_capable(y1, y2)
        assert not is_essentially_more_capable(y1, y2, sufficient_class=np.full((1, 4), 0.25))

    def test_requires_class_without_c_symmetry(self):
        y1, y2, _ = nair_example()
        with pytest.raises(ditException, match="sufficient class"):
            is_essentially_more_capable(y1, y2)


# ── Gaps: the largest violation found, and where ──────────────────────────


def _mi(pi, K):
    """I(S; output) in bits for the channel K and the input distribution pi."""
    J = pi[:, None] * K
    out = J.sum(axis=0)
    m = J > 0
    return float((J[m] * np.log2(J[m] / (pi[:, None] * out[None, :])[m])).sum())


def _kl(p, q):
    m = p > 0
    return float((p[m] * np.log2(p[m] / q[m])).sum())


class TestGaps:
    def test_more_capable_gap_at_its_witness(self):
        """The gap is I(S;Y) - I(S;Z) at the input distribution returned."""
        mu, kappa = bsc(0.4), bsc(0.1)
        gap, pi = more_capable_gap(mu, kappa)
        assert gap > 0.4
        assert gap == pytest.approx(_mi(pi, kappa) - _mi(pi, mu), abs=1e-12)

    def test_less_noisy_gap_at_its_witness(self):
        """The gap is D(a kappa || b kappa) - D(a mu || b mu) at the pair returned."""
        mu, kappa = bec(0.4), bsc(0.1)  # more capable, not less noisy (regime 3 above)
        gap, (a, b) = less_noisy_gap(mu, kappa)
        assert gap > 0
        assert gap == pytest.approx(_kl(a @ kappa, b @ kappa) - _kl(a @ mu, b @ mu), abs=1e-12)

    def test_no_gap_for_degraded_pairs(self):
        """When kappa is a degradation of mu, both orders hold: no positive gap is found."""
        rng = np.random.default_rng(0)
        for _ in range(3):
            mu = rng.dirichlet(np.ones(3), size=3)
            kappa = mu @ rng.dirichlet(np.ones(2), size=3)
            assert more_capable_gap(mu, kappa)[0] <= 1e-12
            assert less_noisy_gap(mu, kappa)[0] <= 1e-12

    def test_single_input(self):
        """With a single input no channel conveys information: both orders hold, with no violation."""
        mu, kappa = np.array([[0.3, 0.7]]), np.array([[1.0]])
        assert more_capable_gap(mu, kappa)[0] == 0.0
        assert less_noisy_gap(mu, kappa)[0] == 0.0

    def test_invalid_arguments(self):
        """Channels with different inputs, and an unknown order, are refused."""
        for mu, kappa in ((np.eye(2), np.eye(3)), (np.eye(3), np.eye(2))):
            for check in (is_more_capable, is_less_noisy, more_capable_gap, less_noisy_gap):
                with pytest.raises(ValueError, match="same inputs"):
                    check(mu, kappa)
        with pytest.raises(ValueError, match="order"):
            largest_violation(np.eye(2), np.eye(2), "degraded")

    def test_grids_capped(self):
        """A grid that would exceed MAX_ROWS rows is made coarser."""
        points = _simplex_points(30, 6)
        assert len(points) == math.comb(4 + 29, 29) <= MAX_ROWS < math.comb(5 + 29, 29)
        assert np.allclose(points.sum(axis=1), 1)

    def test_untested_size_warns(self):
        """Channels with more than four inputs give a warning, which points at the caller."""
        rng = np.random.default_rng(0)
        mu = rng.dirichlet(np.ones(3), size=5)
        with pytest.warns(UserWarning, match="tested on channels with at most 4") as record:
            gap, _ = more_capable_gap(mu, mu @ rng.dirichlet(np.ones(2), size=3))
        assert [w.filename for w in record if "at most 4" in str(w.message)] == [__file__]
        assert gap <= 1e-6  # the second channel is a degradation of the first

    def test_channel_values_tiny_priors(self):
        """The information is finite and correct for priors with entries as small as 1e-300."""
        rng = np.random.default_rng(2)
        K = rng.dirichlet(np.ones(4), size=3)
        K[0, 1] = 0
        K /= K.sum(axis=1, keepdims=True)
        P = rng.dirichlet(np.ones(3), 50)
        P[:10, 0] = 1e-300
        P /= P.sum(axis=1, keepdims=True)
        vals = _channel_values("mc", P, K)
        assert np.isfinite(vals).all()
        assert np.allclose(vals, [_mi(p, K) for p in P], atol=1e-12)


# ── Shannon inclusion ─────────────────────────────────────────────────────


class TestShannonInclusion:
    def test_output_degraded_implies_shannon(self):
        # Blackwell => Shannon when same input alphabet
        assert is_shannon_included(identity(2), bsc(0.3))

    def test_self_inclusion(self):
        ch = bsc(0.2)
        assert is_shannon_included(ch, ch)

    def test_different_alphabets_included(self):
        # Different input alphabets (3 vs 2) rule out the Blackwell fast path.
        # A constant channel is producible from any channel by post-processing
        # to a fixed output distribution, so it is Shannon-included.
        assert is_shannon_included(bsc(0.2), constant(3, 2))

    def test_different_alphabets_not_included(self):
        # A constant (output-independent) channel cannot reproduce the
        # noiseless identity, so inclusion fails.
        assert not is_shannon_included(constant(2, 2), identity(3), niter=5)

    def test_z_channel_swap(self):
        # Swapping the inputs of a Z channel is a Shannon equivalence, but
        # not a Blackwell one.
        z = np.array([[1.0, 0.0], [0.5, 0.5]])
        assert not is_output_degraded(z, z[::-1])
        assert is_shannon_included(z, z[::-1])

    def test_exact_near_bsc_bec_threshold(self):
        # A binary-input channel included in a BEC is degraded from it, so
        # BEC(eps) includes BSC(p) iff eps <= 2p; the exact check settles
        # both sides of the threshold.
        assert is_shannon_included(bec(0.21), bsc(0.11))
        assert not is_shannon_included(bec(0.23), bsc(0.11))

    def test_heuristic_fallback(self):
        # max_vars=0 forces the heuristic search used for large alphabets.
        assert is_shannon_included(bsc(0.2), constant(3, 2), max_vars=0)


# ── Joint distribution convenience ─────────────────────────────────────────


class TestBlackwellJoint:
    def test_markov_chain(self):
        from dit import Distribution

        # S-Z-Y Markov chain: Z is more informative about S than Y
        d = Distribution(
            [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)],
            [0.25, 0.15, 0.05, 0.05, 0.05, 0.05, 0.15, 0.25],
            rv_names=["S", "Z", "Y"],
        )
        # P(Y|S) should be output-degraded from P(Z|S) if S-Z-Y
        # Not necessarily true for arbitrary joint -- but this one is
        # constructed so that it holds.
        # Actually, let's build a proper Markov chain:
        import numpy as np

        ps = np.array([0.5, 0.5])
        pz_given_s = np.array([[0.8, 0.2], [0.2, 0.8]])
        py_given_z = np.array([[0.7, 0.3], [0.3, 0.7]])

        # P(S,Z,Y) = P(S) P(Z|S) P(Y|Z)
        joint = np.zeros((2, 2, 2))
        for s in range(2):
            for z in range(2):
                for y in range(2):
                    joint[s, z, y] = ps[s] * pz_given_s[s, z] * py_given_z[z, y]

        outcomes = []
        pmf = []
        for s in range(2):
            for z in range(2):
                for y in range(2):
                    outcomes.append((s, z, y))
                    pmf.append(joint[s, z, y])

        d = Distribution(outcomes, pmf, rv_names=["S", "Z", "Y"])
        assert blackwell_order_joint(d, ["S"], ["Y"], ["Z"])

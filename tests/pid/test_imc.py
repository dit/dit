"""
Tests for dit.pid.measures.imc (more-capable intersection information I_mc^∩).
"""

import itertools

import numpy as np
import pytest

from dit import Distribution
from dit.pid.distributions import bivariates
from dit.pid.measures import imc
from dit.pid.measures._channel_lp import channel_lp_bounds
from dit.pid.measures.ideg import PID_Deg, _degradation_lp, _source_channels
from dit.pid.measures.imc import PID_MC, _more_capable_ii
from dit.pid.measures.immi import PID_MMI


@pytest.mark.flaky(reruns=5)
def test_pid_mc_and():
    """
    Test I_mc^∩ on the AND distribution.
    Paper Table 2: I_mc^∩(AND) = 0.311 bits.
    """
    d = bivariates["and"]
    pid = PID_MC(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.3113, abs=1e-3)
    assert pid[((0,),)] == pytest.approx(0.0, abs=1e-3)
    assert pid[((1,),)] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.flaky(reruns=5)
def test_pid_mc_sum():
    """
    Test I_mc^∩ on the sum distribution.
    Paper Table 2: I_mc^∩(SUM) = 0.5 bits.
    """
    d = bivariates["sum"]
    pid = PID_MC(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.5, abs=1e-3)
    assert pid[((0,),)] == pytest.approx(0.0, abs=1e-3)
    assert pid[((1,),)] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.flaky(reruns=5)
def test_pid_mc_unique():
    """
    Test I_mc^∩ on the unique-1 distribution (T = Y2, Y1 independent).
    Paper Table 2: I_mc^∩ = 0.
    """
    d = bivariates["unique 1"]
    pid = PID_MC(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.0, abs=1e-3)
    assert pid[((0,),)] == pytest.approx(0.0, abs=1e-3)
    assert pid[((1,),)] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.flaky(reruns=5)
def test_pid_mc_redundant():
    """All information is redundant when sources are copies of target."""
    d = bivariates["redundant"]
    pid = PID_MC(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(1.0, abs=1e-3)
    assert pid[((0,),)] == pytest.approx(0.0, abs=1e-3)
    assert pid[((1,),)] == pytest.approx(0.0, abs=1e-3)
    assert pid[((0, 1),)] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.flaky(reruns=5)
def test_pid_mc_synergy():
    """All information is synergistic for XOR."""
    d = bivariates["synergy"]
    pid = PID_MC(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.0, abs=1e-3)
    assert pid[((0,),)] == pytest.approx(0.0, abs=1e-3)
    assert pid[((1,),)] == pytest.approx(0.0, abs=1e-3)
    assert pid[((0, 1),)] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.flaky(reruns=5)
def test_pid_mc_cat():
    """
    Copy/cat distribution: T = (Y1, Y2) with independent sources.
    Theorem 3: I_mc^∩ = C(Y1 ∧ Y2) = 0 when I(Y1; Y2) = 0.
    """
    d = bivariates["cat"]
    pid = PID_MC(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.0, abs=1e-3)
    assert pid[((0,),)] == pytest.approx(1.0, abs=1e-3)
    assert pid[((1,),)] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.flaky(reruns=5)
def test_pid_mc_ordering():
    """
    I_d^∩ ≤ I_mc^∩ (eq. 8 of the paper) and I_mc^∩ ≤ min_i I(T; Y_i) = I_MMI, for all distributions.
    """
    for name in ["and", "sum", "redundant", "synergy", "unique 1", "diff", "reduced or", "cat"]:
        d = bivariates[name]
        deg = PID_Deg(d, ((0,), (1,)), (2,))
        mc = PID_MC(d, ((0,), (1,)), (2,))
        mmi = PID_MMI(d, ((0,), (1,)), (2,))

        r_deg = deg[((0,), (1,))]
        r_mc = mc[((0,), (1,))]
        r_mmi = mmi[((0,), (1,))]

        assert r_deg <= r_mc + 1e-3, f"I_d^∩ > I_mc^∩ on '{name}': {r_deg:.4f} > {r_mc:.4f}"
        assert r_mc <= r_mmi + 1e-3, f"I_mc^∩ > I_MMI on '{name}': {r_mc:.4f} > {r_mmi:.4f}"


@pytest.mark.flaky(reruns=5)
def test_pid_mc_consistent():
    """PID_MC is consistent on standard distributions."""
    for name in ["and", "sum", "redundant", "synergy", "unique 1"]:
        d = bivariates[name]
        pid = PID_MC(d, ((0,), (1,)), (2,))
        assert pid.consistent, f"PID_MC not consistent on '{name}'"


@pytest.mark.flaky(reruns=5)
def test_pid_mc_nonnegative():
    """PID_MC produces nonnegative decompositions on standard distributions."""
    for name in ["and", "sum", "redundant", "synergy", "unique 1", "cat"]:
        d = bivariates[name]
        pid = PID_MC(d, ((0,), (1,)), (2,))
        assert pid.nonnegative, f"PID_MC not nonneg on '{name}'"


AND3 = Distribution(["0000", "0010", "0100", "0110", "1000", "1010", "1100", "1111"], [1 / 8] * 8)


def test_pid_mc_three_sources():
    """
    I_mc^∩ is defined for any number of sources. The three channels of the three-way AND
    gate are identical, so the redundancy of all three is I(X_i : Y).
    """
    assert PID_MC._measure(AND3, ((0,), (1,), (2,)), (3,), rng=0) == pytest.approx(0.13793, abs=1e-3)


# a target with three values, two of which the second source cannot tell apart
TIED_CHANNELS = [
    np.array([[0.2, 0.5, 0.3], [0, 0, 1], [0.1, 0.9, 0]]),
    np.array([[0.1, 0, 0.9], [0.05, 0.5, 0.45], [0.05, 0.5, 0.45]]),
]
TIED_PI = np.array([0.3, 0.55, 0.15])


def _random_case(seed):
    """Sources with three values and a binary target, the joint distribution drawn from Dirichlet(1)."""
    p = np.random.default_rng(seed).dirichlet(np.ones(18))
    outcomes = ["".join(map(str, o)) for o in itertools.product(range(3), range(3), range(2))]
    return _source_channels(Distribution(outcomes, p), ((0,), (1,)), (2,))


@pytest.mark.parametrize("case", ["random 0", "random 1", "random 2", "tied"])
def test_pid_mc_sampled_below_lp(case):
    """
    The sampled search returns the value of a channel that passes the global check (at least I_d^∩,
    by construction): at most the dual bound of the linear program, up to its accuracy. The last
    case has a target with three values, two of them tied in a source.
    """
    channels, pi_t = (TIED_CHANNELS, TIED_PI) if case == "tied" else _random_case(int(case.split()[1]))
    _, upper, _ = channel_lp_bounds(channels, pi_t, "mc")
    value = _more_capable_ii(channels, pi_t, seed=0)
    assert value <= upper + 1e-6


def test_pid_mc_method():
    """
    Opposite Z-channels ("diff"): the linear program (the default) gives the value of a channel that
    passes an independent check, with the dual bound within 1e-6; method="sampled" gives a value at
    most 1e-3 below it; options of the sampled method given to the default one are ignored, with a
    warning; an unknown method is refused.
    """
    d = bivariates["diff"]
    default = PID_MC(d, ((0,), (1,)), (2,))[((0,), (1,))]
    assert default == pytest.approx(0.2349096, abs=1e-6)
    sampled = PID_MC(d, ((0,), (1,)), (2,), method="sampled")[((0,), (1,))]
    assert default - 1e-3 <= sampled <= default + 1e-6
    with pytest.warns(UserWarning, match="apply only to method='sampled'"):
        assert PID_MC(d, ((0,), (1,)), (2,), niter=3)[((0,), (1,))] == default
    with pytest.raises(ValueError, match="method"):
        PID_MC(d, ((0,), (1,)), (2,), method="exact")


def test_pid_mc_sampled_options():
    """
    The sampled search with its options given, no interior samples and no rounds of constraint
    generation, still returns the value of a channel that passes the global check.
    """
    channels, pi_t = _source_channels(bivariates["diff"], ((0,), (1,)), (2,))
    value = _more_capable_ii(channels, pi_t, n_q=3, n_samples=0, niter=2, seed=0, rounds=0)
    assert _degradation_lp(channels, pi_t)[0] - 1e-9 <= value <= 0.2349096 + 1e-6  # I_mc (test_pid_mc_method)


def test_pid_mc_sampled_exact_bounds(monkeypatch):
    """
    When the bounds of `quick_bounds` meet (AND: I_d = min_i I(T; Y_i)), the sampled method returns
    their value without a search.
    """

    def no_search(*args, **kwargs):
        raise AssertionError("the search was run")

    monkeypatch.setattr(imc, "_more_capable_ii", no_search)
    d = bivariates["and"]
    assert PID_MC(d, ((0,), (1,)), (2,), method="sampled")[((0,), (1,))] == pytest.approx(0.311278, abs=1e-6)


def test_pid_mc_sampled_search_fails(monkeypatch):
    """If every start of the local search fails, the sampled method returns the value of the common degradation."""

    def fail(*args, **kwargs):
        raise RuntimeError("SLSQP failed")

    channels, pi_t = _source_channels(bivariates["diff"], ((0,), (1,)), (2,))
    monkeypatch.setattr(imc, "minimize", fail)
    value = _more_capable_ii(channels, pi_t, n_q=3, niter=2, seed=0)
    assert value == pytest.approx(_degradation_lp(channels, pi_t)[0], abs=1e-12)

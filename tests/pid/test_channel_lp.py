"""
Tests for dit.pid.measures._channel_lp (used by PID_MC and PID_LN) and dit.pid.measures._safeguard
(used by the sampled method of PID_MC).
"""

import itertools
import types

import numpy as np
import pytest

from dit.pid.distributions import bivariates
from dit.pid.measures import _channel_lp as LP
from dit.pid.measures import _safeguard as SG
from dit.pid.measures.ideg import _degradation_lp, _source_channels

SOURCES, TARGET = ((0,), (1,)), (2,)

# opposite Z-channels: the values of the two programs, checked independently (a search for violated
# constraints of the final channel, and for a positive reduced cost at the final duals)
DIFF_VALUES = {"mc": 0.2349096, "ln": 0.1496008}

# a target with three values, two of which the second source cannot tell apart
TIED_CHANNELS = [
    np.array([[0.2, 0.5, 0.3], [0, 0, 1], [0.1, 0.9, 0]]),
    np.array([[0.1, 0, 0.9], [0.05, 0.5, 0.45], [0.05, 0.5, 0.45]]),
]


def _channels(d):
    return _source_channels(d, SOURCES, TARGET)


def _entropy(a):
    a = a[a > 0]
    return -(a * np.log2(a)).sum()


def _mi(pi, K):
    J = pi[:, None] * K
    return _entropy(J.sum(1)) + _entropy(J.sum(0)) - _entropy(J)


def _kl(a, b):
    m = a > 0
    return float((a[m] * np.log2(a[m] / b[m])).sum())


def test_bounds_diff():
    """
    Opposite Z-channels ("diff"): for both measures the two bounds meet at the values checked
    independently, and I_d <= I_ln <= I_mc <= min_i I(T; Y_i).
    """
    channels, pi_t = _channels(bivariates["diff"])
    bounds = {}
    for order, value in DIFF_VALUES.items():
        lower, upper, info = LP.channel_lp_bounds(channels, pi_t, order)
        assert info["feasible"]
        assert upper - lower < 1e-6
        assert lower == pytest.approx(value, abs=1e-6 if order == "mc" else 5e-5)
        bounds[order] = (lower, upper)
    assert _degradation_lp(channels, pi_t)[0] - 1e-9 <= bounds["ln"][0] <= bounds["mc"][1] + 1e-9
    assert bounds["mc"][1] <= min(_mi(pi_t, K) for K in channels) + 1e-9


@pytest.mark.parametrize("order", ["mc", "ln"])
def test_early_stop(order):
    """
    Stopped after one round, the program says so, and its upper bound, which holds whatever
    constraints were generated (by weak duality, with the largest reduced cost), is still above
    the value.
    """
    channels, pi_t = _channels(bivariates["diff"])
    lower, upper, info = LP.channel_lp_bounds(channels, pi_t, order, max_rounds=1)
    assert not info["feasible"]
    assert upper >= DIFF_VALUES[order] - 1e-6


def test_single_target_value():
    """
    A target with one value carries no information: both bounds are 0, without a program.
    """
    channels = [np.array([[0.3, 0.7]]), np.array([[1.0]])]
    lower, upper, info = LP.channel_lp_bounds(channels, np.array([1.0]), "mc")
    assert (lower, upper, info["feasible"]) == (0.0, 0.0, True)


def test_quick_bounds_sum():
    """
    For T = X1 + X2, a common degradation of the sources keeps all their information about T
    (I_d^∩ = I(T; X1) = I(T; X2) = 0.5 bits), so the bounds meet without a linear program.
    """
    lower, upper = LP.quick_bounds(*_channels(bivariates["sum"]))
    assert lower == pytest.approx(0.5, abs=1e-9)
    assert upper == pytest.approx(0.5, abs=1e-9)


def test_five_target_values():
    """
    The grid of initial directions of a target with five values lacks the uniform direction, which
    is added: the first program is feasible, and its upper bound is at least I_d^∩.
    """
    rng = np.random.default_rng(0)
    channels = [rng.dirichlet(np.ones(6), size=5), rng.dirichlet(np.ones(6), size=5)]
    pi_t = rng.dirichlet(np.ones(5))
    for order in ("mc", "ln"):
        _, upper, _ = LP.channel_lp_bounds(channels, pi_t, order, max_rounds=1)
        assert upper >= _degradation_lp(channels, pi_t)[0] - 1e-9


def test_direction_polytope():
    """
    Equal rows (for "mc") and, for "ln", the left null space of each source restrict the columns of
    an admissible channel; the vertices returned satisfy the restriction.
    """
    for order in ("mc", "ln"):
        V = LP._direction_polytope(TIED_CHANNELS, order)
        assert np.allclose(V.sum(axis=1), 1) and (V >= 0).all()
        assert np.allclose(V[:, 1], V[:, 2])  # the second source has equal rows for target values 1 and 2
    rng = np.random.default_rng(0)
    K1, K2 = rng.dirichlet(np.ones(3), size=4), rng.dirichlet(np.ones(3), size=4)  # four target values
    V = LP._direction_polytope([K1, K2], "ln")
    for K in (K1, K2):
        U, _, _ = np.linalg.svd(K)
        assert np.abs(U[:, 3:].T @ V.T).max() < 1e-9
    assert np.allclose(LP._direction_polytope([K1, K2], "mc"), np.eye(4))


def test_warn_if_untested():
    """
    A target with more values than the methods were tested on gives a warning.
    """
    with pytest.warns(UserWarning, match="tested on targets with at most 4"):
        LP._warn_if_untested(5, "mc", stacklevel=1)


def test_lp_redundancy_warns(monkeypatch):
    """
    If the program's bounds do not meet, or a violated constraint is left, the lower bound is
    returned with a warning.
    """
    monkeypatch.setattr(LP, "channel_lp_bounds", lambda *args, **kwargs: (0.1, 0.2, {"feasible": False}))
    channels, pi_t = _channels(bivariates["diff"])
    with pytest.warns(UserWarning, match="stopped with bounds"):
        assert LP.lp_redundancy(channels, pi_t, "mc") == 0.1


def test_kl_pairs_gradient():
    """
    The values of kl_pairs, and its gradient with respect to the channel (used by the SLSQP search
    of the sampled method), agree with direct computation and with finite differences.
    """
    rng = np.random.default_rng(3)
    K = rng.dirichlet(np.ones(4), size=3)
    A, B = rng.dirichlet(np.ones(3), size=5), rng.dirichlet(np.ones(3), size=5)
    vals, grad = SG.kl_pairs(K, A, B)
    assert np.allclose(vals, [_kl(a @ K, b @ K) for a, b in zip(A, B, strict=True)])
    h = 1e-7
    for t, q in itertools.product(range(3), range(4)):
        step = np.zeros_like(K)
        step[t, q] = h
        fd = (SG.kl_pairs(K + step, A, B)[0] - SG.kl_pairs(K - step, A, B)[0]) / (2 * h)
        assert np.allclose(grad[:, t, q], fd, atol=1e-6)


def test_mixture_is_linear():
    """
    The channel that uses Q with probability 1 - lam and A with probability lam, and reveals which,
    has every quantity of the constraints linear in lam.
    """
    rng = np.random.default_rng(1)
    Q, A = rng.dirichlet(np.ones(3), size=3), rng.dirichlet(np.ones(2), size=3)
    for lam in (0.0, 0.3, 1.0):
        M = SG._mix(Q, A, lam)
        for _ in range(5):
            pi, a, b = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3))
            assert _mi(pi, M) == pytest.approx((1 - lam) * _mi(pi, Q) + lam * _mi(pi, A), abs=1e-12)
            assert _kl(a @ M, b @ M) == pytest.approx(
                (1 - lam) * _kl(a @ Q, b @ Q) + lam * _kl(a @ A, b @ A), abs=1e-12
            )


def test_admissible_mixture():
    """
    A binary symmetric channel with crossover 0.1 is not admissible for "diff"; mixing it with an
    optimal common degradation, partly (0 < lam < 1), gives a channel that passes the check, with a
    value between theirs and at most the upper bound of the linear program.
    """
    channels, pi_t = _channels(bivariates["diff"])
    _, lambdas = _degradation_lp(channels, pi_t)
    A = channels[0] @ lambdas[0]
    Q = np.array([[0.9, 0.1], [0.1, 0.9]])
    rng = np.random.default_rng(0)
    assert SG.violations(Q, channels, rng)[0][0] > 1e-3
    M, lam = SG.admissible_mixture(Q, A, channels, rng)
    assert 0 < lam < 1
    assert SG.violations(M, channels, rng)[0][0] <= 1e-10
    assert _mi(pi_t, A) - 1e-12 <= _mi(pi_t, M) <= _mi(pi_t, Q)
    assert _mi(pi_t, M) <= DIFF_VALUES["mc"] + 1e-6


def test_invalid_arguments():
    """An unknown order, and fewer than one round, are refused."""
    channels, pi_t = _channels(bivariates["diff"])
    with pytest.raises(ValueError, match="order"):
        LP.channel_lp_bounds(channels, pi_t, "degraded")
    with pytest.raises(ValueError, match="max_rounds"):
        LP.channel_lp_bounds(channels, pi_t, "mc", max_rounds=0)


def test_solver_fallback(monkeypatch):
    """
    If HiGHS with tight tolerances fails, its defaults are tried, then its interior-point method;
    if all fail, the program raises.
    """
    linprog = LP.linprog
    failed = types.SimpleNamespace(success=False, message="failed")
    calls = []

    def ipm_only(c, **kw):
        calls.append(kw["method"])
        return linprog(c, **kw) if kw["method"] == "highs-ipm" else failed

    c, lp = np.array([-1.0, -2.0]), {"A_ub": np.array([[1.0, 1.0]]), "b_ub": np.array([1.0]), "bounds": (0, None)}
    monkeypatch.setattr(LP, "linprog", ipm_only)
    assert LP._solve_lp(c, lp).fun == pytest.approx(-2.0)
    assert calls == ["highs", "highs", "highs-ipm"]
    monkeypatch.setattr(LP, "linprog", lambda c, **kw: failed)
    with pytest.raises(RuntimeError, match="failed"):
        LP._solve_lp(c, lp)


def test_admissible_mixture_full():
    """
    The noiseless channel violates a vertex condition by an infinite amount, so it is mixed with
    the optimal common degradation with lam = 1, which passes the check.
    """
    channels, pi_t = _channels(bivariates["diff"])
    _, lambdas = _degradation_lp(channels, pi_t)
    A = channels[0] @ lambdas[0]
    Q = np.eye(len(pi_t))
    rng = np.random.default_rng(0)
    assert SG._lambda_star(Q, A, channels, rng, 1e-10, ()) == 1.0
    M, lam = SG.admissible_mixture(Q, A, channels, rng)
    assert lam == 1.0
    assert SG.violations(M, channels, rng)[0][0] <= 1e-10
    assert _mi(pi_t, M) == pytest.approx(_mi(pi_t, A), abs=1e-12)


@pytest.mark.parametrize("k", [4, 5])
def test_sampled_candidates(k):
    """For four or more target values, the sampled method's check uses a grid and random points."""
    P = SG._candidates(k, np.random.default_rng(0))
    assert P.shape[1] == k and len(P) > 20000
    assert np.allclose(P.sum(axis=1), 1) and (P >= 0).all()


def test_vertex_condition_holds():
    """A channel that satisfies every vertex condition needs no weight of A."""
    channels, pi_t = _channels(bivariates["diff"])
    _, lambdas = _degradation_lp(channels, pi_t)
    A = channels[0] @ lambdas[0]
    assert SG._lambda_star(A, A, channels, np.random.default_rng(0), 1e-10, ()) == 0.0


def test_admissible_mixture_gives_up(monkeypatch):
    """If the mixture still fails the check after `max_steps` steps, A itself is returned."""
    channels, pi_t = _channels(bivariates["diff"])
    _, lambdas = _degradation_lp(channels, pi_t)
    A = channels[0] @ lambdas[0]
    monkeypatch.setattr(SG, "violations", lambda M, channels, rng: [(1.0, np.array([0.5, 0.5]))])
    M, lam = SG.admissible_mixture(channels[0], A, channels, np.random.default_rng(0), max_steps=1)
    assert lam == 1.0 and M is A

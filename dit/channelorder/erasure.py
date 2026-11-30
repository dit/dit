"""
Comparison of a channel with erasure channels.

The erasure channel ``E_eps`` on the input alphabet of a channel ``W``
passes its input through unchanged with probability ``1 - eps`` and
otherwise outputs an erasure symbol.  For each of the degraded, less noisy
and more capable orders, the largest ``eps`` at which ``E_eps`` still
dominates ``W`` places every channel on a common scale:

- degraded: the Doeblin coefficient ``tau(W)`` [1];
- less noisy: ``1 - eta_KL(W)``, with ``eta_KL`` the KL contraction
  coefficient (strong data processing constant) of ``W`` [2];
- more capable: ``1 - sup_P I(S;Y) / H(S)``.

Since degraded implies less noisy, which implies more capable, the three
thresholds are ordered.

References
----------
.. [1] Makur, A. and Singh, J. "Doeblin Coefficients and Related Measures."
       IEEE Trans. Inf. Theory 70, 4667–4692, 2024.
.. [2] Polyanskiy, Y. and Wu, Y. "Strong Data-Processing Inequalities for
       Channels and Bayesian Networks." In Convexity and Concentration,
       IMA Vol. Math. Appl. 161, 211–249, 2017.
.. [3] Ahlswede, R. and Gács, P. "Spreading of Sets in Product Spaces and
       Hypercontraction of the Markov Operator." Ann. Probab. 4, 925–939,
       1976.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from ..divergences.maximum_correlation import maximum_correlation_pmf
from ..exceptions import ditException
from ._utils import channel_matrix
from .orderings import _softmax

__all__ = (
    "doeblin_coefficient",
    "erasure_threshold",
    "kl_contraction_coefficient",
)

_ORDERS = ("degraded", "less noisy", "more capable")


# ── Doeblin coefficient (degraded order) ───────────────────────────────────


def doeblin_coefficient(channel):
    r"""
    Doeblin coefficient of a channel.

    .. math::
        \tau(W) = \sum_y \min_s W(y \mid s)

    ``tau(W)`` is the largest ``eps`` for which ``W`` is output-degraded
    from the erasure channel ``E_eps`` on the same inputs [1]: the
    erasure channel's output can be post-processed into ``W``'s exactly
    when ``eps <= tau(W)``.

    Parameters
    ----------
    channel : array_like or list of Distribution or Distribution
        Channel ``P(Y|S)``, shape ``(|S|, |Y|)``.

    Returns
    -------
    float
        A value in ``[0, 1]``.  It is ``1`` exactly when all rows are
        equal and ``0`` exactly when every output is impossible under
        some input.
    """
    W = channel_matrix(channel)
    return float(np.clip(W.min(axis=0).sum(), 0.0, 1.0))


# ── KL contraction coefficient (less noisy order) ──────────────────────────


def _le_cam_divergence(beta, p, q):
    """``beta (1 - beta) sum_y (p - q)^2 / (beta p + (1 - beta) q)``."""
    m = beta * p + (1.0 - beta) * q
    keep = m > 0
    return beta * (1.0 - beta) * np.sum((p[keep] - q[keep]) ** 2 / m[keep])


def _maximize_on_unit_interval(func, ends):
    """
    Maximize ``func`` over ``(0, 1)`` on a grid refined by a bounded scalar
    search; ``ends`` are its limits at ``0`` and ``1``.  The search stays
    ``1e-6`` away from the ends, where ``func`` loses precision.
    """
    grid = np.linspace(0.0, 1.0, 257)
    vals = np.array([func(t) for t in grid[1:-1]])
    k = int(np.argmax(vals))
    res = minimize_scalar(
        lambda t: -func(t),
        bounds=(max(grid[k], 1e-6), min(grid[k + 2], 1.0 - 1e-6)),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(max(vals[k], -res.fun, *ends))


def _binary_kl_contraction(p, q):
    """
    KL contraction coefficient of the two-input channel with rows ``p``
    and ``q``: the supremum over ``beta`` of the Le Cam divergence [2,
    Appendix B].  At ``beta -> 0`` (resp. ``1``) it tends to the mass of
    ``p`` outside the support of ``q`` (resp. of ``q`` outside that of
    ``p``).
    """
    ends = (p[q <= 0].sum(), q[p <= 0].sum())
    return _maximize_on_unit_interval(lambda b: _le_cam_divergence(b, p, q), ends)


def _max_correlation_sq(p, W):
    """Squared maximal correlation of input and output for input ``p``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return maximum_correlation_pmf(p[:, None] * W) ** 2


def _maximize_over_inputs(func, W, pair_value, niter):
    """
    Supremum of ``func(P, W)`` over input distributions ``P``: the best
    value on every pair of inputs (``pair_value``), improved for more than
    two inputs by multistart maximization over the whole simplex.  The
    logits are bounded so that every input keeps a probability of at least
    about ``1e-9``, where ``func`` is still accurate; suprema approached
    along an edge of the simplex are computed exactly by the pairs.
    """
    n_s = W.shape[0]
    if n_s < 2:
        return 0.0
    best = max(pair_value(W[i], W[j]) for i, j in combinations(range(n_s), 2))
    if n_s > 2:
        rng = np.random.default_rng(0)
        starts = [np.zeros(n_s)] + [rng.standard_normal(n_s) for _ in range(niter)]
        bounds = [(-10.0, 10.0)] * n_s
        for x0 in starts:
            res = minimize(
                lambda x: -func(_softmax(x), W),
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 500},
            )
            best = max(best, -res.fun)
    return best


def kl_contraction_coefficient(channel, niter=None):
    r"""
    KL contraction coefficient of a channel.

    .. math::
        \eta_{\mathrm{KL}}(W)
            = \sup_{P \neq Q} \frac{D(Q W \,\|\, P W)}{D(Q \,\|\, P)}
            = \sup_{P} \rho_m(P, W)^2

    This is the strong data processing constant of ``W``: the supremum over
    input distributions of :func:`~dit.divergences.hypercontractivity_coefficient`.
    In the second expression ``rho_m(P, W)`` is the maximal correlation
    between the input and the output when the input has distribution ``P``;
    it holds because the KL and chi-squared contraction coefficients of a
    channel coincide [3], [2, Theorem 3].  The erasure channel ``E_eps`` is
    less noisy than ``W`` exactly when ``eps <= 1 - eta_KL(W)`` [2,
    Proposition 15].

    Parameters
    ----------
    channel : array_like or list of Distribution or Distribution
        Channel ``P(Y|S)``, shape ``(|S|, |Y|)``.
    niter : int, optional
        Number of random restarts for channels with more than two inputs.
        Defaults to ``20``.

    Returns
    -------
    float
        A value in ``[0, 1]``.

    Notes
    -----
    For two inputs with rows ``p`` and ``q`` the supremum is a
    one-dimensional maximization of the Le Cam divergence
    ``beta (1 - beta) sum_y (p(y) - q(y))^2 / (beta p(y) + (1 - beta) q(y))``
    over ``beta`` in ``(0, 1)`` [2, Appendix B], computed on a grid refined
    by a bounded scalar search.  With more inputs this is done for every
    pair of rows, which bounds ``eta_KL`` from below, and the bound is then
    improved by multistart maximization of ``rho_m(P, W)^2`` over ``P``.
    """
    W = channel_matrix(channel)
    niter = 20 if niter is None else niter
    best = _maximize_over_inputs(_max_correlation_sq, W, _binary_kl_contraction, niter)
    return float(np.clip(best, 0.0, 1.0))


# ── Information ratio (more capable order) ─────────────────────────────────


def _mi_entropy_ratio(p, W):
    """``I(S;Y) / H(S)`` for input distribution ``p``; ``0`` if ``H(S) = 0``."""
    keep = p > 0
    h = -np.sum(p[keep] * np.log(p[keep]))
    if h <= 0:
        return 0.0
    p_y = p @ W
    joint = p[:, None] * W
    mask = joint > 0
    # log(W / p_y) rather than log(joint / (p p_y)), which can underflow;
    # p_y >= joint > 0 wherever the mask holds.
    log_ratio = np.log(np.broadcast_to(W, joint.shape)[mask]) - np.log(np.broadcast_to(p_y, joint.shape)[mask])
    return float(np.sum(joint[mask] * log_ratio) / h)


def _binary_mi_entropy_ratio(p, q):
    """
    Supremum of ``I(S;Y) / H(S)`` for the two-input channel with rows ``p``
    and ``q``.  As the input concentrates on the second (resp. first) row
    the ratio tends to the mass of ``p`` outside the support of ``q``
    (resp. of ``q`` outside that of ``p``).
    """
    W = np.vstack([p, q])
    ends = (p[q <= 0].sum(), q[p <= 0].sum())
    return _maximize_on_unit_interval(lambda a: _mi_entropy_ratio(np.array([a, 1.0 - a]), W), ends)


# ── Erasure thresholds ─────────────────────────────────────────────────────


def erasure_threshold(channel, order="degraded", niter=None):
    r"""
    Largest erasure probability at which an erasure channel dominates ``channel``.

    For a channel ``W`` with input ``S`` and output ``Y``, returns the
    largest ``eps`` such that the erasure channel ``E_eps`` on the same
    inputs dominates ``W`` in the given order:

    ==================  ===============================================
    ``order``           threshold
    ==================  ===============================================
    ``"degraded"``      ``tau(W)``, the Doeblin coefficient [1]
    ``"less noisy"``    ``1 - eta_KL(W)`` [2, Proposition 15]
    ``"more capable"``  ``1 - sup_P I(S;Y) / H(S)``
    ==================  ===============================================

    The more capable threshold follows from ``I(S;E) = (1 - eps) H(S)``
    for the output ``E`` of ``E_eps``.  Degraded implies less noisy, which
    implies more capable, so the thresholds increase down the table; for a
    binary symmetric channel with crossover probability ``p`` they are
    ``2p``, ``4p(1 - p)`` and ``h(p)``.

    Parameters
    ----------
    channel : array_like or list of Distribution or Distribution
        Channel ``P(Y|S)``, shape ``(|S|, |Y|)``.
    order : str
        One of ``"degraded"``, ``"less noisy"`` or ``"more capable"``.
    niter : int, optional
        Number of random restarts for the less noisy and more capable
        thresholds of channels with more than two inputs.  Defaults to
        ``20``.

    Returns
    -------
    float
        A value in ``[0, 1]``.

    Raises
    ------
    ditException
        If ``order`` is not one of the three orders.

    See Also
    --------
    doeblin_coefficient, kl_contraction_coefficient

    Notes
    -----
    The degraded threshold is exact.  The other two need a supremum over
    input distributions, computed as in :func:`kl_contraction_coefficient`:
    exactly up to a one-dimensional search for two inputs, and otherwise by
    multistart maximization, so that the computed supremum can only fall
    short and the computed threshold can only be too large.
    """
    if order not in _ORDERS:
        raise ditException(f"order must be one of {_ORDERS}, not {order!r}")
    if order == "degraded":
        return doeblin_coefficient(channel)
    if order == "less noisy":
        return 1.0 - kl_contraction_coefficient(channel, niter=niter)
    W = channel_matrix(channel)
    niter = 20 if niter is None else niter
    ratio = _maximize_over_inputs(_mi_entropy_ratio, W, _binary_mi_entropy_ratio, niter)
    return float(np.clip(1.0 - ratio, 0.0, 1.0))

"""
Channel preorder checks: Blackwell (output-degraded), input-degraded,
less noisy, more capable, essentially less noisy, essentially more capable,
and Shannon inclusion.

All public functions return ``bool``.  They accept channel matrices
(2-D ndarrays, rows = inputs, columns = outputs) or any format accepted
by :func:`~dit.channelorder._utils.channel_matrix`.

References
----------
.. [1] Blackwell, D. "Equivalent Comparisons of Experiments."
       Ann. Math. Stat. 24, 265–272, 1953.
.. [2] Körner, J. and Marton, K. "Comparison of two noisy channels."
       Topics in Information Theory, 1975.
.. [3] Nasser, R. "On the input-degradedness and input-equivalence
       between channels." IEEE ISIT, 2017.
.. [4] Shannon, C. E. "A note on a partial ordering for communication
       channels." Inf. Control 1, 390–397, 1958.
.. [5] Banerjee, P. K. "Unique Information Through the Lens of Channel
       Ordering." Entropy 27, 29, 2025.
.. [6] Nair, C. "Capacity Regions of Two New Classes of Two-Receiver
       Broadcast Channels." IEEE Trans. Inf. Theory 56, 4207–4214, 2010.
.. [7] Geng, Y., Nair, C., Shamai (Shitz), S. and Wang, Z. V. "On Broadcast
       Channels With Binary Inputs and Symmetric Outputs." IEEE Trans. Inf.
       Theory 59, 6980–6989, 2013.
.. [8] Kim, H., Nachman, B. and El Gamal, A. "Superposition Coding Is Almost
       Always Optimal for the Poisson Broadcast Channel." IEEE Trans. Inf.
       Theory 62, 1782–1794, 2016.
.. [9] van Dijk, M. "On a Special Class of Broadcast Channels with
       Confidential Messages." IEEE Trans. Inf. Theory 43, 712–714, 1997.
.. [10] Makur, A. and Polyanskiy, Y. "Comparison of Channels: Criteria for
        Domination by a Symmetric Channel." IEEE Trans. Inf. Theory 64,
        5704–5725, 2018.
"""

from itertools import combinations

import numpy as np
from scipy.linalg import eigh, null_space
from scipy.optimize import linprog, minimize

from ..exceptions import ditException
from ._utils import channel_matrix, channels_from_joint
from .deficiency import _shannon_deficiency_lp, _shannon_lp_size

__all__ = (
    "blackwell_order_joint",
    "is_blackwell_sufficient",
    "is_essentially_less_noisy",
    "is_essentially_more_capable",
    "is_input_degraded",
    "is_less_noisy",
    "is_more_capable",
    "is_output_degraded",
    "is_shannon_included",
)


# ── Blackwell (output-degraded) order ──────────────────────────────────────


def is_output_degraded(mu, kappa, atol=1e-8):
    """
    Check whether ``kappa`` is output-degraded from ``mu``.

    Returns ``True`` when there exists a stochastic matrix *lambda* such
    that ``kappa = lambda ∘ mu`` (i.e. ``kappa_s = Σ_z lambda(·|z) mu_s(z)``
    for every input *s*).  This is the Blackwell order [1]: ``mu`` is at
    least as informative as ``kappa``.

    Parameters
    ----------
    mu : array_like or list of Distribution or Distribution
        The dominating channel ``P(Z|S)``, shape ``(|S|, |Z|)``.
    kappa : array_like or list of Distribution or Distribution
        The dominated channel ``P(Y|S)``, shape ``(|S|, |Y|)``.
    atol : float
        Feasibility tolerance for the LP.

    Returns
    -------
    bool

    Notes
    -----
    Solved as a linear program: for each output *y* of ``kappa``, find
    ``lambda(y|z) >= 0`` summing to 1 over *y*, such that for every input
    *s*: ``kappa_s(y) = Σ_z lambda(y|z) mu_s(z)``.
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    n_s, n_z = mu.shape
    _, n_y = kappa.shape

    # We solve for the full lambda matrix (n_z x n_y), stacked as a vector of
    # length n_z * n_y, plus a scalar slack t.  Rather than asking the LP
    # whether the exact reproduction system is feasible (which is numerically
    # brittle for near-degenerate channels -- e.g. a near-zero output column
    # makes the equality system ill-conditioned and HiGHS may report a true
    # degraded pair as infeasible), we minimise the worst-case reproduction
    # error and declare degradedness when it falls within ``atol``:
    #
    #   min_{lambda, t} t
    #   s.t.  |Σ_z lambda(y|z) mu_s(z) - kappa_s(y)| <= t   for all (s, y)
    #         Σ_y lambda(y|z) = 1                           for all z
    #         lambda >= 0, t >= 0.
    #
    # This LP is always feasible, so a genuine degraded pair reliably yields
    # t* ~ 0 (output-degradedness is exactly ``le_cam_deficiency == 0``).

    n_vars = n_z * n_y + 1  # lambda, then t
    idx_t = n_z * n_y

    c = np.zeros(n_vars)
    c[idx_t] = 1.0

    rows_ub = []
    b_ub = []
    for s in range(n_s):
        for y in range(n_y):
            row = np.zeros(n_vars)
            for z in range(n_z):
                row[z * n_y + y] = mu[s, z]
            row[idx_t] = -1.0
            rows_ub.append(row)  # Σ lambda mu - t <= kappa
            b_ub.append(kappa[s, y])

            row2 = np.zeros(n_vars)
            for z in range(n_z):
                row2[z * n_y + y] = -mu[s, z]
            row2[idx_t] = -1.0
            rows_ub.append(row2)  # -Σ lambda mu - t <= -kappa
            b_ub.append(-kappa[s, y])

    A_eq = np.zeros((n_z, n_vars))
    b_eq = np.ones(n_z)
    for z in range(n_z):
        for y in range(n_y):
            A_eq[z, z * n_y + y] = 1.0

    bounds = [(0, None)] * n_vars

    res = linprog(
        c,
        A_ub=np.array(rows_ub),
        b_ub=np.array(b_ub),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )

    return bool(res.success) and res.fun <= atol


is_blackwell_sufficient = is_output_degraded


# ── Input-degraded order ───────────────────────────────────────────────────


def is_input_degraded(mu_bar, kappa_bar, atol=1e-8):
    """
    Check whether ``kappa_bar`` is input-degraded from ``mu_bar``.

    For channels with a common *output* alphabet, ``mu_bar ⊒^ideg kappa_bar``
    iff each row of ``kappa_bar`` lies in the convex hull of the rows of
    ``mu_bar`` (Proposition 2 in [3]).

    Parameters
    ----------
    mu_bar : array_like or list of Distribution or Distribution
        The dominating reverse channel ``P(S|Z)``, shape ``(|Z|, |S|)``.
    kappa_bar : array_like or list of Distribution or Distribution
        The dominated reverse channel ``P(S|Y)``, shape ``(|Y|, |S|)``.
    atol : float
        Feasibility tolerance.

    Returns
    -------
    bool
    """
    mu_bar = channel_matrix(mu_bar)
    kappa_bar = channel_matrix(kappa_bar)
    n_z, n_s = mu_bar.shape
    n_y, n_s2 = kappa_bar.shape

    if n_s != n_s2:
        raise ValueError("Channels must share the same output alphabet size")

    # For each row kappa_bar[y], find weights w[z] >= 0, Σ_z w[z] = 1, such
    # that kappa_bar[y] = Σ_z w[z] mu_bar[z].  As in :func:`is_output_degraded`,
    # we minimise the worst-case residual (with a slack t) and accept the row
    # when it falls within ``atol`` -- this is robust to the ill-conditioned
    # equality systems that arise for near-degenerate reverse channels.
    #
    #   min_{w, t} t  s.t. |Σ_z w[z] mu_bar[z, s] - kappa_bar[y, s]| <= t,
    #                      Σ_z w[z] = 1, w >= 0, t >= 0.
    n_vars = n_z + 1
    idx_t = n_z
    c = np.zeros(n_vars)
    c[idx_t] = 1.0

    A_eq = np.zeros((1, n_vars))
    A_eq[0, :n_z] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0, None)] * n_vars

    for y in range(n_y):
        rows_ub = []
        b_ub = []
        for s in range(n_s):
            row = np.zeros(n_vars)
            row[:n_z] = mu_bar[:, s]
            row[idx_t] = -1.0
            rows_ub.append(row)
            b_ub.append(kappa_bar[y, s])

            row2 = np.zeros(n_vars)
            row2[:n_z] = -mu_bar[:, s]
            row2[idx_t] = -1.0
            rows_ub.append(row2)
            b_ub.append(-kappa_bar[y, s])

        res = linprog(
            c,
            A_ub=np.array(rows_ub),
            b_ub=np.array(b_ub),
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not (bool(res.success) and res.fun <= atol):
            return False

    return True


# ── More capable order ─────────────────────────────────────────────────────


def _mutual_info_gap(pi_s, mu, kappa):
    """
    Compute ``I(S;Y) - I(S;Z)`` for channels ``kappa=P(Y|S)``,
    ``mu=P(Z|S)`` given input distribution ``pi_s``.
    """
    eps = 1e-300

    # I(S;Y) = Σ_s,y  pi(s) kappa(y|s) log [kappa(y|s) / p(y)]
    p_y = pi_s @ kappa
    mi_y = 0.0
    for s in range(len(pi_s)):
        for y in range(kappa.shape[1]):
            joint = pi_s[s] * kappa[s, y]
            if joint > eps:
                mi_y += joint * np.log(kappa[s, y] / (p_y[y] + eps) + eps)

    # I(S;Z)
    p_z = pi_s @ mu
    mi_z = 0.0
    for s in range(len(pi_s)):
        for z in range(mu.shape[1]):
            joint = pi_s[s] * mu[s, z]
            if joint > eps:
                mi_z += joint * np.log(mu[s, z] / (p_z[z] + eps) + eps)

    return mi_y - mi_z


def is_more_capable(mu, kappa, atol=1e-6):
    """
    Check whether ``mu`` is more capable than ``kappa``.

    ``mu ⊒_mc kappa`` iff ``I(S;Z) >= I(S;Y)`` for every input
    distribution ``P(S)`` (Definition 8 in [2]).

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.
    atol : float
        Tolerance: the order holds if max ``I(S;Y)-I(S;Z)`` <= atol.
        Defaults to ``1e-6``, comfortably above the residual noise of the
        non-convex multistart maximization and well below genuine order
        violations.

    Returns
    -------
    bool
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    n_s = mu.shape[0]

    def neg_gap(logits):
        pi_s = _softmax(logits)
        return -_mutual_info_gap(pi_s, mu, kappa)

    best = _multistart_simplex_opt(neg_gap, n_s, nstarts=10)
    return best <= atol


# ── Less noisy order ───────────────────────────────────────────────────────

# Smallest probability in the sampled input distributions.
_FLOOR = 1e-9

# Normalized curvature above -_FLAT counts as flat.  It is well above the
# rounding noise left by the ridge in ``_curvature``, and downward curvature
# that weak cannot produce a violation of any consequence.
_FLAT = 1e-6

# Fractions of the largest feasible steps tried when splitting a
# distribution: a coarse set for every sampled point, a fine one for the
# points where the curvature is most negative.
_COARSE_STEPS = (0.25, 0.5, 1.0)
_FINE_STEPS = (1e-3, 3e-3, 0.01, 0.03, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0)


def _simplex_grid(n, m):
    """Every distribution on ``n`` points whose probabilities are multiples of ``1/m``."""
    rows = [np.diff((-1, *bars, m + n - 1)) - 1 for bars in combinations(range(m + n - 1), n - 1)]
    return np.array(rows, dtype=float) / m


def _less_noisy_candidates(n_s):
    """
    Input distributions at which to probe the curvature of
    ``I(S;Y) - I(S;Z)``: random points, half of them close to the boundary,
    a grid for three to five inputs, and points along every edge crowding
    toward both ends.  On an edge the channels act as binary-input
    channels, which can fail the order only very close to a vertex.
    """
    rng = np.random.default_rng(0)
    points = [rng.dirichlet(np.full(n_s, alpha), size=250) for alpha in (0.5, 0.15)]
    resolution = {3: 40, 4: 16, 5: 10}.get(n_s)
    if resolution is not None:
        points.append(_simplex_grid(n_s, resolution))
    x = np.logspace(-7, np.log10(0.5), 40)
    x = np.concatenate([x, 1 - x[-2::-1]])
    for i, j in combinations(range(n_s), 2):
        edge = np.zeros((len(x), n_s))
        edge[:, i] = 1 - x
        edge[:, j] = x
        points.append(edge)
    return (1 - n_s * _FLOOR) * np.vstack(points) + _FLOOR


def _curvature(pi_s, mu, kappa):
    """
    The most negative curvature of ``I(S;Y) - I(S;Z)`` at ``pi_s``, with
    its direction.

    Along a direction ``d`` with ``sum(d) = 0`` the second derivative is
    ``d^T (M_mu - M_kappa) d``, where ``M_W = W diag(pi_s W)^{-1} W^T``
    (Proposition 8 in [10]).  It is divided by ``d^T (M_mu + M_kappa) d``,
    which keeps it in ``[-1, 1]``.  Near the boundary of the simplex
    ``M_W`` blows up, so both forms are evaluated in the coordinates
    ``d = sqrt(pi_s) * e`` with ``e`` orthogonal to ``sqrt(pi_s)``, where
    ``M_W`` becomes ``B_W B_W^T`` with
    ``B_W = diag(sqrt(pi_s)) W diag(pi_s W)^{-1/2}``, whose entries are at
    most 1.  A small ridge damps the directions that neither channel
    distinguishes, where both forms nearly vanish and rounding would decide
    the sign of their ratio.
    """
    sqrt_p = np.sqrt(pi_s)
    basis = null_space(sqrt_p[None, :])

    def form(channel):
        p_out = pi_s @ channel
        seen = p_out > 0
        b = basis.T @ (sqrt_p[:, None] * channel[:, seen] / np.sqrt(p_out[seen]))
        return b @ b.T

    form_mu, form_kappa = form(mu), form(kappa)
    try:
        values, vectors = eigh(form_mu - form_kappa, form_mu + form_kappa + 1e-9 * np.eye(len(form_mu)))
    except np.linalg.LinAlgError:
        return 1.0, None
    direction = sqrt_p * (basis @ vectors[:, 0])
    return values[0], direction / np.abs(direction).max()


def _best_split(pi_s, direction, split_gap, steps):
    """
    The best split ``pi_s = lam p1 + (1 - lam) p2`` with ``p1 = pi_s + a d``
    and ``p2 = pi_s - b d``, trying ``steps`` as fractions of the largest
    feasible ``a`` and ``b``.  Returns the gap and ``(p1, p2, lam)``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        a_max = np.min(np.where(direction < 0, pi_s / -direction, np.inf))
        b_max = np.min(np.where(direction > 0, pi_s / direction, np.inf))
    best_gap, best = -np.inf, None
    for a in a_max * np.asarray(steps):
        for b in b_max * np.asarray(steps):
            p1 = np.clip(pi_s + a * direction, 0.0, None)
            p2 = np.clip(pi_s - b * direction, 0.0, None)
            split = (p1 / p1.sum(), p2 / p2.sum(), b / (a + b))
            gap = split_gap(*split)
            if gap > best_gap:
                best_gap, best = gap, split
    return best_gap, best


def _refine_split(p1, p2, lam, split_gap):
    """Locally maximize ``split_gap`` over ``p1``, ``p2`` and ``lam``, starting from the given split."""
    n = len(p1)
    with np.errstate(divide="ignore"):
        x0 = np.concatenate([np.log(p1), np.log(p2), [np.log(lam) - np.log1p(-lam)]])
    x0 = np.clip(x0, -20.0, 20.0)

    def neg_gap(x):
        return -split_gap(_softmax(x[:n]), _softmax(x[n:-1]), 1.0 / (1.0 + np.exp(-x[-1])))

    res = minimize(neg_gap, x0, method="L-BFGS-B", bounds=[(-20.0, 20.0)] * (2 * n + 1), options={"maxiter": 500})
    return -res.fun


def _less_noisy_violation(mu, kappa, atol):
    """
    Search for a binary ``U`` with ``I(U;Y) - I(U;Z) > atol``, returning the
    largest gap found, or the first that exceeds ``atol``.
    """
    n_s = mu.shape[0]
    if n_s < 2:
        return 0.0

    def gap(pi_s):
        return _mi_joint(pi_s[:, None] * kappa) - _mi_joint(pi_s[:, None] * mu)

    def split_gap(p1, p2, lam):
        # I(U;Y) - I(U;Z) for P(U=0) = lam, P(S|U=0) = p1 and P(S|U=1) = p2.
        return gap(lam * p1 + (1 - lam) * p2) - lam * gap(p1) - (1 - lam) * gap(p2)

    def curvature(pi_s):
        return _curvature(pi_s, mu, kappa)

    points = _less_noisy_candidates(n_s)
    probes = [curvature(pi_s) for pi_s in points]
    values = np.array([value for value, _ in probes])
    order = np.argsort(values)
    best = 0.0

    def improve(split):
        nonlocal best
        best = max(best, split_gap(*split))
        if best <= atol:
            best = max(best, _refine_split(*split, split_gap))
        return best > atol

    # Split every point where the function curves down, most negative
    # first, and refine the best few splits: this finds failures that
    # span much of the simplex.
    coarse = []
    for k in order[values[order] < -_FLAT]:
        found, split = _best_split(points[k], probes[k][1], split_gap, _COARSE_STEPS)
        if found > atol:
            return found
        coarse.append((found, split))
    coarse.sort(key=lambda item: -item[0])
    for found, split in coarse[:3]:
        if found > 0 and improve(split):
            return best

    # Descend the curvature from the most negative points, whatever their
    # sign, and split finely where it ends up negative: this finds failures
    # confined to a small region, such as a sliver near a vertex.
    for k in order[:4]:
        x0 = np.clip(np.log(points[k]), -12.0, 12.0)
        res = minimize(lambda x: curvature(_softmax(x))[0], x0, method="L-BFGS-B", bounds=[(-12.0, 12.0)] * n_s)
        pi_s = _softmax(res.x)
        value, direction = curvature(pi_s)
        if value < -_FLAT:
            found, split = _best_split(pi_s, direction, split_gap, _FINE_STEPS)
            if split is not None and improve(split):
                return best
    return best


def is_less_noisy(mu, kappa, atol=1e-6):
    """
    Check whether ``mu`` is less noisy than ``kappa``.

    ``mu ⊒_ln kappa`` iff ``I(U;Z) >= I(U;Y)`` for every ``P(U,S)``
    with ``U-S-YZ`` Markov (Definition 9 in [2]).  Equivalently,
    ``I(S;Z) - I(S;Y)`` is concave in ``P(S)`` for the fixed channels
    (Theorem 2 in [9]; see also [5, Eq. after Definition 9]): ``I(U;Y) -
    I(U;Z)`` is the amount by which ``I(S;Y) - I(S;Z)`` at ``P(S)`` exceeds
    its average over the conditionals ``P(S|U=u)``.

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.
    atol : float
        Tolerance: the order holds if max ``I(U;Y)-I(U;Z)`` <= atol, in nats
        (default ``1e-6``; see :func:`is_more_capable`).

    Returns
    -------
    bool

    Notes
    -----
    Less noisy implies more capable (Proposition 3 in [2]), which is checked
    first.  The search then looks for a binary ``U`` that violates the order.
    One exists exactly where ``I(S;Y) - I(S;Z)`` curves down, that is, at
    an input distribution ``P(S)`` where
    ``d^T (M_mu - M_kappa) d < 0`` for a direction ``d`` with
    ``sum(d) = 0``, writing ``M_W = W diag(P(S) W)^{-1} W^T`` (Proposition
    8 in [10]).  The curvature is probed over the simplex and along its
    edges, where a failure can be confined to a sliver next to a vertex;
    input distributions where it is negative are split along the most
    negative direction, and the best splits are refined.

    ``False`` is reliable: a ``U`` violating the order by more than
    ``atol`` was found.  ``True`` means that none was found.
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    if not is_more_capable(mu, kappa, atol=atol):
        return False
    return bool(_less_noisy_violation(mu, kappa, atol) <= atol)


# ── Essentially less noisy and essentially more capable orders ────────────


def _same_columns(a, b, atol):
    """Whether the columns of ``b`` are a permutation of the columns of ``a``."""
    unused = list(range(b.shape[1]))
    for col in a.T:
        match = next((k for k in unused if np.allclose(col, b[:, k], rtol=0.0, atol=atol)), None)
        if match is None:
            return False
        unused.remove(match)
    return True


def _is_c_symmetric(channel, atol=1e-9):
    """
    Whether ``channel`` is c-symmetric (Definition 4 in [6]): shifting the
    inputs cyclically by any amount permutes the outputs.
    """
    n_s = channel.shape[0]
    return all(_same_columns(channel, np.roll(channel, -j, axis=0), atol) for j in range(1, n_s))


def _sufficient_class(mu, kappa, sufficient_class):
    """
    Validate ``sufficient_class`` as rows of input distributions, or supply
    the uniform distribution when both channels are c-symmetric (Lemma 1
    in [6]).
    """
    n_s = mu.shape[0]
    if kappa.shape[0] != n_s:
        raise ditException("Channels must share the same input alphabet")
    if sufficient_class is None:
        if not (_is_c_symmetric(mu) and _is_c_symmetric(kappa)):
            raise ditException(
                "Pass a sufficient class of input distributions: the uniform "
                "distribution is only known to be one when both channels are "
                "c-symmetric"
            )
        return np.full((1, n_s), 1.0 / n_s)
    cls = np.atleast_2d(np.asarray(sufficient_class, dtype=float))
    if (
        cls.ndim != 2
        or cls.shape[0] == 0
        or cls.shape[1] != n_s
        or not np.all(np.isfinite(cls))
        or np.any(cls < 0)
        or not np.allclose(cls.sum(axis=1), 1.0, rtol=0.0, atol=1e-9)
    ):
        raise ditException(f"sufficient_class must hold one or more distributions over the {n_s} inputs, one per row")
    return cls


def _mi_joint(joint):
    """Mutual information (nats) between the row and column of a joint pmf."""
    p_row = joint.sum(axis=1, keepdims=True)
    p_col = joint.sum(axis=0, keepdims=True)
    mask = joint > 0
    # Logs of each factor rather than of joint / (p_row p_col), whose
    # denominator can underflow; both marginals are >= joint > 0 on the mask.
    log_ratio = (
        np.log(joint[mask])
        - np.log(np.broadcast_to(p_row, joint.shape)[mask])
        - np.log(np.broadcast_to(p_col, joint.shape)[mask])
    )
    return float(np.sum(joint[mask] * log_ratio))


def _max_auxiliary_gap(pi_s, mu, kappa, niter):
    """
    Maximize ``I(U;Y) - I(U;Z)`` over channels ``P(U|S)`` with the input
    distribution fixed at ``pi_s``.

    Only inputs in the support of ``pi_s`` matter, and ``|U|`` equal to the
    support size suffices by Caratheodory's theorem.
    """
    support = pi_s > 0
    p_s = pi_s[support] / pi_s[support].sum()
    mu_s = mu[support]
    kappa_s = kappa[support]
    n = len(p_s)
    if n < 2:
        return 0.0

    def neg_gap(params):
        logits = params.reshape(n, n)
        p_u_given_s = np.exp(logits - logits.max(axis=1, keepdims=True))
        p_u_given_s /= p_u_given_s.sum(axis=1, keepdims=True)
        p_us = (p_s[:, None] * p_u_given_s).T
        return -(_mi_joint(p_us @ kappa_s) - _mi_joint(p_us @ mu_s))

    rng = np.random.default_rng(0)
    starts = [10.0 * np.eye(n)] + [2.0 * rng.standard_normal((n, n)) for _ in range(niter)]
    best = 0.0
    for x0 in starts:
        res = minimize(neg_gap, x0.ravel(), method="L-BFGS-B", options={"maxiter": 500})
        best = max(best, -res.fun)
    return best


def is_essentially_less_noisy(mu, kappa, sufficient_class=None, atol=1e-6, niter=None):
    """
    Check whether ``mu`` is essentially less noisy than ``kappa``.

    ``mu`` is essentially less noisy than ``kappa`` if, for some sufficient
    class of input distributions, ``I(U;Z) >= I(U;Y)`` for every
    ``U-S-YZ`` whose input distribution ``P(S)`` is in the class
    (Definition 2 in [6]).  A class is *sufficient* for the broadcast
    channel with components ``mu`` and ``kappa`` when, for every
    ``(U, V, S)``, some ``(U', V', S')`` with ``P(S')`` in the class does at
    least as well on each of ``I(U;Y)``, ``I(V;Y)``, ``I(S;Y|U)``,
    ``I(S;Y|V)`` and ``I(S;Y)``, and on the same terms with ``Z`` for ``Y``
    (Definition 1 in [6]).  The order is what superposition coding needs:
    less noisy implies essentially less noisy, but essentially less noisy
    implies neither more capable nor essentially more capable (Claim 2 in
    [6]).

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.
    sufficient_class : array_like, optional
        Input distributions forming a sufficient class, one per row.
        Sufficiency is not checked.  If omitted, both channels must be
        c-symmetric (shifting the inputs cyclically permutes the outputs,
        as for binary symmetric and binary erasure channels), and the
        uniform distribution, which is then a sufficient class (Lemma 1 in
        [6]), is used.
    atol : float
        Tolerance: the order holds if max ``I(U;Y)-I(U;Z)`` <= atol
        (default ``1e-6``; see :func:`is_more_capable`).
    niter : int, optional
        Number of random restarts per input distribution.  Defaults to
        ``10``.

    Returns
    -------
    bool

    Raises
    ------
    ditException
        If the channels have different input alphabets, if
        ``sufficient_class`` is not a set of input distributions, or if it
        is omitted and the channels are not both c-symmetric.

    Notes
    -----
    For each distribution in the class, ``I(U;Y) - I(U;Z)`` is maximized
    over ``P(U|S)`` by multistart search.  As with :func:`is_less_noisy`,
    ``False`` is reliable (a violating ``U`` was found) while ``True``
    means that none was found.

    A ``False`` holds only for the class tested.  Every sufficient class
    contains any input distribution that uniquely achieves the capacity of
    either channel, so for a nontrivial binary symmetric channel paired
    with a binary erasure channel the default test settles the order:
    ``BSC(p)`` is essentially less noisy than ``BEC(e)`` exactly when
    ``e >= h(p)`` (Claim 4 in [6]).  More generally, among binary-input
    output-symmetric channels with a common capacity, ``mu`` is more capable
    than ``kappa`` exactly when ``kappa`` is essentially less noisy than
    ``mu`` [7].
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    cls = _sufficient_class(mu, kappa, sufficient_class)
    niter = 10 if niter is None else niter
    return all(_max_auxiliary_gap(pi_s, mu, kappa, niter) <= atol for pi_s in cls)


def is_essentially_more_capable(mu, kappa, sufficient_class=None, atol=1e-6):
    """
    Check whether ``mu`` is essentially more capable than ``kappa``.

    ``mu`` is essentially more capable than ``kappa`` if, for some
    sufficient class of input distributions (see
    :func:`is_essentially_less_noisy`), ``I(S;Z|U) >= I(S;Y|U)`` for every
    ``U-S-YZ`` whose input distribution ``P(S)`` is in the class
    (Definition 3 in [6]).  More capable implies essentially more capable
    but not conversely, and essentially more capable does not imply
    essentially less noisy (Claim 2 in [6]).

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.
    sufficient_class : array_like, optional
        Input distributions forming a sufficient class, one per row, as in
        :func:`is_essentially_less_noisy`.  Sufficiency is not checked.
        Defaults to the uniform distribution when both channels are
        c-symmetric.
    atol : float
        Tolerance passed to :func:`is_more_capable`.

    Returns
    -------
    bool

    Raises
    ------
    ditException
        As for :func:`is_essentially_less_noisy`.

    Notes
    -----
    For a fixed input distribution, the condition holds for every ``U``
    exactly when ``mu`` is more capable than ``kappa`` on the inputs in its
    support: the components ``P(S|U=u)`` are supported there, and any
    distribution on those inputs is one component of a decomposition whose
    other components are point masses, for which both sides vanish.  The
    check therefore runs :func:`is_more_capable` on each support in the
    class.  A class containing a distribution of full support, such as the
    default uniform distribution, makes the order coincide with more
    capable; Kim, Nachman and El Gamal note that this is always the case
    for binary inputs [8].
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    cls = _sufficient_class(mu, kappa, sufficient_class)
    supports = {tuple(np.flatnonzero(pi_s > 0)) for pi_s in cls}
    return all(
        len(support) < 2 or is_more_capable(mu[list(support)], kappa[list(support)], atol=atol)
        for support in sorted(supports)
    )


# ── Shannon inclusion order ────────────────────────────────────────────────


def is_shannon_included(mu, kappa, atol=1e-8, niter=None, max_vars=20_000):
    """
    Check whether ``mu`` includes ``kappa`` in the Shannon sense.

    ``mu ⊒_inc kappa`` iff there exists ``chi`` in the set ``Sigma``
    (convex hull of product pre/post-channels) such that
    ``kappa = chi ∘_s mu`` (Definition 6, Proposition 1 in [4]).

    The channels may have *different* input/output alphabets.

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``, shape ``(|S|, |Z|)``.
    kappa : array_like
        Channel ``P(Y|S')``, shape ``(|S'|, |Y|)``.
    atol : float
        Threshold below which the inclusion is declared: on the Shannon
        deficiency when it is computed exactly, and on the squared residual
        of the heuristic search otherwise.
    niter : int, optional
        Number of random restarts of the heuristic search. Defaults to
        ``20``.
    max_vars : int
        Largest Shannon deficiency linear program to solve exactly (see
        :func:`~dit.channelorder.shannon_deficiency`); larger pairs of
        channels use the heuristic search.

    Returns
    -------
    bool

    Notes
    -----
    When the linear program behind
    :func:`~dit.channelorder.shannon_deficiency` has at most ``max_vars``
    mixture variables, as it does for any two channels with at most four
    inputs and four outputs, the inclusion is decided exactly: it holds iff
    the Shannon deficiency is at most ``atol``.  Larger channels fall back to
    a **heuristic** non-convex search, for which ``True`` is reliable but
    ``False`` may be a false negative.

    When ``|S'| == |S|``, the Blackwell order implies Shannon inclusion,
    so :func:`is_output_degraded` is tried first as a fast path.
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    n_s, n_z = mu.shape
    n_sp, n_y = kappa.shape

    if niter is None:
        niter = 20

    # Fast path: if same input alphabet, Blackwell order is sufficient
    if n_sp == n_s and is_output_degraded(mu, kappa, atol=atol):
        return True

    size, _ = _shannon_lp_size(mu, kappa)
    if size <= max_vars:
        return _shannon_deficiency_lp(mu, kappa) <= atol

    # By Caratheodory, k <= n_sp * n_z * n_s * n_y + 1
    k = min(n_sp * n_z * n_s * n_y + 1, 30)  # cap for tractability

    def residual(params):
        # params layout:
        #   k-1 logits for g (weights)
        #   k * n_sp * n_s logits for alpha_i  (pre-channels, rows of size n_s)
        #   k * n_z * n_y logits for beta_i   (post-channels, rows of size n_y)
        offset = 0
        g = _softmax(params[offset : offset + k])
        offset += k

        alpha = np.zeros((k, n_sp, n_s))
        for i in range(k):
            for sp in range(n_sp):
                alpha[i, sp] = _softmax(params[offset : offset + n_s])
                offset += n_s

        beta = np.zeros((k, n_z, n_y))
        for i in range(k):
            for z in range(n_z):
                beta[i, z] = _softmax(params[offset : offset + n_y])
                offset += n_y

        # kappa_hat[sp, y] = Σ_i g[i] Σ_{s,z} beta_i[z,y] mu[s,z] alpha_i[sp,s]
        kappa_hat = np.zeros((n_sp, n_y))
        for i in range(k):
            # alpha_i @ mu: shape (n_sp, n_z) -- intermediate channel
            inter = alpha[i] @ mu  # (n_sp, n_z)
            # inter @ beta_i: shape (n_sp, n_y)
            kappa_hat += g[i] * (inter @ beta[i])

        return np.sum((kappa_hat - kappa) ** 2)

    n_params = k + k * n_sp * n_s + k * n_z * n_y

    best_res = np.inf
    rng = np.random.default_rng(0)
    for _ in range(niter):
        x0 = rng.standard_normal(n_params) * 0.3
        res = minimize(residual, x0, method="L-BFGS-B", options={"maxiter": 500})
        if res.fun < best_res:
            best_res = res.fun
        if best_res < atol:
            return True

    return best_res < atol


# ── Joint-distribution convenience ─────────────────────────────────────────


def blackwell_order_joint(dist, S, Y, Z):
    """
    Check the Blackwell order from a joint distribution.

    Returns ``True`` if ``P(Z|S) ⊒ P(Y|S)`` (i.e. ``Z`` is at least as
    informative about ``S`` as ``Y``).

    Parameters
    ----------
    dist : Distribution
        A joint distribution over ``(S, Y, Z)``.
    S : list
        Indices/names of the input variable(s).
    Y : list
        Indices/names of the first output.
    Z : list
        Indices/names of the second output.

    Returns
    -------
    bool
    """
    kappa, mu, _ = channels_from_joint(dist, S, Y, Z)
    return is_output_degraded(mu, kappa)


# ── Internal helpers ───────────────────────────────────────────────────────


def _softmax(logits):
    """Numerically stable softmax."""
    x = np.asarray(logits, dtype=float)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _multistart_simplex_opt(neg_func, n, nstarts=10):
    """
    Maximize ``-neg_func(logits)`` over the probability simplex via
    multiple random starts, returning the best (most positive) value
    of ``-neg_func``.
    """
    best = np.inf
    rng = np.random.default_rng(0)
    for _ in range(nstarts):
        x0 = rng.standard_normal(n) * 0.5
        res = minimize(neg_func, x0, method="L-BFGS-B", options={"maxiter": 500})
        if res.fun < best:
            best = res.fun
    return -best

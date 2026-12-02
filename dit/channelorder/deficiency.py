"""
Le Cam, Shannon and KL deficiencies between channels.

These quantities measure how far two channels are from being
comparable in the Blackwell (output-degraded), Shannon inclusion, or
input-degraded orders.

References
----------
.. [1] Le Cam, L. "Sufficiency and approximate sufficiency."
       Ann. Math. Stat. 35, 1419–1455, 1964.
.. [2] Raginsky, M. "Shannon meets Blackwell and Le Cam." IEEE ISIT, 2011.
.. [3] Banerjee, P. K. et al. "Unique informations and deficiencies."
       Allerton Conference, 2018.
.. [4] Banerjee, P. K. "Unique Information Through the Lens of Channel
       Ordering." Entropy 27, 29, 2025.
"""

from itertools import product

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize

from ..exceptions import ditException
from ._utils import channel_matrix, channels_from_joint

__all__ = (
    "le_cam_deficiency",
    "le_cam_distance",
    "output_kl_deficiency",
    "shannon_deficiency",
    "weighted_input_kl_deficiency",
    "weighted_le_cam_deficiency",
    "weighted_output_kl_deficiency",
    "weighted_output_kl_deficiency_joint",
)


# ── Le Cam (TV) deficiencies ───────────────────────────────────────────────


def le_cam_deficiency(mu, kappa):
    r"""
    Le Cam deficiency of ``mu`` with respect to ``kappa``.

    .. math::
        \delta(\mu, \kappa)
            = \inf_{\lambda \in \mathcal{M}(Z;Y)}
              \sup_{s \in S}
              \|\lambda \circ \mu_s - \kappa_s\|_{\mathrm{TV}}

    Equals zero iff ``mu`` output-degrades to ``kappa`` (Blackwell order).

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``, shape ``(|S|, |Z|)``.
    kappa : array_like
        Channel ``P(Y|S)``, shape ``(|S|, |Y|)``.

    Returns
    -------
    float
        Non-negative deficiency value.

    Notes
    -----
    Formulated as a linear program with variables ``lambda(y|z)``
    and ``epsilon`` (the worst-case TV distance).
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    n_s, n_z = mu.shape
    _, n_y = kappa.shape

    # Variables: [lambda(z=0,y=0), ..., lambda(z=n_z-1,y=n_y-1), epsilon,
    #             t_plus(s=0,y=0), ..., t_plus(s=n_s-1,y=n_y-1)]
    # where t_plus[s,y] >= |Σ_z lambda(y|z)mu_s(z) - kappa_s(y)|.
    # TV(s) = 0.5 * Σ_y (t_plus) <= epsilon.

    n_lam = n_z * n_y
    n_t = n_s * n_y
    n_vars = n_lam + 1 + n_t  # lambda, epsilon, t_plus

    idx_lam = lambda z, y: z * n_y + y  # noqa: E731
    idx_eps = n_lam
    idx_t = lambda s, y: n_lam + 1 + s * n_y + y  # noqa: E731

    c = np.zeros(n_vars)
    c[idx_eps] = 1.0  # minimize epsilon

    # Inequality constraints: A_ub @ x <= b_ub
    rows_ub = []
    b_ub_list = []

    # For each (s, y):
    #   Σ_z lambda(y|z) mu_s(z) - kappa_s(y) <= t[s,y]
    #   -(Σ_z lambda(y|z) mu_s(z) - kappa_s(y)) <= t[s,y]
    for s in range(n_s):
        for y in range(n_y):
            # diff <= t
            row = np.zeros(n_vars)
            for z in range(n_z):
                row[idx_lam(z, y)] = mu[s, z]
            row[idx_t(s, y)] = -1.0
            rows_ub.append(row)
            b_ub_list.append(kappa[s, y])

            # -diff <= t
            row2 = np.zeros(n_vars)
            for z in range(n_z):
                row2[idx_lam(z, y)] = -mu[s, z]
            row2[idx_t(s, y)] = -1.0
            rows_ub.append(row2)
            b_ub_list.append(-kappa[s, y])

    # For each s: 0.5 * Σ_y t[s,y] <= epsilon
    for s in range(n_s):
        row = np.zeros(n_vars)
        for y in range(n_y):
            row[idx_t(s, y)] = 0.5
        row[idx_eps] = -1.0
        rows_ub.append(row)
        b_ub_list.append(0.0)

    A_ub = np.array(rows_ub)
    b_ub = np.array(b_ub_list)

    # Equality: for each z, Σ_y lambda(y|z) = 1
    A_eq = np.zeros((n_z, n_vars))
    b_eq = np.ones(n_z)
    for z in range(n_z):
        for y in range(n_y):
            A_eq[z, idx_lam(z, y)] = 1.0

    bounds = [(0, None)] * n_lam + [(0, None)] + [(0, None)] * n_t

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if res.success:
        return max(0.0, res.fun)
    return np.inf  # pragma: no cover


def weighted_le_cam_deficiency(mu, kappa, pi):
    r"""
    Weighted Le Cam deficiency of ``mu`` w.r.t. ``kappa``.

    .. math::
        \delta_\pi(\mu, \kappa)
            = \inf_{\lambda} \mathbb{E}_{s \sim \pi}
              \|\lambda \circ \mu_s - \kappa_s\|_{\mathrm{TV}}

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``, shape ``(|S|, |Z|)``.
    kappa : array_like
        Channel ``P(Y|S)``, shape ``(|S|, |Y|)``.
    pi : array_like
        Input marginal ``P(S)``, length ``|S|``.

    Returns
    -------
    float
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    pi = np.asarray(pi, dtype=float)
    n_s, n_z = mu.shape
    _, n_y = kappa.shape

    n_lam = n_z * n_y
    n_t = n_s * n_y
    n_vars = n_lam + n_t

    idx_lam = lambda z, y: z * n_y + y  # noqa: E731
    idx_t = lambda s, y: n_lam + s * n_y + y  # noqa: E731

    # Minimize Σ_s pi(s) * 0.5 * Σ_y t[s,y]
    c = np.zeros(n_vars)
    for s in range(n_s):
        for y in range(n_y):
            c[idx_t(s, y)] = 0.5 * pi[s]

    rows_ub = []
    b_ub_list = []

    for s in range(n_s):
        for y in range(n_y):
            row = np.zeros(n_vars)
            for z in range(n_z):
                row[idx_lam(z, y)] = mu[s, z]
            row[idx_t(s, y)] = -1.0
            rows_ub.append(row)
            b_ub_list.append(kappa[s, y])

            row2 = np.zeros(n_vars)
            for z in range(n_z):
                row2[idx_lam(z, y)] = -mu[s, z]
            row2[idx_t(s, y)] = -1.0
            rows_ub.append(row2)
            b_ub_list.append(-kappa[s, y])

    A_ub = np.array(rows_ub) if rows_ub else None
    b_ub = np.array(b_ub_list) if b_ub_list else None

    A_eq = np.zeros((n_z, n_vars))
    b_eq = np.ones(n_z)
    for z in range(n_z):
        for y in range(n_y):
            A_eq[z, idx_lam(z, y)] = 1.0

    bounds = [(0, None)] * n_lam + [(0, None)] * n_t

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if res.success:
        return max(0.0, res.fun)
    return np.inf  # pragma: no cover


# ── Le Cam distance (pseudometric) ────────────────────────────────────────


def le_cam_distance(mu, kappa):
    r"""
    Le Cam distance between ``mu`` and ``kappa``.

    .. math::
        \Delta(\mu, \kappa)
            = \max\bigl(\delta(\mu, \kappa),\; \delta(\kappa, \mu)\bigr)

    This is a pseudometric on channels with a common input alphabet.

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.

    Returns
    -------
    float
    """
    return max(le_cam_deficiency(mu, kappa), le_cam_deficiency(kappa, mu))


# ── Shannon deficiency ─────────────────────────────────────────────────────


def _shannon_lp_size(mu, kappa):
    """
    Number of mixture variables in the Shannon deficiency LP: one block per
    deterministic pre-processing (``|S|^|S'|`` blocks with a free
    post-processing) or per deterministic post-processing (``|Y|^|Z|``
    blocks with a free pre-processing), whichever is smaller.
    """
    n_s, n_z = mu.shape
    n_sp, n_y = kappa.shape
    size_pre = n_s**n_sp * (n_z * n_y + 1)
    size_post = n_y**n_z * (n_sp * n_s + 1)
    return min(size_pre, size_post), size_pre <= size_post


def _shannon_deficiency_lp(mu, kappa):
    """
    Solve the Shannon deficiency LP for channel matrices ``mu`` and ``kappa``.

    A mixture of pre-/post-processing pairs can take one factor of each pair
    deterministic, and the other then enters linearly.  Each block ``b`` has
    a free stochastic factor scaled by its mixture weight ``g_b``, written
    as a nonnegative matrix whose rows sum to ``g_b``, so the mixture
    ``sum_b C_b x_b`` is linear in the stacked variables.
    """
    n_s, n_z = mu.shape
    n_sp, n_y = kappa.shape
    _, enumerate_pre = _shannon_lp_size(mu, kappa)

    if enumerate_pre:
        # Block t: kappa_hat = mu[t] @ M with mu[t] the rows t(s'), M (n_z, n_y).
        coefs = [sparse.kron(mu[list(t)], sparse.eye(n_y)) for t in product(range(n_s), repeat=n_sp)]
        sums = sparse.kron(sparse.eye(n_z), np.ones((1, n_y)))
    else:
        # Block f: kappa_hat = N @ (mu merged by f), with N (n_sp, n_s).
        eye_y = np.eye(n_y)
        coefs = [sparse.kron(sparse.eye(n_sp), (mu @ eye_y[list(f)]).T) for f in product(range(n_y), repeat=n_z)]
        sums = sparse.kron(sparse.eye(n_sp), np.ones((1, n_s)))

    n_blocks = len(coefs)
    n_free = coefs[0].shape[1]
    n_rows = sums.shape[0]
    n_t = n_sp * n_y
    n_mix = n_blocks * n_free
    idx_eps = n_mix + n_blocks
    n_vars = idx_eps + 1 + n_t

    # Variables: [x_1, ..., x_B, g_1, ..., g_B, epsilon, t(s', y)].
    c = np.zeros(n_vars)
    c[idx_eps] = 1.0

    mix = sparse.hstack(coefs)
    zeros_g = sparse.csr_matrix((n_t, n_blocks + 1))
    eye_t = sparse.eye(n_t)
    tv_rows = sparse.hstack(
        [
            sparse.csr_matrix((n_sp, n_mix + n_blocks)),
            -np.ones((n_sp, 1)),
            sparse.kron(sparse.eye(n_sp), 0.5 * np.ones((1, n_y))),
        ]
    )
    A_ub = sparse.vstack(
        [
            sparse.hstack([mix, zeros_g, -eye_t]),  # mixture - kappa <= t
            sparse.hstack([-mix, zeros_g, -eye_t]),  # kappa - mixture <= t
            tv_rows,  # 0.5 * sum_y t(s', y) <= epsilon
        ]
    ).tocsr()
    b_ub = np.concatenate([kappa.ravel(), -kappa.ravel(), np.zeros(n_sp)])

    A_eq = sparse.vstack(
        [
            sparse.hstack(
                [
                    sparse.block_diag([sums] * n_blocks),
                    sparse.kron(sparse.eye(n_blocks), -np.ones((n_rows, 1))),
                    sparse.csr_matrix((n_blocks * n_rows, 1 + n_t)),
                ]
            ),
            sparse.hstack(
                [
                    sparse.csr_matrix((1, n_mix)),
                    np.ones((1, n_blocks)),
                    sparse.csr_matrix((1, 1 + n_t)),
                ]
            ),
        ]
    ).tocsr()
    b_eq = np.zeros(A_eq.shape[0])
    b_eq[-1] = 1.0

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs-ipm")

    if res.success:
        return max(0.0, res.fun)
    raise ditException(f"Shannon deficiency LP failed: {res.message}")  # pragma: no cover


def shannon_deficiency(mu, kappa, max_vars=20_000):
    r"""
    Shannon deficiency of ``mu`` with respect to ``kappa``.

    .. math::
        \delta_S(\mu, \kappa)
            = \inf_{\pi, (\alpha_i, \beta_i)}
              \sup_{s' \in S'}
              \Bigl\| \sum_i \pi_i\, (\alpha_i \mu \beta_i)_{s'}
                     - \kappa_{s'} \Bigr\|_{\mathrm{TV}},

    the infimum running over finite mixtures of a pre-processing
    ``alpha_i`` from ``kappa``'s inputs to ``mu``'s and a post-processing
    ``beta_i`` from ``mu``'s outputs to ``kappa``'s [2].  It is zero exactly
    when ``mu`` includes ``kappa`` in Shannon's sense (see
    :func:`~dit.channelorder.is_shannon_included`), and any code for
    ``kappa`` with maximal error probability ``eps`` yields a code for
    ``mu`` of the same size with maximal error probability at most
    ``eps + shannon_deficiency(mu, kappa)`` (Theorem 1 in [2]).  Unlike
    the Le Cam deficiency, the channels may have different input
    alphabets; when they share one, the Shannon deficiency is at most the
    Le Cam deficiency.

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``, shape ``(|S|, |Z|)``.
    kappa : array_like
        Channel ``P(Y|S')``, shape ``(|S'|, |Y|)``.
    max_vars : int
        Largest number of mixture variables to accept (see Notes).  The
        default admits, for example, any pair of channels with at most four
        inputs and four outputs; two channels with five inputs and five
        outputs need about ``81000`` variables and take seconds.

    Returns
    -------
    float
        A value in ``[0, 1]``.

    Raises
    ------
    ditException
        If the linear program would need more than ``max_vars`` mixture
        variables.

    Notes
    -----
    The mixture can be taken over pairs in which one factor is
    deterministic, and then the other factor enters linearly, so the
    deficiency is the value of a linear program with one block per
    deterministic pre-processing (``|S|^|S'|`` blocks of
    ``|Z| |Y| + 1`` variables) or per deterministic post-processing
    (``|Y|^|Z|`` blocks of ``|S'| |S| + 1`` variables), whichever is
    smaller.  The result is exact, but the size grows exponentially in the
    alphabets.
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    size, _ = _shannon_lp_size(mu, kappa)
    if size > max_vars:
        raise ditException(f"The Shannon deficiency LP needs {size} mixture variables, more than max_vars={max_vars}")
    return _shannon_deficiency_lp(mu, kappa)


# ── KL deficiencies ───────────────────────────────────────────────────────


def _kl_divergence_vec(p, q):
    """
    D(p || q) in bits for probability vectors, returning +inf when needed.

    Uses base-2 logarithms to match dit's bit convention; this is what makes
    the Pinsker bound ``TV <= sqrt(ln(2)/2 * D)`` hold (that constant is the
    base-2 form of Pinsker's inequality).
    """
    eps = 1e-300
    result = 0.0
    for i in range(len(p)):
        if p[i] > eps:
            if q[i] < eps:
                return np.inf
            result += p[i] * np.log2(p[i] / q[i])
    return result


def output_kl_deficiency(mu, kappa):
    r"""
    Output KL deficiency of ``mu`` with respect to ``kappa``.

    .. math::
        \delta_o(\mu, \kappa)
            = \inf_{\lambda \in \mathcal{M}(Z;Y)}
              \sup_{s \in S}
              D(\kappa_s \| \lambda \circ \mu_s)

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``, shape ``(|S|, |Z|)``.
    kappa : array_like
        Channel ``P(Y|S)``, shape ``(|S|, |Y|)``.

    Returns
    -------
    float

    Notes
    -----
    Solved as a minimax problem via multi-start convex optimization
    over the stochastic matrix ``lambda``.
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    n_s, n_z = mu.shape
    _, n_y = kappa.shape

    def objective(params):
        lam = _params_to_stochastic(params, n_z, n_y)
        worst = 0.0
        for s in range(n_s):
            q = mu[s] @ lam  # (n_y,)
            kl = _kl_divergence_vec(kappa[s], q)
            if kl > worst:
                worst = kl
        return worst

    return _optimize_over_stochastic(objective, n_z, n_y, nstarts=15)


def weighted_output_kl_deficiency(mu, kappa, pi):
    r"""
    Weighted output KL deficiency of ``mu`` w.r.t. ``kappa``.

    .. math::
        \delta^\pi_o(\mu, \kappa)
            = \min_{\lambda \in \mathcal{M}(Z;Y)}
              D(\kappa \| \lambda \circ \mu \mid \pi_S)
            = \min_\lambda \sum_s \pi(s)\,
              D(\kappa_s \| \lambda \circ \mu_s)

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``, shape ``(|S|, |Z|)``.
    kappa : array_like
        Channel ``P(Y|S)``, shape ``(|S|, |Y|)``.
    pi : array_like
        Input marginal ``P(S)``, length ``|S|``.

    Returns
    -------
    float

    Notes
    -----
    Related to the Blackwell order: equals zero iff ``mu`` output-degrades
    to ``kappa``.  The divergence is convex in ``lambda``, and minimizing
    it is maximizing the likelihood of the weights ``pi(s) kappa_s(y)``
    under the channel ``mu`` followed by ``lambda``, whose EM fixed point is

    .. math::
        \lambda(y|z) \leftarrow \lambda(y|z)\, g(z, y) / \sum_{y'} \lambda(y'|z)\, g(z, y'),
        \qquad g(z, y) = \sum_s \pi(s)\, \kappa_s(y)\, \mu_s(z) / (\lambda \circ \mu_s)(y).

    The minimum is found by SLSQP from a few EM steps, then polished by
    EM, which never increases the divergence, until the Frank-Wolfe bound
    on the excess, :math:`\sum_z [\max_y g(z, y) - \sum_y \lambda(y|z)\, g(z, y)]`,
    is below :math:`10^{-12}` nats.  Entries that SLSQP sets to zero are
    restored to a tiny weight first, since EM cannot revive them.
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    pi = np.asarray(pi, dtype=float)
    weights = pi[:, None] * kappa
    support = weights > 1e-300
    lam, _ = _output_garbling(mu, weights)
    q = (mu @ lam)[support]
    if (q <= 0).any():  # pragma: no cover
        return np.inf
    return max(0.0, float(np.sum(weights[support] * np.log2(kappa[support] / q))))


def weighted_input_kl_deficiency(mu_bar, kappa_bar, pi):
    r"""
    Weighted input KL deficiency of ``mu_bar`` w.r.t. ``kappa_bar``.

    .. math::
        \delta^\pi_i(\bar\mu, \bar\kappa)
            = \min_{\bar\lambda \in \mathcal{M}(Y;Z)}
              \sum_y \pi(y)\,
              D\bigl(\bar\kappa_y \| \sum_z \bar\lambda(z|y)\,\bar\mu_z\bigr)

    For channels with a common *output* alphabet, this quantifies the
    cost of approximating ``kappa_bar`` from ``mu_bar`` via input
    randomization.

    Parameters
    ----------
    mu_bar : array_like
        Reverse channel ``P(S|Z)``, shape ``(|Z|, |S|)``.
    kappa_bar : array_like
        Reverse channel ``P(S|Y)``, shape ``(|Y|, |S|)``.
    pi : array_like
        Marginal ``P(Y)``, length ``|Y|``.

    Returns
    -------
    float

    Notes
    -----
    The minimum separates over ``y``: each row ``kappa_bar[y]`` is
    replaced by its reverse I-projection onto the convex hull of the rows
    of ``mu_bar``, the projection behind the redundancy of Harder et al.
    (:class:`~dit.pid.PID_Proj`); so :math:`I(S : Y) - \delta^\pi_i` is their
    projected information (Proposition 8 of :cite:`banerjee2025unique`).
    """
    mu_bar = channel_matrix(mu_bar)
    kappa_bar = channel_matrix(kappa_bar)
    pi = np.asarray(pi, dtype=float)
    total = 0.0
    for weight, row in zip(pi, kappa_bar, strict=True):
        if weight <= 1e-300:
            continue
        if not mu_bar[:, row > 0].any(axis=0).all():
            return np.inf
        total += weight * _kl_divergence_vec(row, _reverse_projection(row, mu_bar))
    return max(0.0, total)


# ── Joint distribution convenience wrappers ────────────────────────────────


def weighted_output_kl_deficiency_joint(dist, S, Y, Z):
    """
    Weighted output KL deficiency from a joint distribution.

    Extracts ``P(Y|S)`` (kappa), ``P(Z|S)`` (mu), and ``P(S)`` (pi)
    from the joint, then computes the weighted output KL deficiency.

    Parameters
    ----------
    dist : Distribution
        A joint distribution.
    S : list
        Input variable indices/names.
    Y : list
        First output variable indices/names.
    Z : list
        Second output variable indices/names.

    Returns
    -------
    float
        ``delta^pi_o(mu, kappa)`` -- cost of approximating ``P(Y|S)``
        from ``P(Z|S)`` via output randomization.
    """
    kappa, mu, pi_s = channels_from_joint(dist, S, Y, Z)
    return weighted_output_kl_deficiency(mu, kappa, pi_s)


# ── Internal helpers ───────────────────────────────────────────────────────


def _reverse_projection(p, domain, tol=1e-12):
    """
    The distribution in the convex hull of the rows of `domain` closest to `p`:
    :math:`\\arg\\min_{q \\in C_{cl}(\\text{domain})} D(p \\| q)`.

    The divergence is convex in the weights w of q = w @ domain, with gradient -c, where
    c_j = sum_z p(z) domain[j, z] / q(z). It is minimized by SLSQP from a few steps of the
    EM fixed point w_j <- w_j c_j, and then polished by that fixed point, which never
    increases it. Since sum_j w_j c_j = 1, convexity bounds the excess divergence by
    max_j c_j - 1. The EM fixed point alone converges slowly when the minimum lies on a
    face of the hull that some other row touches tangentially.

    Parameters
    ----------
    p : np.ndarray
        The distribution to project.
    domain : np.ndarray
        The distributions spanning the convex hull, one per row.
    tol : float
        The bound on the excess divergence, in nats, at which to stop polishing.

    Returns
    -------
    q : np.ndarray
        The projection of `p`.
    """
    support = p > 0
    p_s, domain_s = p[support], domain[:, support]

    def divergence(w):
        return -np.sum(p_s * np.log(w @ domain_s))

    def gradient(w):
        return -(domain_s @ (p_s / (w @ domain_s)))

    def em(w, steps):
        for _ in range(steps):
            ratios = domain_s @ (p_s / (w @ domain_s))
            if ratios.max() - 1 <= tol:
                break
            w = w * ratios
            w /= w.sum()
        return w

    start = em(np.full(len(domain), 1 / len(domain)), 20)
    res = minimize(
        divergence,
        start,
        jac=gradient,
        method="SLSQP",
        bounds=[(0, 1)] * len(domain),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}],
        options={"ftol": 1e-16, "maxiter": 500},
    )
    weights = np.clip(res.x, 0, None)
    weights = weights / weights.sum() if weights.sum() > 0 else start
    if not np.isfinite(divergence(weights)) or divergence(weights) > divergence(start):
        weights = start
    weights = em(weights, 2000)
    return weights @ domain


def _garbling_gradient(mu, weights, support, lam):
    """
    The gradient g(z, y) = sum_s weights(s, y) mu(s, z) / (mu @ lam)(s, y) of the
    log-likelihood sum_{s, y} weights(s, y) log (mu @ lam)(s, y) in `lam`.
    """
    q = mu @ lam
    ratio = np.zeros_like(q)
    ratio[support] = weights[support] / q[support]
    return mu.T @ ratio


def _garbling_em(mu, weights, support, lam, steps, tol):
    """
    At most `steps` steps of the EM fixed point for the garbling `lam`, stopping once
    the Frank-Wolfe bound on the excess divergence is at most `tol` nats. Returns the
    garbling and that bound.
    """
    for _ in range(steps):
        g = _garbling_gradient(mu, weights, support, lam)
        counts = (lam * g).sum(axis=1)
        if np.sum(g.max(axis=1) - counts) <= tol:
            break
        used = counts > 0
        lam = lam.copy()
        lam[used] = lam[used] * g[used] / counts[used, None]
    g = _garbling_gradient(mu, weights, support, lam)
    gap = float(np.sum(g.max(axis=1) - (lam * g).sum(axis=1)))
    return lam, gap


def _output_garbling(mu, weights, tol=1e-12):
    """
    The garbling `lam`, of shape (|Z|, |Y|), that maximizes the log-likelihood
    sum_{s, y} weights(s, y) log (mu @ lam)(s, y), and the Frank-Wolfe bound on the
    excess of its divergence, in nats (see :func:`weighted_output_kl_deficiency`).
    """
    n_z, n_y = mu.shape[1], weights.shape[1]
    support = weights > 1e-300
    rows = np.kron(np.eye(n_z), np.ones(n_y))

    def objective(x):
        q = (mu @ x.reshape(n_z, n_y))[support]
        return -float(np.sum(weights[support] * np.log(np.maximum(q, 1e-300))))

    def gradient(x):
        return -_garbling_gradient(mu, weights, support, x.reshape(n_z, n_y)).ravel()

    start, _ = _garbling_em(mu, weights, support, np.full((n_z, n_y), 1 / n_y), 20, tol)
    res = minimize(
        objective,
        start.ravel(),
        jac=gradient,
        method="SLSQP",
        bounds=[(0, 1)] * (n_z * n_y),
        constraints=[{"type": "eq", "fun": lambda x: rows @ x - 1, "jac": lambda x: rows}],
        options={"ftol": 1e-16, "maxiter": 500},
    )
    lam = np.clip(res.x.reshape(n_z, n_y), 0, None)
    sums = lam.sum(axis=1, keepdims=True)
    lam = np.where(sums > 0, lam / np.where(sums > 0, sums, 1), start)
    # keep the start unless SLSQP improved on it; a nan objective counts as no improvement
    lam = min((lam, start), key=lambda x: np.nan_to_num(objective(x.ravel()), nan=np.inf))
    # EM keeps zero entries at zero, so give each a tiny weight that it can grow from
    lam = (1 - 1e-10) * lam + 1e-10 / n_y
    return _garbling_em(mu, weights, support, lam, 10_000, tol)


def _params_to_stochastic(params, n_rows, n_cols):
    """
    Map an unconstrained parameter vector to a row-stochastic matrix
    via softmax on each row.
    """
    mat = np.zeros((n_rows, n_cols))
    for r in range(n_rows):
        logits = params[r * n_cols : (r + 1) * n_cols]
        x = logits - logits.max()
        e = np.exp(x)
        mat[r] = e / e.sum()
    return mat


def _optimize_over_stochastic(objective, n_rows, n_cols, nstarts=15):
    """
    Minimize ``objective(params)`` where ``params`` is mapped to a
    row-stochastic matrix via :func:`_params_to_stochastic`.

    A fixed local RNG seeds the random restarts so the result is
    reproducible (the multistart is a deterministic function of its inputs);
    this keeps property tests that depend on these values from flaking.
    """
    n_params = n_rows * n_cols
    rng = np.random.default_rng(0)
    best = np.inf
    for _ in range(nstarts):
        x0 = rng.standard_normal(n_params) * 0.3
        res = minimize(objective, x0, method="L-BFGS-B", options={"maxiter": 500})
        if res.fun < best:
            best = res.fun
    return max(0.0, best)

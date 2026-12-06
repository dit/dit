"""
Channel preorder checks: Blackwell (output-degraded), input-degraded,
less noisy, more capable, essentially less noisy, essentially more capable,
and Shannon inclusion.

:func:`more_capable_gap` and :func:`less_noisy_gap` return the largest
violation of their order found, and where it occurs; the other functions return
``bool``. They accept channel matrices (2-D ndarrays, rows = inputs,
columns = outputs) or any format accepted by
:func:`~dit.channelorder._utils.channel_matrix`.

References
----------
.. [1] Blackwell, D. "Equivalent Comparisons of Experiments."
       Ann. Math. Stat. 24, 265–272, 1953.
.. [2] Körner, J. and Marton, K. "Comparison of two noisy channels."
       Topics in Information Theory, 411–423, 1977.
.. [3] Nasser, R. "On the input-degradedness and input-equivalence
       between channels." IEEE ISIT, 2017.
.. [4] Shannon, C. E. "A note on a partial ordering for communication
       channels." Inf. Control 1, 390–397, 1958.
.. [5] Banerjee, P. K. "Unique Information Through the Lens of Channel
       Ordering: An Introduction and Review." Entropy 27, 29, 2025.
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
.. [11] Nasser, R. "Characterizations of Two Channel Orderings:
        Input-Degradedness and the Shannon Ordering." IEEE Trans. Inf.
        Theory 64, 6759–6770, 2018.
.. [12] Gomes, A. F. C. and Figueiredo, M. A. T. "Orders between Channels
        and Implications for Partial Information Decomposition." Entropy 25,
        975, 2023.
"""

import numpy as np
from scipy.optimize import linprog, minimize

from ..exceptions import ditException
from ._order_search import _softmax, largest_violation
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
    "less_noisy_gap",
    "more_capable_gap",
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

    Raises
    ------
    ValueError
        If ``mu`` and ``kappa`` have different numbers of inputs (rows).

    Notes
    -----
    Solved as a linear program: for each output *y* of ``kappa``, find
    ``lambda(y|z) >= 0`` summing to 1 over *y*, such that for every input
    *s*: ``kappa_s(y) = Σ_z lambda(y|z) mu_s(z)``.
    """
    mu = channel_matrix(mu)
    kappa = channel_matrix(kappa)
    if mu.shape[0] != kappa.shape[0]:
        raise ValueError("the two channels must have the same inputs (rows)")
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
    ``mu_bar`` (Nasser [3]; Proposition 2 in [5]).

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


# ── More capable and less noisy orders ─────────────────────────────────────


def more_capable_gap(mu, kappa, rng=0):
    """
    How far ``mu`` is from being more capable than ``kappa``.

    ``mu ⊒_mc kappa`` iff ``I(S;Z) >= I(S;Y)`` for every input
    distribution ``P(S)``, ``Z`` and ``Y`` being the outputs of ``mu`` and
    ``kappa`` (Proposition 1 in [2]; Definition 4 in [12]; Definition 8 in
    [5]). This returns the largest ``I(S;Y) - I(S;Z)`` found, in bits, and
    the ``P(S)`` where it occurs: at most 0, up to rounding, when no
    violation is found.

    The search is the one :class:`~dit.pid.PID_MC` uses: a grid of input
    distributions that includes the edges of the simplex, refined by
    Nelder-Mead from its best points and from random points, then many random
    input distributions and distributions close to the vertices. It is numerical: a violation it does
    not find may still exist.

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.
    rng : int, Generator or None
        Seed or generator of the random starting points of the search (None: unseeded).

    Returns
    -------
    gap : float
        The largest ``I(S;Y) - I(S;Z)`` found, in bits.
    pi : ndarray
        The input distribution where it occurs.
    """
    return largest_violation(channel_matrix(mu), channel_matrix(kappa), "mc", rng)


def is_more_capable(mu, kappa, atol=1e-6):
    """
    Check whether ``mu`` is more capable than ``kappa``.

    ``mu ⊒_mc kappa`` iff ``I(S;Z) >= I(S;Y)`` for every input
    distribution ``P(S)`` (Proposition 1 in [2]; Definition 4 in [12];
    Definition 8 in [5]).

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.
    atol : float
        Tolerance, in bits: the order holds if the largest
        ``I(S;Y) - I(S;Z)`` found by :func:`more_capable_gap` is at most
        ``atol`` (or if ``kappa`` is output-degraded from ``mu``; see Notes).

    Returns
    -------
    bool

    Notes
    -----
    If ``kappa`` is output-degraded from ``mu`` (:func:`is_output_degraded`,
    with its own tolerance), the answer is ``True`` without a search:
    degradation implies the more-capable order (Remark after Proposition 2 in
    [2], and the paragraph after it; Section 4.4 of [12]; Proposition 3 in
    [5]).
    """
    mu, kappa = channel_matrix(mu), channel_matrix(kappa)
    # the search directly (not through more_capable_gap), so that its warning points at the caller
    return is_output_degraded(mu, kappa) or largest_violation(mu, kappa, "mc", stacklevel=3)[0] <= atol


def less_noisy_gap(mu, kappa, rng=0):
    """
    How far ``mu`` is from being less noisy than ``kappa``.

    ``mu ⊒_ln kappa`` iff ``I(U;Z) >= I(U;Y)`` for every ``P(U,S)``
    with ``U-S-YZ`` Markov (Proposition 2 in [2]; Definition 3 in [12];
    Definition 9 in [5]);
    equivalently, iff ``D(a mu || b mu) >= D(a kappa || b kappa)`` for every
    pair of input distributions ``a, b`` (Proposition 2 in [2]; Proposition 1
    in [10]). This returns the largest
    ``D(a kappa || b kappa) - D(a mu || b mu)`` found, in bits, and the pair
    ``(a, b)`` where it occurs (``b`` mixed with the uniform distribution
    with weight 1e-10, so that the divergences are finite): at most 0, up to
    rounding, when no violation is found. Because of the mixing, the gap is
    at most about ``log2(|S| * 1e10)`` bits, and violations that need ``b``
    closer than about 1e-10 to a face of the simplex are under-reported: a
    violation can be unbounded even when the gap returned is small (see the
    Notes of :func:`is_less_noisy`).

    The search is that of :func:`more_capable_gap`, over pairs of input
    distributions, with more pairs close to the faces of the simplex, where
    the divergences tend to limits that a coarse grid misses;
    :class:`~dit.pid.PID_LN` uses it. It is numerical: a violation it does
    not find may still exist.

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.
    rng : int, Generator or None
        Seed or generator of the random starting points of the search (None: unseeded).

    Returns
    -------
    gap : float
        The largest ``D(a kappa || b kappa) - D(a mu || b mu)`` found, in bits.
    pair : tuple of ndarray
        The input distributions ``(a, b)`` where it occurs.
    """
    return largest_violation(channel_matrix(mu), channel_matrix(kappa), "ln", rng)


def is_less_noisy(mu, kappa, atol=1e-6):
    """
    Check whether ``mu`` is less noisy than ``kappa``.

    ``mu ⊒_ln kappa`` iff ``I(U;Z) >= I(U;Y)`` for every ``P(U,S)``
    with ``U-S-YZ`` Markov (Proposition 2 in [2]; Definition 3 in [12];
    Definition 9 in [5]); equivalently, iff ``I(S;Z) - I(S;Y)`` is concave
    in ``P(S)`` ([9]).

    Parameters
    ----------
    mu : array_like
        Channel ``P(Z|S)``.
    kappa : array_like
        Channel ``P(Y|S)``.
    atol : float
        Tolerance, in bits: the order holds if ``mu`` is more capable than
        ``kappa`` (:func:`is_more_capable`) and the largest violation found
        by :func:`less_noisy_gap` is at most ``atol`` (or if ``kappa`` is
        output-degraded from ``mu``; see Notes).

    Returns
    -------
    bool

    Notes
    -----
    This is a stricter check than ``is_more_capable``: less noisy implies more
    capable but not vice-versa (Remark after Proposition 2 in [2]; Section 4.4
    of [12]; Proposition 3 in [5]). Checking the more-capable order first keeps
    the two answers consistent.

    If ``kappa`` is output-degraded from ``mu`` (:func:`is_output_degraded`,
    with its own tolerance), the answer is ``True`` without a search, since
    degradation implies the less-noisy order (the paragraph after that Remark
    in [2]; Section 4.4 of [12]; Proposition 3 in [5]). Near such
    pairs the less-noisy order is not robust: the divergences grow without
    bound near the boundary of the simplex, so a change of 1e-12 in where a
    channel has zeros can make the order fail by an unbounded amount. Such
    pairs are still accepted when :func:`is_output_degraded` accepts them
    (its tolerance, 1e-8, is on the entries of the channels, not ``atol``),
    and :func:`less_noisy_gap` reports their violation.
    """
    mu, kappa = channel_matrix(mu), channel_matrix(kappa)
    if is_output_degraded(mu, kappa):
        return True
    return (
        largest_violation(mu, kappa, "mc", stacklevel=3)[0] <= atol
        and largest_violation(mu, kappa, "ln", stacklevel=3)[0] <= atol
    )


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
        Tolerance, in bits: the order holds if max ``I(U;Y)-I(U;Z)`` <= atol
        (default ``1e-6``).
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
    return all(_max_auxiliary_gap(pi_s, mu, kappa, niter) / np.log(2) <= atol for pi_s in cls)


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
    ``kappa = chi ∘_s mu`` (Definition 6 and Proposition 1 in [5]; the order is
    Shannon's [4], the characterization Nasser's [11]).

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

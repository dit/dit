"""
The more-capable intersection information I_mc^∩ from Gomes & Figueiredo (2023).

Defines redundancy as:

    I_mc^∩(Y1, ..., Yn → T) = max_{Q : Q ≤_mc Y_i ∀i} I(Q; T)

where ≤_mc is the "more capable" channel preorder: K_Q ≤_mc K^(i) iff
I(Q; T) ≤ I(Y_i; T) for *every* input distribution P(T).

The more-capable constraint set involves an uncountable family of
inequalities. Two methods are offered (see :class:`PID_MC`): a linear program
over the columns of Q, solved by constraint and column generation, which
returns the value of a channel satisfying every constraint and an upper bound
(the default, `_channel_lp`); and the discretized problem of the paper
(Section 5.2, eq. 13), with sampled constraints, searched locally with SLSQP
from several starts and made safe by a global check, constraint generation and
a mixture with an optimal common
degradation (`_safeguard`). Both results are values of channels found, by a
numerical search, to satisfy every constraint.

References
----------
.. [1] A. F. C. Gomes and M. A. T. Figueiredo, "Orders between Channels
       and Implications for Partial Information Decomposition",
       Entropy 25, 975, 2023.
.. [2] A. Kolchinsky, "A Novel Approach to the Partial Information
       Decomposition", Entropy 24, 403, 2022.
"""

import warnings

import numpy as np
from scipy.optimize import minimize

from ...shannon import mutual_information
from ...utils.deprecation import renamed_kwarg
from ..pid import BasePID
from ._channel_lp import _warn_if_untested, lp_redundancy, quick_bounds, tied_rows
from ._safeguard import admissible_mixture, kl_pairs, vertex_bounds, violations
from .ideg import _degradation_lp, _source_channels

__all__ = ("PID_MC",)


def _params_to_stochastic(params, n_rows, n_cols):
    """Map unconstrained params to a row-stochastic matrix via softmax."""
    mat = np.zeros((n_rows, n_cols))
    for r in range(n_rows):
        logits = params[r * n_cols : (r + 1) * n_cols]
        x = logits - logits.max()
        e = np.exp(x)
        mat[r] = e / e.sum()
    return mat


def _mi_bits(pi_t, ch):
    """I(T; output) in bits for channel ch = P(output|T) given pi_t."""
    return float(_batch_mi(pi_t[None, :], ch)[0])


def _batch_mi(pis, ch):
    """
    I(T; output) in bits for the channel ch = P(output|T), for each input distribution (row)
    of `pis`.
    """
    joint = pis[:, :, None] * ch[None, :, :]
    p_out = joint.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(joint > 1e-300, joint * np.log2(ch[None, :, :] / p_out), 0.0)
    return terms.sum(axis=(1, 2))


def _batch_mi_grad_wrt_K(pis, ch):
    """
    Gradient of :func:`_batch_mi` w.r.t. the channel, one (|T|, |Q|) slice per row of `pis`.
    """
    p_out = pis @ ch
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log2(ch[None, :, :] / (p_out[:, None, :] + 1e-300))
    return np.where(pis[:, :, None] > 0, pis[:, :, None] * log_ratio, 0.0)


def _mi_grad_wrt_K(pi_t, ch):
    """
    Gradient of :func:`_mi_bits` w.r.t. the channel ``ch``.

    The ``-p log p`` terms cancel, leaving ``dI/dK[t, q] = pi[t] * log2(K[t,q]/p[q])``.
    eps-guarded consistently with :func:`_mi_bits` (denominator only); ``ch`` from
    softmax is strictly positive so the numerator never hits ``log2(0)``.
    """
    eps = 1e-300
    p_out = pi_t @ ch
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log2(ch / (p_out[None, :] + eps))
    # Rows with pi[t] == 0 contribute nothing (and avoid 0 * -inf -> nan).
    return np.where(pi_t[:, None] > 0, pi_t[:, None] * log_ratio, 0.0)


def _rows_vjp(rows, E, g):
    """
    Map gradients with respect to the channel K_Q = E @ rows, shape (m, |T|, |Q|), to gradients
    with respect to the softmax logits of `rows` (see :func:`_params_to_stochastic`), shape
    (m, rows.size). E is the one-hot matrix of the classes of tied target values (the identity when
    there are none). For y = softmax(z) in each row, dObj/dz_q = y_q (G_q - sum_r G_r y_r), with G
    the gradient with respect to the rows.
    """
    G = np.einsum("tc,mtq->mcq", E, g)
    inner = (G * rows[None]).sum(axis=2, keepdims=True)
    return (rows[None] * (G - inner)).reshape(len(G), -1)


def _sample_simplex(n_dim, n_samples, rng):
    """Draw n_samples points uniformly from the (n_dim-1)-simplex."""
    raw = rng.exponential(size=(n_samples, n_dim))
    return raw / raw.sum(axis=1, keepdims=True)


def _constraint_distributions(n_t, n_interior, rng):
    """
    Build a set of input distributions that cover the constraint surface.

    Includes interior simplex points, pairwise edge distributions (critical
    for detecting channels that must have identical rows), and the actual
    simplex vertices.
    """
    pts = []

    # Interior simplex samples
    if n_interior > 0:
        pts.append(_sample_simplex(n_t, n_interior, rng))

    # Pairwise edge distributions: for each pair (i,j), distributions
    # supported on only {i, j} at several mixture ratios.  These are the
    # critical constraints that force K_Q rows to agree (as in the proof of
    # Theorem 3 of the paper) and live on measure-zero faces of the simplex.
    edge_alphas = np.linspace(0.1, 0.9, 5)
    for i in range(n_t):
        for j in range(i + 1, n_t):
            for a in edge_alphas:
                p = np.zeros(n_t)
                p[i] = a
                p[j] = 1.0 - a
                pts.append(p.reshape(1, -1))

    # Vertices (trivially satisfied but cheap)
    pts.append(np.eye(n_t))

    return np.vstack(pts)


def _more_capable_ii(channels, pi_t, n_q=None, n_samples=None, niter=None, seed=None, rounds=20):
    """
    Compute I_mc^∩ by a search with sampled constraints, made safe by a global check.

    SLSQP maximizes I(Q; T) from several starts under the more-capable constraints at sampled
    input distributions and the vertex conditions (see `_safeguard`). Then, for up to `rounds`
    rounds, the best candidate is checked against every constraint (`_safeguard.violations`), the
    input distributions where it fails are added to the sample, and SLSQP runs again. Finally the
    candidate is mixed with an optimal common degradation of the sources, which satisfies every
    constraint, as little as needed for the check to find no violation
    (`_safeguard.admissible_mixture`).

    Parameters
    ----------
    channels : list of ndarray
        Source channel matrices [K^(1), K^(2), ...], each (|T|, |Y_i|).
    pi_t : ndarray
        Target marginal P(T) (used as the actual MI to maximize).
    n_q : int or None
        Cardinality of Q in the search.  Defaults to max(max_i |Y_i|, |T|), a heuristic (we know of
        no bound on the number of outputs an optimal Q needs; with max_i |Y_i| alone, the search
        stayed below the measure on some targets with more values than the sources).
    n_samples : int or None
        Number of sampled input distributions for the constraints at the start.
    niter : int or None
        Number of random restarts.
    seed : int or None
        Random seed for reproducibility of the simplex samples.
    rounds : int
        The largest number of rounds of constraint generation.

    Returns
    -------
    float
        I(Q; T) for a channel Q found to satisfy every more-capable constraint (in bits): at least
        I_d^∩, and at most I_mc^∩ up to the accuracy of the check.
    """
    n_t = channels[0].shape[0]
    sizes = [ch.shape[1] for ch in channels]

    if n_q is None:
        n_q = max(max(sizes), n_t)
    if n_samples is None:
        n_samples = max(50, 10 * n_t)
    if niter is None:
        niter = 20

    rng = np.random.default_rng(seed)
    sampled_pi = _constraint_distributions(n_t, n_samples, rng)
    sampled_pi = np.vstack([sampled_pi, pi_t.reshape(1, -1)])

    # target values whose rows coincide in some source channel: an admissible Q has equal rows there
    # too (its vertex condition has bound 0), so the search gives them one row of parameters
    E = tied_rows(channels)
    n_c = E.shape[1]
    class_of = E.argmax(axis=1)

    # the other vertex conditions D(K_Q(.|s) || K_Q(.|t)) <= min_i D(K^(i)(.|s) || K^(i)(.|t))
    bounds_st = vertex_bounds(channels)
    pairs = [
        (s, t) for s in range(n_t) for t in range(n_t) if np.isfinite(bounds_st[s, t]) and class_of[s] != class_of[t]
    ]
    eye = np.eye(n_t)
    pair_a = np.array([eye[s] for s, _ in pairs]).reshape(-1, n_t)
    pair_b = np.array([eye[t] for _, t in pairs]).reshape(-1, n_t)
    pair_bound = np.array([bounds_st[s, t] for s, t in pairs])

    _, lambdas = _degradation_lp(channels, pi_t)
    k_deg = channels[0] @ lambdas[0]

    def channel(params):
        return E @ _params_to_stochastic(params, n_c, n_q)

    def rows_jac(params, g):
        """Map gradients with respect to K_Q, shape (m, |T|, |Q|), to the parameters."""
        return _rows_vjp(_params_to_stochastic(params, n_c, n_q), E, g)

    def search(sampled, starts):
        mi_bounds = np.min([_batch_mi(sampled, ch) for ch in channels], axis=0)

        def _objective(params):
            return -_mi_bits(pi_t, channel(params))

        def _objective_jac(params):
            return rows_jac(params, -_mi_grad_wrt_K(pi_t, channel(params))[None])[0]

        def _constraint(params):
            return mi_bounds - _batch_mi(sampled, channel(params))

        def _constraint_jac(params):
            return rows_jac(params, -_batch_mi_grad_wrt_K(sampled, channel(params)))

        def _vertex(params):
            return pair_bound - kl_pairs(channel(params), pair_a, pair_b)[0]

        def _vertex_jac(params):
            return rows_jac(params, -kl_pairs(channel(params), pair_a, pair_b)[1])

        constraints = [{"type": "ineq", "fun": _constraint, "jac": _constraint_jac}]
        if pairs:
            constraints.append({"type": "ineq", "fun": _vertex, "jac": _vertex_jac})

        best = (-np.inf, None)
        for x0 in starts:
            try:
                res = minimize(
                    _objective,
                    x0,
                    method="SLSQP",
                    jac=_objective_jac,
                    constraints=constraints,
                    options={"maxiter": 300, "ftol": 1e-12},
                )
            except Exception:  # pragma: no cover
                continue
            k_q = channel(res.x)
            if np.all(_batch_mi(sampled, k_q) - mi_bounds <= 1e-6) and _mi_bits(pi_t, k_q) > best[0]:
                best = (_mi_bits(pi_t, k_q), k_q)
        return best[1]

    representative = E.argmax(axis=0)  # a target value of each class

    def padded(ch):
        if ch.shape[1] > n_q:
            return None
        out = np.full((n_c, n_q), 1e-10)
        out[:, : ch.shape[1]] = ch[representative]
        return np.log(out + 1e-10).ravel()

    # starts: near each source channel, the common degradation, plus random
    starts = [x for x in (padded(ch) for ch in [*channels, k_deg]) if x is not None]
    starts += [rng.standard_normal(n_c * n_q) * 0.5 for _ in range(max(1, niter - len(starts)))]
    k_q = search(sampled_pi, starts)
    if k_q is None:
        return _mi_bits(pi_t, k_deg)

    # constraint generation: add the input distributions where the candidate fails
    for _ in range(rounds):
        found = violations(k_q, channels, rng)
        new = [pi for v, pi in found if v > 1e-12 and not isinstance(pi, tuple)]
        if found[0][0] <= 1e-12 or not new:
            break
        sampled_pi = np.vstack([sampled_pi, *[pi[None] for pi in new]])
        restarts = [padded(k_q), padded(k_deg)] + [rng.standard_normal(n_c * n_q) * 0.5 for _ in range(3)]
        k_new = search(sampled_pi, [x for x in restarts if x is not None])
        if k_new is not None:
            k_q = k_new

    k_q, _ = admissible_mixture(k_q, k_deg, channels, rng)
    # the common degradation is admissible too, and better when the search stopped below it
    return max(_mi_bits(pi_t, k_q), _mi_bits(pi_t, k_deg))


class PID_MC(BasePID):
    """
    More-capable intersection information I_mc^∩ from Gomes & Figueiredo.

    Redundancy is the maximum I(Q; T) over channels K_Q less capable than every source channel:
    I_pi(T; Q) <= I_pi(T; Y_i) for every distribution pi of T. Defined for any number of sources.

    Two methods compute it (the documentation of the PID measures describes both):

    * ``method="lp"`` (the default): a linear program over the columns of K_Q, solved by
      constraint and column generation. It returns the value of a channel that satisfies every
      constraint according to a numerical search, with a warning if the program's upper bound,
      also numerical, is more than 1e-6 above it, or if a violated constraint is left. In tests
      on targets with up to four values, the values were reliable to about 1e-6.
    * ``method="sampled"``: a local search with sampled constraints, made safe by a global check
      and a mixture with an optimal common degradation of the sources, so that the result is the
      value of a channel found to satisfy every constraint, at least the degradation redundancy
      of :class:`~dit.pid.PID_Deg`. It is faster, and can stop below I_mc^∩.

    The searches are seeded by `rng` (0 by default; None leaves them unseeded). Both methods were
    tested on targets with at most four values; with more, they are slower, their searches are
    coarser, and a warning is raised.

    References
    ----------
    A. F. C. Gomes and M. A. T. Figueiredo, "Orders between
    Channels and Implications for Partial Information
    Decomposition", Entropy 25, 975, 2023.
    """

    _name = "I_mc∩"

    @staticmethod
    @renamed_kwarg("seed", "rng")
    def _measure(d, sources, target, method="lp", n_samples=None, niter=None, rng=0):
        """
        Compute the more-capable II redundancy of some sources.

        Parameters
        ----------
        d : Distribution
            The joint distribution.
        sources : iterable of iterables
            The source variables.
        target : iterable
            The target variable.
        method : str
            "lp" (the default) or "sampled"; see the class docstring.
        n_samples : int or None
            For "sampled": number of sampled input distributions for the discretized
            more-capable constraints at the start.  Defaults to max(50, 10*|T|).
        niter : int or None
            For "sampled": number of optimization restarts.
        rng : int or None
            Random seed (0 by default; None leaves the searches unseeded).

        Returns
        -------
        float
            The more-capable II redundancy (in bits).
        """
        if method not in ("lp", "sampled"):
            raise ValueError(f"method must be 'lp' or 'sampled', not {method!r}")
        if len(sources) == 1:
            return mutual_information(d, sources[0], target)

        channels, pi_t = _source_channels(d, sources, target)
        if method == "lp":
            if n_samples is not None or niter is not None:
                # no stacklevel reaches the user's line (see `_channel_lp._warn_if_untested`)
                warnings.warn("I_mc: n_samples and niter apply only to method='sampled'", stacklevel=2)
            return lp_redundancy(channels, pi_t, "mc", rng=rng)
        lower, upper = quick_bounds(channels, pi_t)
        if upper - lower <= 1e-9:
            return lower
        _warn_if_untested(len(pi_t), "mc", stacklevel=2)
        return _more_capable_ii(channels, pi_t, n_samples=n_samples, niter=niter, seed=rng)

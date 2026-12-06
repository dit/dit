"""
Making a candidate channel for I_mc^∩ satisfy every more-capable constraint.

A channel K_Q from the target is less capable than a source channel K^(i) when
I_pi(T; Q) <= I_pi(T; Y_i) for every distribution pi of T.

Near a vertex e_t, I_pi(T; Q) at pi = (1 - eps) e_t + eps u is eps sum_s u_s D(K_Q(.|s) || K_Q(.|t))
plus o(eps) (when these divergences are finite; otherwise I_pi grows like eps log(1/eps), and the
condition holds with both sides infinite), so the constraints also imply the "vertex conditions"
D(K_Q(.|s) || K_Q(.|t)) <= min_i D(K^(i)(.|s) || K^(i)(.|t)). A search with sampled constraints
tends to violate the constraints near the vertices, where both sides vanish; the vertex conditions
are imposed exactly.

`violations` searches for violated constraints (a grid with the edges of the simplex for targets with
two or three values, a coarser grid and random points otherwise, then Nelder-Mead, and the constraint search of
`dit.channelorder._order_search`). `admissible_mixture` makes a candidate satisfy every constraint
found by mixing it with a channel A that satisfies them all (a common degradation of the sources): the
channel that uses K_Q with probability 1 - lam and A with probability lam, and also reveals which one
it used, has I_pi(T; M) = (1 - lam) I_pi(T; Q) + lam I_pi(T; A) for every pi, since the flag is
independent of the target. So the smallest admissible lam is the largest, over the violated
constraints, of (q_Q - min_i q_i) / (q_Q - q_A), q being I_pi(T; .). The value of the mixture,
(1 - lam) I(T; Q) + lam I(T; A), lies between I(T; A) and I(T; Q); `PID_MC`'s sampled method returns
the larger of it and I(T; A), so its result is at least I_d^∩. The search is numerical: the result is
the value of a channel found to satisfy every constraint, a lower bound on the redundancy, not a
certified one.
"""

import numpy as np

from ...channelorder._order_search import (
    _LN2,
    _channel_values,
    _directions,
    _most_violated,
    _nelder_mead,
    _simplex_points,
    _softmax,
)

__all__ = (
    "admissible_mixture",
    "kl_pairs",
    "vertex_bounds",
    "violations",
)


def kl_pairs(K, A, B):
    """
    D(a K || b K) in bits for the rows a of A and b of B, and its gradient with respect to K.

    Returns values (m,) (inf where the support of a K is not inside that of b K) and gradients
    (m, |T|, |Q|), the gradients being meaningful where a K and b K are positive (as for the channels of
    the sampled search, which come from a softmax).
    """
    P, R = A @ K, B @ K
    with np.errstate(divide="ignore", invalid="ignore"):
        logr = np.where(P > 0, np.log(np.where(P > 0, P, 1) / np.where(R > 0, R, 1)), 0.0)
        inf = ((P > 0) & (R <= 0)).any(axis=1)
        vals = (P * logr).sum(axis=1) / _LN2
        ratio = np.where(R > 0, P / np.where(R > 0, R, 1), 0.0)
    vals = np.where(inf, np.inf, vals)
    grad = (A[:, :, None] * (logr + 1.0)[:, None, :] - B[:, :, None] * ratio[:, None, :]) / _LN2
    return vals, grad


def _vertex_divergences(K):
    """
    D(K(.|s) || K(.|t)) in bits for every pair of target values (s, t): an array (|T|, |T|).
    """
    k = K.shape[0]
    E = np.eye(k)
    return kl_pairs(K, np.repeat(E, k, axis=0), np.tile(E, (k, 1)))[0].reshape(k, k)


def vertex_bounds(channels):
    """
    B[s, t] = min_i D(K^(i)(.|s) || K^(i)(.|t)), inf where no source bounds the pair (s, t).
    """
    vals = np.min([_vertex_divergences(K) for K in channels], axis=0)
    vals[np.eye(len(vals), dtype=bool)] = np.inf
    return vals


def _candidates(k, rng):
    """
    Distributions of T at which the constraints are evaluated before refinement. They are fewer than
    the candidates of the more thorough search of `dit.channelorder._order_search`: with those, the
    sampled method was about a third slower and found the same violations.
    """
    if k == 2:
        g = np.linspace(0, 1, 20001)
        return np.stack([g, 1 - g], axis=1)
    if k == 3:
        return _simplex_points(3, 200)
    return np.vstack([_simplex_points(k, 16 if k == 4 else 4), rng.dirichlet(np.full(k, 0.3), 20000)])


def _violation_values(Pis, K, channels):
    """
    max_i (I_pi(T; Q) - I_pi(T; Y_i)) for each row pi of Pis.
    """
    qQ = _channel_values("mc", Pis, K)
    return np.max([qQ - _channel_values("mc", Pis, Y) for Y in channels], axis=0)


def _refine(f, Pis, idx):
    """
    Nelder-Mead in softmax coordinates from the rows of Pis at `idx`, maximizing f; returns
    (value, distribution) pairs.
    """
    out = []
    for i in idx:
        z0 = np.log(Pis[i] + 1e-300)
        r = _nelder_mead(lambda z: -f(_softmax(z)), z0, xatol=1e-12, fatol=1e-15)
        out.append((-r.fun, _softmax(r.x)))
    return out


def violations(K, channels, rng, n_refine=10):
    """
    The constraints checked for the candidate channel K, with their violations (positive when
    violated): a list of (violation, parameter), largest first. A parameter is a distribution pi
    of T, or ("vertex", s, t) for a vertex condition.
    """
    k = K.shape[0]
    Pis = _candidates(k, rng)
    vals = _violation_values(Pis, K, channels)

    def single(pi):
        return float(_violation_values(pi[None], K, channels)[0])

    found = _refine(single, Pis, np.argsort(-vals)[:n_refine])
    # the constraint search of the linear program, on the columns of K as directions
    D, w = _directions(K)
    for _, pi in _most_violated(channels, w, D, "mc", k, rng):
        found.append((single(pi), pi))
    i = int(np.argmax(vals))
    found.append((float(vals[i]), Pis[i]))
    B, DQ = vertex_bounds(channels), _vertex_divergences(K)
    for s, t in np.argwhere(np.isfinite(B)):  # the diagonal of B is inf
        found.append((float(DQ[s, t] - B[s, t]), ("vertex", s, t)))
    found.sort(key=lambda x: -x[0])
    return found


def _mix(Q, A, lam):
    """
    The channel that uses Q with probability 1 - lam and A with probability lam, and reveals which
    one it used: their columns side by side, weighted.
    """
    return np.hstack([(1 - lam) * Q, lam * A])


def _lambda_star(Q, A, channels, rng, tol, found):
    """
    The largest (q_Q - min_i q_i) / (q_Q - q_A) over the constraints found to be violated by more
    than `tol` (below it, rounding in both differences can give any ratio): those in `found` (the
    output of `violations`), the candidates of `violations`, evaluated once, and the vertex
    conditions. `admissible_mixture` checks the mixture again, so a violation missed here only
    costs another step.
    """
    k = Q.shape[0]

    def ratio(Pis):
        qQ, qA = _channel_values("mc", Pis, Q), _channel_values("mc", Pis, A)
        q_min = np.min([_channel_values("mc", Pis, Y) for Y in channels], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (qQ - q_min) / (qQ - qA)
        return np.where(qQ - q_min > tol, r, 0.0)

    points = [c for v, c in found if v > tol and not isinstance(c, tuple)]
    best = float(ratio(_candidates(k, rng)).max())
    if points:
        best = max(best, float(ratio(np.array(points)).max()))
    # the limits at the vertices
    B, DQ, DA = vertex_bounds(channels), _vertex_divergences(Q), _vertex_divergences(A)
    for s, t in np.argwhere(np.isfinite(B)):  # the diagonal of B is inf
        if DQ[s, t] - B[s, t] > tol:
            best = max(best, 1.0 if np.isinf(DQ[s, t]) else (DQ[s, t] - B[s, t]) / (DQ[s, t] - DA[s, t]))
    return min(1.0, best)


def admissible_mixture(Q, A, channels, rng, tol=1e-10, margin=1e-6, max_steps=5):
    """
    The channel Q, or its mixture with A, that satisfies every constraint found by `violations`.

    A violation of at most `tol` is read as rounding (both sides of a constraint can be of order 1,
    and A can be tight where Q is, so a smaller residue could force lam = 1). Returns (channel, lam),
    lam being the total weight of A (0 if Q passes the check). Each step adds `margin` to the
    smallest lam found, so that rounding does not leave the mixture just short of the check; after
    `max_steps` steps, or once lam reaches 1, the mixture is checked once more, and A is returned if it
    still fails.
    """
    M, lam_total = Q, 0.0
    for _ in range(max_steps):
        found = violations(M, channels, rng)
        if found[0][0] <= tol:
            return M, lam_total
        lam = min(1.0, _lambda_star(M, A, channels, rng, tol, found) + margin)
        M = _mix(M, A, lam)
        lam_total = 1 - (1 - lam_total) * (1 - lam)
        if lam >= 1.0:
            break
    if violations(M, channels, rng)[0][0] <= tol:
        return M, lam_total
    return A, 1.0

"""
A log-barrier interior-point method for the BROJA optimization problem.

BROJA's unique information of a source is :math:`I_q(X_i : Y | X_j)` for the distribution
:math:`q` that minimizes it among those with the source-target marginals of :math:`p`
:cite:`bertschinger2014quantifying`. Since :math:`H_q(Y | X_j)` is fixed by the marginals, one
:math:`q` minimizes both, the one minimizing :math:`-H_q(Y | X_0, X_1)`: a convex function on a
polytope. Newton's method on its logarithmic barrier :cite:`boyd2004convex` converges
quadratically however close the optimum lies to the boundary of the polytope, where
alternating divergence minimization (admUI) can need tens of thousands of iterations. The
result comes with a certified bound on its distance from the optimum.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, qr

from ..exceptions import OptimizationException
from .pid_broja import prepare_dist as broja_prepare_dist

__all__ = ("broja_barrier_solve",)

# the path ends once the bound n * tau on its duality gap is below this many nats
_TOLERANCE = 1e-12
# the factor by which the weight tau of the barrier shrinks between stages
_SHRINK = 10.0
# the squared Newton decrement at which an intermediate stage counts as centred
_CENTRED = 1e-6
# the most Newton steps in one stage
_MAX_STEPS = 100
# results whose certified gap exceeds this many nats are reported as not converged
_CONVERGED = 1e-6
# the entries of a row (x_i, y) whose marginal is below this stay at their starting values:
# none of them can exceed it, so each moves the objective by around 1e-18 nats at most,
# while their barrier terms would swamp the others, or overflow
_NEGLIGIBLE = 1e-20


def _xlogx_change(x, dx):
    """(x + dx) log(x + dx) - x log(x), without cancellation."""
    return (x + dx) * np.log1p(dx / x) + dx * np.log(x)


def _barrier(p):
    """
    Minimize -H_q(Y | X_0, X_1) over the distributions q with the source-target marginals of p.

    Parameters
    ----------
    p : np.ndarray, shape (n_0, n_1, n_y)
        The joint distribution of the two sources and the target.

    Returns
    -------
    q : np.ndarray
        The optimal joint distribution, of the shape of `p`.
    gap : float
        A certified bound, in nats, on how far -H_q(Y | X_0, X_1) is above its minimum.
    steps : int
        The number of Newton steps taken.

    Raises
    ------
    OptimizationException
        If the computation breaks down in floating point.
    """
    p0y = p.sum(axis=1)
    p1y = p.sum(axis=0)
    py = p.sum(axis=(0, 1))
    # an entry can be positive only if both of its source-target marginals are
    i0, i1, iy = np.nonzero((p0y[:, None, :] > 0) & (p1y[None, :, :] > 0))
    # p(y) p(x0 | y) p(x1 | y) has the marginals; an entry where it underflows cannot exceed
    # 1e-161, and is left out
    q = p0y[i0, iy] * p1y[i1, iy] / py[iy]
    positive = q > 0
    i0, i1, iy, q = i0[positive], i1[positive], iy[positive], q[positive]
    n = len(q)
    entries = np.arange(n)

    # the entries sharing (x0, x1), whose total is q(x0, x1)
    block = np.unique(i0 * p.shape[1] + i1, return_inverse=True)[1].ravel()
    totals = np.zeros((block.max() + 1, n))
    totals[block, entries] = 1.0

    # the marginal constraints A q = b, one row for each (x0, y) and each (x1, y)
    rows0 = np.unique(i0 * len(py) + iy, return_inverse=True)[1].ravel()
    rows1 = np.unique(i1 * len(py) + iy, return_inverse=True)[1].ravel()
    A = np.zeros((rows0.max() + rows1.max() + 2, n))
    A[rows0, entries] = 1.0
    A[rows0.max() + 1 + rows1, entries] = 1.0
    b = A @ q
    negligible = b < _NEGLIGIBLE
    free = np.flatnonzero(~A[negligible].any(axis=0))
    held = np.ones(n, dtype=bool)
    held[free] = False
    # the blocks of the free entries, and the mass of each block held fixed
    free_block = block[free]
    free_totals = totals[:, free]
    fixed = totals[:, held] @ q[held]

    # for each target value, its free entries and an independent set of the marginal
    # constraints on them
    groups = []
    for y in np.unique(iy[free]):
        cols = np.flatnonzero(iy[free] == y)
        local = A[:, free[cols]]
        local = local[local.any(axis=1)]
        r, pivots = qr(local.T, mode="r", pivoting=True)
        rank = int(np.sum(np.abs(np.diag(r)) > 1e-9))
        if len(cols) > rank:
            groups.append((cols, local[pivots[:rank]]))
    width = sum(len(cols) - len(rows) for cols, rows in groups)

    def moves(qf):
        # an orthonormal basis of the relative moves delta of the free entries, changing them
        # by q delta, that keep the marginals
        Z = np.zeros((len(free), width))
        start = 0
        for cols, rows in groups:
            basis = np.linalg.qr((rows * qf[cols]).T, mode="complete")[0][:, len(rows) :]
            Z[cols, start : start + basis.shape[1]] = basis
            start += basis.shape[1]
        return Z

    def objective(q):
        m = totals @ q
        return float(q @ np.log(q / m[block]))

    def barrier_change(q, m, d, dm, s, tau):
        # the change in f / tau - sum(log q) along s d, f = -H_q(Y | X_0, X_1), where q and
        # d are restricted to the free entries
        df = np.sum(_xlogx_change(q, s * d)) - np.sum(_xlogx_change(m, s * dm))
        return float(df / tau - np.sum(np.log1p(s * d / q)))

    steps = 0
    tau = 0.0
    if width:
        tau = 1.0
        # the weight of the barrier in the Hessian, which a stage's first step takes from the
        # stage before: it then follows the tangent of the central path, along which the
        # entries that vanish at the optimum shrink in proportion to tau, where Newton's
        # step for the new weight would overshoot them tenfold
        weight = tau
        while True:
            last = len(free) * tau <= _TOLERANCE
            previous = np.inf
            for _ in range(_MAX_STEPS):
                m = totals @ q
                qf = q[free]
                Z = moves(qf)
                # Newton steps do not depend on the coordinates, and in relative ones the
                # Hessian of f - tau sum(log q) is G'G + tau I: G'G sums diag(q) - q q' / m(x0, x1)
                # over the blocks, and G is the square root formed without its cancellation.
                # Its condition number is then at most 1 / tau, where in absolute coordinates
                # blocks vanishing at the optimum make it overflow the precision
                root = np.sqrt(qf)
                u = root / np.sqrt(m[free_block])
                alpha = 1 / (1 + np.sqrt(fixed / m))
                R = root[:, None] * Z
                G = R - (alpha[free_block] * u)[:, None] * (free_totals @ (u[:, None] * R))[free_block]
                grad = Z.T @ (qf * np.log(qf / m[free_block]) - tau)
                hess = G.T @ G
                hess[np.diag_indices_from(hess)] += weight
                try:
                    v = -cho_solve(cho_factor(hess), grad)
                except LinAlgError:
                    # the same system as least squares, conditioned as the square root
                    stacked = np.vstack([G, np.sqrt(weight) * np.eye(width)])
                    rhs = np.concatenate([np.zeros(len(free)), grad / np.sqrt(weight)])
                    v = -np.linalg.lstsq(stacked, rhs, rcond=None)[0]
                weight = tau
                # the squared Newton decrement of f / tau - sum(log q), which does not depend
                # on the scale of tau
                decrement = -float(grad @ v) / tau
                # a stage ends once centred, the last as far as rounding allows: when the
                # decrement no longer shrinks fourfold, at a level, below 1e-16 nats for f,
                # that rounding the gradient can reach
                stalled = previous / 4 <= decrement and decrement * tau <= 1e-16
                if decrement <= (1e-20 if last else _CENTRED) or stalled:
                    break
                previous = decrement
                d = qf * (Z @ v)
                dm = free_totals @ d
                shrinking = d < 0
                s = min(1.0, 0.99 * float(np.min(-qf[shrinking] / d[shrinking]))) if shrinking.any() else 1.0
                while s > 1e-12 and barrier_change(qf, m, d, dm, s, tau) > -0.01 * s * decrement:
                    s /= 2
                if s <= 1e-12:
                    break
                q[free] = qf + s * d
                steps += 1
            if last:
                break
            tau /= _SHRINK

    # dual variables y with y(x0, y) + y(x1, y) = log q(y | x0, x1) - tau / q, as at the
    # centre of the path, fitted on the free entries, most closely where q is largest; the
    # duals of the negligible rows make exp(y(x0, y) + y(x1, y)) vanish on their entries.
    # Shifted so that the sum over y of exp(y(x0, y) + y(x1, y)) is at most one for each
    # (x0, x1), they bound the minimum of -H_q(Y | X_0, X_1) from below by b @ y
    m = totals @ q
    qf = q[free]
    residual = np.log(qf / m[block[free]]) - tau / qf
    weights = np.sqrt(qf)
    kept = np.flatnonzero(~negligible)
    duals = np.zeros(len(b))
    duals[kept] = np.linalg.lstsq(A[np.ix_(kept, free)].T * weights[:, None], residual * weights, rcond=None)[0]
    partial = A.T @ duals
    for row in np.flatnonzero(negligible):
        duals[row] = -1e3 - partial[A[row] > 0].max()
    worst = float(np.max(totals @ np.exp(A.T @ duals)))
    gap = objective(q) - (float(b @ duals) - np.log(worst))
    if not (np.isfinite(gap) and np.all(np.isfinite(q))):  # pragma: no cover
        msg = "the barrier method broke down in floating point"
        raise OptimizationException(msg)

    out = np.zeros(p.shape)
    out[i0, i1, iy] = q
    return out, max(float(gap), 0.0), steps


def _entropy(p):
    p = p[p > 0]
    return -float(p @ np.log2(p))


def _uniques(q):
    """I_q(X_0 : Y | X_1) and I_q(X_1 : Y | X_0), in bits, for q[x0, x1, y]."""
    h = _entropy(q.ravel())
    h01 = _entropy(q.sum(axis=2).ravel())
    h0y = _entropy(q.sum(axis=1).ravel())
    h1y = _entropy(q.sum(axis=0).ravel())
    h0 = _entropy(q.sum(axis=(1, 2)))
    h1 = _entropy(q.sum(axis=(0, 2)))
    return h01 + h1y - h - h1, h01 + h0y - h - h0


def broja_barrier_solve(dist, sources, target):
    """
    Solve the bivariate BROJA optimization by a log-barrier interior-point method.

    Starting from p(y) p(x_0 | y) p(x_1 | y), which has the source-target marginals of the
    distribution, Newton steps that keep those marginals minimize -H_q(Y | X_0, X_1) plus a
    logarithmic barrier whose weight shrinks to zero :cite:`boyd2004convex`.

    Parameters
    ----------
    dist : Distribution
        The distribution.
    sources : list
        The two sources.
    target : list
        The target.

    Returns
    -------
    q_dist : Distribution
        The optimal joint distribution of the two sources and the target.
    meta : dict
        ``converged``; ``gap``, a certified bound in nats on how far -H_q(Y | X_0, X_1) is
        above its minimum, which bounds the error of each unique information (in bits, after
        dividing by ln 2); ``newton_steps``; and ``ui_source0``, ``ui_source1`` (in bits).
    """
    d = broja_prepare_dist(dist, list(sources), list(target))
    q, gap, steps = _barrier(d.pmf.reshape([len(a) for a in d.alphabet]))
    ui0, ui1 = _uniques(q)
    q_dist = d.copy()
    q_dist.pmf = q.ravel()
    meta = {
        "converged": bool(gap <= _CONVERGED),
        "gap": gap,
        "newton_steps": steps,
        "ui_source0": ui0,
        "ui_source1": ui1,
    }
    return q_dist, meta

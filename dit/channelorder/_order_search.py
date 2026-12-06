"""
Searches for violations of the more-capable and less-noisy orders between channels.

A channel mu (rows: inputs S) is more capable than a channel kappa with the same inputs when
I_pi(S; Z) >= I_pi(S; Y) for every distribution pi of S, Z and Y being their outputs (Körner &
Marton, Proposition 1), and less noisy when D(a mu || b mu) >= D(a kappa || b kappa) for every pair
(a, b) of distributions of S (Körner & Marton, Proposition 2; Makur & Polyanskiy, Proposition 1).
Each side is a sum over the columns of a channel of a function that is positively homogeneous in the
column, so the dominated channel can be given by its normalized columns ("directions", the rows of
D) and their weights w. `largest_violation` does this for one pair of channels; the linear programs
of `dit.pid.measures._channel_lp` use the same searches for a measure over directions, the dominated
channel K_Q of a redundancy, against every source channel (the dominating channels). There, the
input is the target T of the decomposition.

Two searches are used: a grid of parameters that includes the edges of the simplex, refined by
Nelder-Mead from its best points and from random points (`_most_violated`), and a more thorough
one, with many random parameters and parameters close to the boundary of the simplex, where the
less-noisy constraints tend to limits that a coarse grid misses (`_thorough_violations`). Both
are numerical: a violation they do not find may still exist. All quantities are in bits. The sizes
of the grids and the numbers of starts were chosen on channels with at most `TESTED_INPUTS` inputs;
with more, the grids are coarser, and `largest_violation` warns. No grid, or product of grids, has
more than `MAX_ROWS` rows: on larger channels the grids are made coarser (`_simplex_points`), and
products of grids are replaced by a random sample of `MAX_ROWS` of their rows (`_product_rows`);
the evaluations run in batches of at most `BATCH_ENTRIES` entries. This bounds the memory of each evaluation
(about 1 GB in total with 12 inputs); up to `TESTED_INPUTS` inputs no grid is that large, and the batches are
those of the tests.

References
----------
.. [1] J. Körner and K. Marton, "Comparison of two noisy channels", Topics in Information
       Theory, 411-423, 1977.
.. [2] A. Makur and Y. Polyanskiy, "Comparison of channels: criteria for domination by a
       symmetric channel", IEEE Trans. Inf. Theory 64(8), 5704-5725, 2018.
"""

import functools
import math
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import entr

from ..distconst import simplex_grid

__all__ = ("largest_violation",)


# b in the less-noisy constraint of a pair (a, b) is mixed with the uniform distribution by this weight,
# so that the divergences stay finite. Constraints with b closer to the boundary are not all limits of
# these (the limit depends on how b approaches the boundary), so the more thorough search
# (`_thorough_violations`) also tries pairs close to the faces of the simplex, in several directions
# and at several distances
LN_MIX = 1e-10


# the largest number of inputs on which these searches were tested; with more, the grids are coarser
# and nothing was checked
TESTED_INPUTS = 4

# the largest number of rows of a grid, or of a product of grids; larger ones, which occur only for
# channels with more than TESTED_INPUTS inputs (above four inputs, the candidates of the less-noisy
# search grow about two- to threefold with each input), are made coarser (a single grid) or replaced
# by a random sample of this many rows (a product of grids)
MAX_ROWS = 200_000

# the largest number of entries of the arrays of one batch of evaluations, for channels with more
# than TESTED_INPUTS inputs; with fewer, the batches stay those of the tests, since batching changes
# the last bits of the results
BATCH_ENTRIES = 10_000_000

_LN2 = np.log(2)


def _simplex_points(k, n):
    """
    The points of the simplex in R^k whose coordinates are multiples of 1/n (`dit.simplex_grid`),
    as the rows of an array; n is lowered, if needed, until there are at most MAX_ROWS of them.
    """
    while n > 1 and math.comb(n + k - 1, k - 1) > MAX_ROWS:
        n -= 1
    return np.array(list(simplex_grid(k, n, using=tuple)))


def _product_rows(sizes, rng):
    """
    The rows of the product of index sets of the given sizes, as index arrays in lexicographic
    order; if there are more than MAX_ROWS rows, MAX_ROWS of them drawn at random (with replacement).
    """
    n = math.prod(sizes)
    return np.unravel_index(np.arange(n) if n <= MAX_ROWS else rng.integers(0, n, MAX_ROWS), sizes)


def _x_log2_ratio(x, y):
    """
    x log2(x / y) elementwise, 0 where x = 0 (y = 0 is read as 1e-300, so the result is finite).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0, x * np.log2(np.where(x > 0, x, 1) / np.where(y > 0, y, 1e-300)), 0.0)


def _xlog2x(a):
    """
    a log2 a elementwise, 0 where a = 0 (`scipy.special.entr`, with the opposite sign, in bits).
    """
    return -entr(a) / _LN2


def _col_terms(order, C, D):
    """
    The contribution of each direction (row d of D) to each constraint (row c of C), an array
    (len(C), len(D)): for "mc", sum_s c_s d_s log2(d_s / <c, d>), its part of I_c(S; output); for
    "ln", with c a pair (a, b), <a, d> log2(<a, d> / <b, d>), its part of D(a K || b K). A channel's
    quantity is the sum of these over its directions, weighted.

    C is an array (G, k) of distributions of S, or, for "ln", a pair (A, B) of such arrays.
    """
    if order == "mc":
        M = C @ D.T
        return (C[:, None, :] * _x_log2_ratio(D[None, :, :], M[:, :, None])).sum(axis=2)
    A, B = C
    return _x_log2_ratio(A @ D.T, B @ D.T)


def _channel_values(order, C, K):
    """
    The quantity of each constraint (row of C) for the channel K[s, y]: I_c(S; Y) for "mc",
    D(a K || b K) for "ln". By homogeneity, the columns of K serve as directions with weight 1.
    """
    return _col_terms(order, C, K.T).sum(axis=1)


def _directions(K):
    """
    The columns of the channel K with a positive sum, as directions (the rows of D, normalized) and
    weights (their sums), so that K[:, q] = w_q D[q] for those columns.
    """
    weights = K.sum(axis=0)
    cols = weights > 0
    return (K[:, cols] / weights[cols]).T, weights[cols]


def _batch_rows(k, row_entries, default):
    """
    Rows per batch of an evaluation whose rows have `row_entries` entries each: `default` for
    channels with at most TESTED_INPUTS inputs, otherwise as many as fit in BATCH_ENTRIES.
    """
    return default if k <= TESTED_INPUTS else max(1, BATCH_ENTRIES // row_entries)


def _take(order, C, i, j):
    """
    Rows i to j - 1 (the slice i:j) of a batch of constraint parameters.
    """
    return (C[0][i:j], C[1][i:j]) if order == "ln" else C[i:j]


def _softmax(z):
    """
    The point of the simplex with coordinates proportional to exp(z): the parameterization in
    which the searches run (any z gives a distribution). It gives the same values as
    `scipy.special.softmax`, which is about twice as slow per call, and the searches call it at
    every evaluation.
    """
    e = np.exp(z - z.max())
    return e / e.sum()


def _nelder_mead(f, z0, xatol=1e-11, fatol=1e-14):
    """
    Nelder-Mead with tight tolerances: the violations and reduced costs that matter are often
    below 1e-6, where the default stopping rules of gradient methods stop at the starting point.
    """
    return minimize(f, z0, method="Nelder-Mead", options={"maxiter": 3000, "xatol": xatol, "fatol": fatol})


@functools.cache
def _constraint_grid(order, k):
    """
    A grid of constraint parameters that includes the edges of the simplex: distributions, or
    pairs of distinct distributions for "ln". Cached, so the arrays are shared: they are read-only.
    """
    if order == "ln":
        g = _simplex_points(k, {2: 100, 3: 12}.get(k, 4))
        # a fixed seed, as the grid is cached; it is drawn from only for channels with many inputs
        i, j = _product_rows((len(g), len(g)), np.random.default_rng(0))
        keep = np.abs(g[i] - g[j]).sum(axis=1) > 0
        grid = (g[i][keep], g[j][keep])
    else:
        grid = (_simplex_points(k, {2: 2000, 3: 60, 4: 16}.get(k, 6)),)
    for arr in grid:
        arr.setflags(write=False)
    return grid if order == "ln" else grid[0]


def _violation_function(order, D, w, K, k):
    """
    The violation of one constraint as a function of its parameter, in softmax coordinates z: the
    quantity of the dominated channel (directions D, weights w) minus that of the dominating channel
    K. The function returns it with the parameter.

    The searches spend nearly all their time evaluating this, so it is written out for one
    parameter, about twice as fast as `_col_terms`. For "mc" it uses
    I_c(S; Q) = sum_s c_s sum_r w_r d_rs log2 d_rs - sum_r w_r <c, d_r> log2 <c, d_r>
    for the dominated channel, and the same with weights 1 on the columns of K for K.
    """
    Kt = K.T
    if order == "mc":
        dominated_linear = w @ _xlog2x(D)
        dominating_linear = _xlog2x(Kt).sum(axis=0)

        def violation(z):
            c = _softmax(z)
            return float((dominated_linear - dominating_linear) @ c - w @ _xlog2x(D @ c) + _xlog2x(Kt @ c).sum()), c

        return violation

    def kl_rows(M, a, b):
        x, y = M @ a, np.maximum(M @ b, 1e-300)
        pos = x > 0
        return x[pos] * np.log2(x[pos] / y[pos]), pos

    def violation(z):
        c = (_softmax(z[:k]), (1 - LN_MIX) * _softmax(z[k:]) + LN_MIX / k)
        dominated_terms, pos = kl_rows(D, *c)
        dominating_terms, _ = kl_rows(Kt, *c)
        return float(w[pos] @ dominated_terms - dominating_terms.sum()), c

    return violation


def _most_violated(channels, w, D, order, k, rng, warm_starts=None):
    """
    The most violated constraint of "each channel in `channels` dominates the channel with directions
    D and weights w": a list of (violation, parameter), one for each dominating channel.

    The violation is evaluated on a grid of parameters (`_constraint_grid`); Nelder-Mead then starts
    from the best grid points, from the previous call's best point for that channel (`warm_starts`,
    a dictionary updated in place, if given), and from a few random points, since the violated
    region can be small.
    """
    keep = w > 0  # the violation is a w-weighted sum over the columns
    D, w = D[keep], w[keep]
    warm_starts = {} if warm_starts is None else warm_starts
    n_grid_starts, n_random = (6, 2) if k == 2 else (8, 4)  # Nelder-Mead starts from the grid, and random
    dim = 2 * k if order == "ln" else k
    grid = _constraint_grid(order, k)
    grid_params = (grid[0], (1 - LN_MIX) * grid[1] + LN_MIX / k) if order == "ln" else grid

    def to_z(x):
        """Softmax coordinates of the distribution x (the offset keeps zero entries finite)."""
        return np.log(x + 1e-12)

    def z_of(j):
        """Softmax coordinates of the j-th grid parameter."""
        if order == "ln":
            return np.concatenate([to_z(grid[0][j]), to_z(grid[1][j])])
        return to_z(grid[j])

    # the dominated channel's side of every grid constraint, in batches (`_batch_rows`)
    n = len(grid[0]) if order == "ln" else len(grid)
    step = _batch_rows(k, len(D) * (k if order == "mc" else 1), n)
    dominated_side = np.concatenate(
        [_col_terms(order, _take(order, grid_params, s, s + step), D) @ w for s in range(0, n, step)]
    )
    found = []
    for i, K in enumerate(channels):
        violation = _violation_function(order, D, w, K, k)
        k_step = _batch_rows(k, K.shape[1] * (k if order == "mc" else 1), n)
        dominating_side = np.concatenate(
            [_channel_values(order, _take(order, grid_params, s, s + k_step), K) for s in range(0, n, k_step)]
        )
        grid_violation = dominated_side - dominating_side
        top = np.argsort(-grid_violation)[:n_grid_starts]
        j0 = top[0]
        best = (float(grid_violation[j0]), (grid[0][j0], grid_params[1][j0]) if order == "ln" else grid[j0], z_of(j0))
        starts = ([warm_starts[i]] if i in warm_starts else []) + [z_of(j) for j in top]
        starts += [rng.normal(size=dim) * 2 for _ in range(n_random)]
        for z0 in starts:
            res = _nelder_mead(lambda z: -violation(z)[0], z0)  # noqa: B023
            v, c = violation(res.x)
            if v > best[0]:
                best = (v, c, res.x)
        warm_starts[i] = best[2]
        found.append(best[:2])
    return found


def _thorough_candidates(order, k, rng):
    """
    Many constraint parameters, for the more thorough search. For "mc": a grid, random distributions
    biased toward the edges of the simplex (Dirichlet with parameter 0.3), and distributions close to
    each vertex. For "ln": random pairs; pairs of a grid point and a b close to a face, approached
    toward each missing value and toward the uniform distribution; pairs close to the diagonal, near
    the vertices, points of the faces and those b; and pairs with a and b close to the same point of
    the boundary, in different directions and at different distances. Near the boundary the
    constraints tend to limits that a coarse grid misses. The b of each pair is mixed with the uniform
    distribution by LN_MIX. Each product of these sets is formed by `_product_rows`, so it has at most
    MAX_ROWS rows.
    """
    rand = rng.dirichlet(np.full(k, 0.3), 20000)
    eye = np.eye(k)
    if order == "mc":
        e, u = np.array([1e-1, 1e-2, 1e-3]), _simplex_points(k, 2)
        t, i, j = _product_rows((k, len(e), len(u)), rng)
        near_vertex = (1 - e[i, None]) * eye[t] + e[i, None] * u[j]
        return np.vstack([_simplex_points(k, {2: 2000, 3: 60}.get(k, 12)), rand, near_vertex])
    face = _simplex_points(k, {2: 1, 3: 24}.get(k, 4))
    face = face[(face == 0).any(axis=1)]
    # from each point of a face, a small step toward each value it lacks (t < k) and toward the
    # uniform distribution (t = k)
    e = np.logspace(-12, -2, 6)
    f, i, t = _product_rows((len(face), len(e), k + 1), rng)
    keep = (t == k) | (face[f, np.minimum(t, k - 1)] == 0)
    f, ei, t = f[keep], e[i[keep], None], t[keep]
    near = (1 - ei) * face[f] + np.where((t == k)[:, None], ei / k, ei * eye[np.minimum(t, k - 1)])
    a_grid = _simplex_points(k, {2: 20, 3: 6}.get(k, 3))
    i, j = _product_rows((len(a_grid), len(near)), rng)
    A = [rand, a_grid[i]]
    B = [rng.dirichlet(np.full(k, 0.3), 20000), near[j]]
    toward = _simplex_points(k, {2: 4, 3: 4}.get(k, 2))
    anchors = np.vstack([eye, face, near])
    for delta in (0.2, 0.05, 0.01):
        i, j = _product_rows((len(anchors), len(toward)), rng)
        base = anchors[i]
        close = (1 - delta) * base + delta * toward[j]
        A += [close, base]
        B += [base, close]
    # a and b both close to the same point p of the boundary, in different directions and at
    # different distances: the constraints there tend to second-order limits at p
    U = np.vstack([eye, np.full((1, k), 1 / k)])
    deltas = np.logspace(-4, -1, 4)
    P = np.vstack([eye, face])
    p, i, j, ua, ub = _product_rows((len(P), len(deltas), len(deltas), len(U), len(U)), rng)
    da, db = deltas[i, None], deltas[j, None]
    A.append((1 - da) * P[p] + da * U[ua])
    B.append((1 - db) * P[p] + db * U[ub])
    A, B = np.vstack(A), np.vstack(B)
    keep = np.abs(A - B).sum(axis=1) > 1e-12
    return A[keep], (1 - LN_MIX) * B[keep] + LN_MIX / k


def _thorough_violations(channels, w, D, order, k, rng, n_refine=40):
    """
    The more thorough search: the most violated constraints among `_thorough_candidates`, refined by
    Nelder-Mead from the `n_refine` worst. Returns (violation, parameter) for each dominating channel,
    like `_most_violated`. The linear programs run it before they stop.
    """
    keep = w > 0
    D, w = D[keep], w[keep]
    C = _thorough_candidates(order, k, rng)
    n = len(C[0]) if order == "ln" else len(C)
    # evaluated in batches (`_batch_rows`), which bounds the memory of the (parameters, directions, k) arrays
    step = _batch_rows(k, len(D) * (k if order == "mc" else 1), 5000)
    dominated_side = np.concatenate([_col_terms(order, _take(order, C, i, i + step), D) @ w for i in range(0, n, step)])
    found = []
    for K in channels:
        k_step = _batch_rows(k, K.shape[1] * (k if order == "mc" else 1), 5000)
        dominating_side = np.concatenate(
            [_channel_values(order, _take(order, C, i, i + k_step), K) for i in range(0, n, k_step)]
        )
        values = dominated_side - dominating_side
        violation = _violation_function(order, D, w, K, k)
        j = int(np.argmax(values))
        best = (float(values[j]), (C[0][j], C[1][j]) if order == "ln" else C[j])
        for j in np.argsort(-values)[:n_refine]:
            if order == "ln":
                # softmax coordinates of b before the mixing (b = (1 - LN_MIX) b0 + LN_MIX / k)
                b0 = np.clip((C[1][j] - LN_MIX / k) / (1 - LN_MIX), 0, None)
                z0 = np.concatenate([np.log(C[0][j] + 1e-300), np.log(b0 + 1e-300)])
            else:
                z0 = np.log(C[j] + 1e-300)
            res = _nelder_mead(lambda z: -violation(z)[0], z0)  # noqa: B023
            v, c = violation(res.x)
            if v > best[0]:
                best = (v, c)
        found.append(best)
    return found


def largest_violation(mu, kappa, order, rng=0, stacklevel=3):
    """
    The largest violation found of "mu dominates kappa", in bits, and the parameter where it occurs.

    For ``order="mc"`` (mu more capable than kappa), the largest I_pi(S; Y) - I_pi(S; Z) over
    distributions pi of the input S, Y and Z being the outputs of kappa and mu; the parameter is pi.
    For ``order="ln"`` (mu less noisy than kappa), the largest D(a kappa || b kappa) - D(a mu || b mu)
    over pairs of distributions of S, b being mixed with the uniform distribution by `LN_MIX`; the
    parameter is the pair (a, b). A violation of at most 0, up to rounding, means that none was found.

    Parameters
    ----------
    mu, kappa : ndarray
        Channel matrices with the same inputs (rows).
    order : str
        "mc" or "ln".
    rng : int, Generator or None
        Seed or generator of the random starting points of the searches (None: unseeded).
    stacklevel : int
        Of the warning for channels with more than `TESTED_INPUTS` inputs: 3 points it at the caller
        of the function that calls this one.

    Returns
    -------
    violation : float
    parameter : ndarray, or pair of ndarrays for "ln"
    """
    if order not in ("mc", "ln"):
        raise ValueError(f"order must be 'mc' or 'ln', not {order!r}")
    mu, kappa = np.asarray(mu, float), np.asarray(kappa, float)
    if mu.shape[0] != kappa.shape[0]:
        raise ValueError("the two channels must have the same inputs (rows)")
    k = mu.shape[0]
    if k > TESTED_INPUTS:
        warnings.warn(
            f"the channels have {k} inputs; the search was tested on channels with at most {TESTED_INPUTS}, "
            "and with more it is slower and coarser",
            stacklevel=stacklevel,
        )
    if k < 2:  # a single input: no channel conveys information, so both orders hold
        point = np.ones(1)
        return 0.0, ((point, point) if order == "ln" else point)
    rng = np.random.default_rng(rng)
    D, w = _directions(kappa)
    found = _most_violated([mu], w, D, order, k, rng) + _thorough_violations([mu], w, D, order, k, rng)
    violation, parameter = max(found, key=lambda f: f[0])
    # a copy: the parameter can be a row of a cached grid
    return float(violation), (tuple(c.copy() for c in parameter) if order == "ln" else parameter.copy())

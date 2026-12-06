"""
Linear programs for the redundancies I_mc^∩ and I_ln^∩ of Gomes & Figueiredo.

Notation: T is the target, with k values of positive probability and distribution P(T); the sources
Y_1, ..., Y_n have channels K^(i)[t, y] = P(Y_i = y | T = t); the redundancy is the largest I(T; Q)
over channels K_Q from T such that every K^(i) is more capable ("mc") or less noisy ("ln") than K_Q.

The program. Describe K_Q by its columns v_q = K_Q(q | .), nonnegative vectors of R^k that add up
to the all-ones vector. Writing v_q = c_q d_q, with c_q > 0 and d_q a direction in the simplex, each
quantity below is a sum over q of a function that is positively homogeneous in v_q, so it is
linear in the measure sum_q c_q delta_{d_q} on the simplex:

* the objective I(T; Q) under P(T), and the more-capable constraints
  I_pi(T; Q) <= I_pi(T; Y_i) for every distribution pi of T (Körner & Marton, Proposition 1);
* the less-noisy constraints D(a K_Q || b K_Q) <= D(a K^(i) || b K^(i)) for every pair (a, b) of
  distributions of T (Körner & Marton, Proposition 2; Makur & Polyanskiy, Proposition 1); a pair
  whose divergence is infinite for the source imposes no constraint.

The redundancy is thus the largest objective over such measures with sum_q v_q = 1: a linear
program with infinitely many variables and constraints, and no limit on the number of outputs of Q.
With the directions restricted to a finite set it is a semi-infinite linear program, and with the
constraints restricted to a finite set, the dual of one (Hettich & Kortanek): constraint generation
and column generation solve these two restrictions in turn.

The computation, in `channel_lp_bounds`:

1. The directions are restricted to those that an admissible K_Q can use (`_direction_polytope`):
   where a source cannot tell two distributions of T apart (for "mc", two values of T), neither
   can K_Q.
2. Rounds alternate constraint generation (the most violated distribution, or pair, found on a
   grid that includes the edges of the simplex and refined by Nelder-Mead) and column generation
   (the direction with the largest reduced cost), until neither finds anything above its
   tolerance. Before stopping, a more thorough search for violated constraints runs
   (`_thorough_violations`); if it finds any, the rounds continue. The searches are those of
   `dit.channelorder._order_search`, shared with `dit.channelorder.is_more_capable` and
   `dit.channelorder.is_less_noisy`. Constraints are imposed to `tol = 1e-9`: near the boundary of
   the simplex, violations of 1e-7 were found to raise the value by up to 4e-4.
3. Two bounds are returned. The lower bound is the value of the final channel, which satisfies
   every constraint up to `tol` according to that search (a numerical check, not a proof). The
   upper bound is the value of the dual solution plus k times the largest reduced cost over the
   admissible directions; with the exact largest reduced cost it would bound the redundancy by
   weak duality, whatever constraints were generated, but that maximum is also found by a
   numerical search, so the upper bound can be slightly too low.

`quick_bounds` gives bounds that need no program, and `lp_redundancy`, used by `PID_MC` and
`PID_LN`, tries them first. The methods were tested on targets with at most four values
(`TESTED_INPUTS`); the sizes of the grids and the numbers of starts of the searches were chosen on
those targets, and larger targets get coarser grids. In those tests the values of I_mc^∩
were reliable to about 1e-6 and those of I_ln^∩ to about 1e-5 (the less-noisy constraints are very
sensitive near the boundary of the simplex). The two bounds met to 4e-9, but an independent search
once found the upper bound of I_mc^∩ 5e-7 too low.

References
----------
.. [1] A. F. C. Gomes and M. A. T. Figueiredo, "Orders between Channels and Implications for
       Partial Information Decomposition", Entropy 25, 975, 2023.
.. [2] J. Körner and K. Marton, "Comparison of two noisy channels", Topics in Information
       Theory, 411-423, 1977.
.. [3] A. Makur and Y. Polyanskiy, "Comparison of channels: criteria for domination by a
       symmetric channel", IEEE Trans. Inf. Theory 64(8), 5704-5725, 2018.
.. [4] R. Hettich and K. O. Kortanek, "Semi-infinite programming: theory, methods, and
       applications", SIAM Review 35, 380-429, 1993.
"""

import itertools
import math
import warnings

import numpy as np
from scipy.optimize import linprog

from ...channelorder._order_search import (
    TESTED_INPUTS,
    _batch_rows,
    _channel_values,
    _col_terms,
    _most_violated,
    _nelder_mead,
    _simplex_points,
    _softmax,
    _thorough_violations,
    _xlog2x,
)
from .ideg import _degradation_lp

__all__ = ("channel_lp_bounds", "lp_redundancy", "quick_bounds", "tied_rows")

# two rows of a source channel count as equal (the source cannot tell those target values apart)
# when they differ by at most this, everywhere in these measures
EQUAL_ROWS_ATOL = 1e-12

# a singular value of a source channel counts as zero below this, relative to the largest one
RANK_RTOL = 1e-10

# a direction whose reduced cost is below this is not added: it could raise the value of the
# program by at most |T| times this
REDUCED_COST_TOL = 1e-9

# a constraint or a direction within this (in each entry) of one already in the program is the same
SAME_ATOL = 1e-12

# coefficients of the program below this are dropped: they are rounding debris of x log x for tiny x
# (down to 1e-120), and only make the program badly scaled
TINY_COEF = 1e-12

# columns of the final channel with a weight above this are reported in `info`
REPORTED_WEIGHT = 1e-10

# resolutions of the grids of directions, by number of target values: the directions of the first
# program ("initial") and the starting points of the reduced-cost search ("search"); 4 and 8 for larger
# targets
_GRID_SIZES = {"initial": {2: 400, 3: 30, 4: 8}, "search": {2: 2000, 3: 200, 4: 30}}

# HiGHS enforces constraints to its feasibility tolerances (1e-7 by default, a hundred times `tol`);
# tighter ones keep a constraint just added from showing up again as violated by about 1e-7
_HIGHS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}


def _warn_if_untested(n_values, order, stacklevel):
    """
    Warn when the target has more values than the methods were tested on (`TESTED_INPUTS`, the
    inputs of the source channels); with more, the grids are coarser, and for "ln" the direction
    polytope is found by enumerating 2^|T| supports. dit's PID classes call `_measure` through
    several frames, whose number varies, so no stacklevel of the warnings of the measures reaches the
    user's line; theirs point at the decorator that wraps `_measure` (`renamed_kwarg`, from
    debtcollector).
    """
    if n_values > TESTED_INPUTS:
        warnings.warn(
            f"I_{order}: the target has {n_values} values; the methods were tested on targets with at most "
            f"{TESTED_INPUTS}, and with more they are slower and their numerical searches coarser",
            stacklevel=stacklevel + 1,
        )


def _stack(order, params):
    """
    Constraint parameters as one batch: an array (n, k), or for "ln" a pair of such arrays.
    """
    if order == "ln":
        return np.array([a for a, _ in params]), np.array([b for _, b in params])
    return np.array(params)


def _vertex_grid(V, which):
    """
    Weights over the vertices V of the direction polytope (see `_direction_polytope`), and the
    directions they give: a grid of the simplex when V is the identity, otherwise the convex
    combinations with weights in a grid of about the same size.
    """
    n_v, k = V.shape
    resolution = _GRID_SIZES[which].get(k, 8 if which == "search" else 4)
    if n_v == k and np.allclose(V, np.eye(k)):
        weights = _simplex_points(k, resolution)
    elif n_v == 1:  # a single admissible direction (the constant channels, for instance)
        weights = np.ones((1, 1))
    else:
        target = math.comb(resolution + k - 1, k - 1)  # the number of points of that grid
        # the finest grid of weights with at most `target` points
        m = 1
        while math.comb(m + n_v, n_v - 1) <= target:
            m += 1
        weights = _simplex_points(n_v, m)
    return weights, weights @ V


def _direction_polytope(channels, order):
    """
    The vertices of the set of directions that the columns of an admissible K_Q can take.

    If n K^(i) = 0 for a vector n (n then sums to 0, so n = c (a - b) for two distributions), the
    source cannot tell a from b, its constraint at (a, b) is an equality, and an admissible K_Q has
    n K_Q = 0 too: for "ln", the columns of K_Q lie in the column space of every source channel; for
    "mc", where the constraints vanish only on target values with equal rows in some source, the
    columns are constant on the classes of `tied_rows`, so the vertices are the uniform distributions
    on those classes. Restricting the directions to this polytope loses no admissible channel, keeps
    both bounds valid, and removes constraints without slack, on which the solver can fail. Returns
    the vertices, shape (n_v, k): the identity when nothing is restricted.
    """
    k = channels[0].shape[0]
    if order == "mc":
        E = tied_rows(channels)
        return (E / E.sum(axis=0)).T
    rows = []
    for K in channels:
        U, sv, _ = np.linalg.svd(K, full_matrices=True)
        rank = int((sv > RANK_RTOL * sv.max()).sum())
        rows.extend(U[:, rank:].T)
    if not rows:
        return np.eye(k)
    N = np.array(rows)
    V = []
    # the vertices are the basic feasible solutions of {d >= 0, N d = 0, sum d = 1}: for each support S,
    # the unique solution on S, if it exists and is nonnegative (to rounding)
    for size in range(1, k + 1):
        for S in itertools.combinations(range(k), size):
            M = np.vstack([N[:, S], np.ones((1, size))])
            rhs = np.r_[np.zeros(len(N)), 1.0]
            x, _, rank, _ = np.linalg.lstsq(M, rhs, rcond=None)
            if rank < size or np.abs(M @ x - rhs).max() > 1e-9 or x.min() < -1e-12:
                continue
            d = np.zeros(k)
            d[list(S)] = np.clip(x, 0, None)
            d /= d.sum()
            if not any(np.abs(d - v).max() <= 1e-9 for v in V):
                V.append(d)
    return np.array(V)


def _reduced_cost_max(pt, order, n_sources, cons, y, z, V, grid):
    """
    The largest reduced cost over the admissible directions (the polytope with vertices V), and the
    directions where it is positive.

    The reduced cost of a direction d is its term of the objective, _col_terms("mc", P(T), d), minus
    <d, z> and sum_j y_j _col_terms(order, c_j, d), the duals of the same constraint for the
    different sources being summed. `grid` is the pair (weights,
    directions) of `_vertex_grid(V, "search")`, from which the search starts.
    """
    duals = np.asarray(y).reshape(len(cons), n_sources).sum(axis=1)
    C = _stack(order, cons)

    def reduced(directions):
        return _col_terms("mc", pt[None], directions)[0] - directions @ z - duals @ _col_terms(order, C, directions)

    # the same reduced cost for one direction, written out as in `_violation_function`: for the mc
    # constraint with parameter c, sum_t c_t d_t log2 d_t - <c, d> log2 <c, d>
    linear = np.array(pt, float)
    if order == "mc":
        linear = linear - duals @ C

    def reduced_one(d):
        val = linear @ _xlog2x(d) - _xlog2x(pt @ d) - d @ z
        if order == "mc":
            val += duals @ _xlog2x(C @ d)
        else:
            A, B = C
            ad, bd = A @ d, np.maximum(B @ d, 1e-300)
            pos = ad > 0
            val -= duals[pos] @ (ad[pos] * np.log2(ad[pos] / bd[pos]))
        return float(val)

    grid_weights, grid_dirs = grid
    # evaluated in batches of directions (`_batch_rows`), which bounds the memory of the
    # (constraints, directions, k) arrays
    k = len(pt)
    step = _batch_rows(k, len(cons) * (k if order == "mc" else 1), 20000)
    values = np.concatenate([reduced(grid_dirs[i : i + step]) for i in range(0, len(grid_dirs), step)])
    best, dirs = float(values.max()), []
    n_starts = 30 if order == "ln" else 10  # the less-noisy terms give narrower peaks near the faces
    for i in np.argsort(-values)[:n_starts]:
        res = _nelder_mead(
            lambda zz: -reduced_one(_softmax(zz) @ V), np.log(grid_weights[i] + 1e-12), xatol=1e-12, fatol=1e-15
        )
        best = max(best, -res.fun)
        if -res.fun > REDUCED_COST_TOL:
            dirs.append(_softmax(res.x) @ V)
    return best, dirs


def _solve_lp(c, lp):
    """
    HiGHS with tight tolerances; if it fails (badly scaled programs), its defaults, then its
    interior-point method.
    """
    for kwargs in ({"method": "highs", "options": _HIGHS}, {"method": "highs"}, {"method": "highs-ipm"}):
        res = linprog(c, **lp, **kwargs)
        if res.success:
            return res
    raise RuntimeError(res.message)


def _same_constraint(c1, c2):
    """
    Whether two constraint parameters (distributions, or pairs of them for "ln") agree within SAME_ATOL.
    """
    if isinstance(c1, tuple):
        return all(np.abs(a - b).max() <= SAME_ATOL for a, b in zip(c1, c2, strict=True))
    return np.abs(c1 - c2).max() <= SAME_ATOL


def tied_rows(channels, atol=EQUAL_ROWS_ATOL):
    """
    One-hot (|T|, classes) matrix grouping the target values whose rows coincide in some source
    channel (the classes of the equivalence they generate).
    """
    k = channels[0].shape[0]
    parent = list(range(k))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ch in channels:
        for a in range(k):
            for b in range(a + 1, k):
                if np.abs(ch[a] - ch[b]).max() <= atol:
                    parent[find(b)] = find(a)
    roots = sorted({find(a) for a in range(k)})
    E = np.zeros((k, len(roots)))
    for a in range(k):
        E[a, roots.index(find(a))] = 1
    return E


def quick_bounds(channels, pi_t):
    """
    Bounds that hold for I_ln^∩ and I_mc^∩ alike, and need no program.

    * I_d^∩ <= I_ln^∩ <= I_mc^∩, since every source is less noisy than any degradation of it, and
      less noisy implies more capable ([2], Remark after Proposition 2 and the paragraph after it;
      [1], Section 4.4);
      I_d^∩ is the linear program of `PID_Deg`.
    * I_mc^∩ <= min_i I(T; Y_i), the more-capable constraint at pi = P(T).

    Returns (lower, upper).
    """
    pt = np.asarray(pi_t, float)
    lower = float(_degradation_lp(channels, pt)[0])
    upper = min(float(_channel_values("mc", pt[None], K)[0]) for K in channels)
    return lower, upper


def _initial_constraints(order, k):
    """
    The constraints of the first round: a coarse grid of distributions moved about 0.02 inside the
    simplex (clipped at 0.02, then renormalized), or the pairs of distinct such distributions for "ln".
    """
    g = np.clip(_simplex_points(k, 4 if k <= 4 else 2), 0.02, None)
    g /= g.sum(1, keepdims=True)
    if order == "ln":
        return [(a, b) for a in g for b in g if not np.allclose(a, b)]
    return list(g)


def channel_lp_bounds(channels, pi_t, order, max_rounds=200, tol=1e-9, rng=0):
    """
    Bounds on the largest I(T; Q) over channels K_Q such that every source channel is more capable
    ("mc") or less noisy ("ln") than K_Q.

    Parameters
    ----------
    channels : list of ndarray
        The source channels K^(i)[t, y] = P(Y_i = y | T = t), over the target values with
        positive probability.
    pi_t : ndarray
        The probabilities of those target values.
    order : str
        "mc" or "ln".
    max_rounds : int
        The largest number of rounds of constraint and column generation.
    tol : float
        A constraint violated by at most `tol` counts as satisfied.
    rng : int, Generator or None
        Seed or generator of the random starting points of the constraint search (None: unseeded).

    Returns
    -------
    lower : float
        The value of the final channel (see the module docstring).
    upper : float
        The dual bound (numerical: its reduced-cost term comes from a search).
    info : dict
        "rounds"; "feasible", False if the search stopped with a violation above `tol` left
        (round limit, or no new constraint to add), in which case `lower` is the value of a
        channel not known to satisfy every constraint; "columns" and "weights" of that channel,
        K_Q[t, q] = weights[q] * columns[q, t].
    """
    if order not in ("mc", "ln"):
        raise ValueError(f"order must be 'mc' or 'ln', not {order!r}")
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    pt = np.asarray(pi_t, float)
    k = len(pt)
    if k < 2:
        return 0.0, 0.0, {"rounds": 0, "feasible": True, "columns": np.ones((1, 1)), "weights": np.ones(1)}
    rng = np.random.default_rng(rng)
    V = _direction_polytope(channels, order)
    D = _vertex_grid(V, "initial")[1]
    # the uniform direction alone (a constant channel) is admissible, so with it the first program is
    # feasible; the grids of targets with more than four values, and grids over a restricted direction
    # polytope, need not contain it
    uniform = np.full(k, 1 / k)
    if np.abs(D - uniform).max(axis=1).min() > SAME_ATOL:
        D = np.vstack([D, uniform])
    search_grid = _vertex_grid(V, "search")  # the starting points of the reduced-cost search
    cons = _initial_constraints(order, k)
    warm_starts = {}
    res = y = z = w = ub = None
    max_violation, max_reduced_cost, round_index = np.inf, 0.0, 0

    def new_constraints(found):
        """The parameters violated by more than `tol` and not yet in the program."""
        return [c for v, c in found if v > tol and not any(_same_constraint(c, c2) for c2 in cons)]

    for round_index in range(max_rounds):
        last_round = round_index == max_rounds - 1
        # one row per constraint and source: the channel's side is the same for all sources
        C = _stack(order, cons)
        A = np.repeat(_col_terms(order, C, D), len(channels), axis=0)
        # dropping the coefficients below TINY_COEF changes each constraint by far less than `tol`
        A[np.abs(A) < TINY_COEF] = 0.0
        # the right-hand sides are divergences or informations, never negative: rounding can make an
        # exact 0 (a pair the source cannot tell apart) about -1e-16, which makes the program infeasible
        ub = np.maximum(np.stack([_channel_values(order, C, K) for K in channels], axis=1).ravel(), 0.0)
        lp = {"A_ub": A, "b_ub": ub, "A_eq": D.T, "b_eq": np.ones(k), "bounds": (0, None)}
        res = _solve_lp(-_col_terms("mc", pt[None], D)[0], lp)
        # w: the weights of the directions; y, z: the duals of the inequality and equality constraints
        w = res.x
        y, z = -res.ineqlin.marginals, -res.eqlin.marginals
        found = _most_violated(channels, w, D, order, k, rng, warm_starts)
        max_violation = max(f[0] for f in found)
        if max_violation > tol:
            new = new_constraints(found)
            if new and not last_round:
                cons += new
                continue
            max_reduced_cost, _ = _reduced_cost_max(pt, order, len(channels), cons, y, z, V, search_grid)
            break
        max_reduced_cost, dirs = _reduced_cost_max(pt, order, len(channels), cons, y, z, V, search_grid)
        # columns already in D would leave the program unchanged and repeat the round
        dirs = [d for d in dirs if np.abs(D - d).max(axis=1).min() > SAME_ATOL]
        if max_reduced_cost > REDUCED_COST_TOL and dirs and not last_round:
            D = np.vstack([D] + [d[None, :] for d in dirs])
            continue
        # about to stop: a more thorough search for violated constraints first
        found = _thorough_violations(channels, w, D, order, k, rng)
        max_violation = max(max_violation, max(f[0] for f in found))
        new = new_constraints(found)
        if new and not last_round:
            cons += new
            continue
        break
    # the loop runs at least once (max_rounds >= 1), so these are set; the assert tells the type checker
    assert res is not None and y is not None and z is not None and w is not None and ub is not None
    lower = float(-res.fun)
    upper = float(np.dot(y, ub) + z.sum()) + k * max(max_reduced_cost, 0.0)
    info = {
        "rounds": round_index + 1,
        "feasible": max_violation <= tol,
        "columns": D[w > REPORTED_WEIGHT],
        "weights": w[w > REPORTED_WEIGHT],
    }
    return lower, max(upper, lower), info


def lp_redundancy(channels, pi_t, order, rng=0):
    """
    I_mc^∩ ("mc") or I_ln^∩ ("ln") by the linear program, as `PID_MC` and `PID_LN` compute it.

    The bounds of `quick_bounds` are tried first and settle the value when they meet; otherwise the
    value is the lower bound of `channel_lp_bounds` (or I_d^∩, if that is larger: an optimal common
    degradation of the sources is admissible), with a warning if the two bounds of the program do
    not meet within 1e-6 or a violated constraint is left. When the program is run, a target with
    more values than the methods were tested on also gives a warning. `rng` is passed to
    `channel_lp_bounds`.
    """
    lower, upper = quick_bounds(channels, pi_t)
    if upper - lower <= 1e-9:
        return lower
    degradation_value = lower
    _warn_if_untested(len(pi_t), order, stacklevel=3)
    lower, upper, info = channel_lp_bounds(channels, pi_t, order, rng=rng)
    if upper - lower > 1e-6 or not info["feasible"]:
        warnings.warn(
            f"I_{order}: the linear program stopped with bounds [{lower:.8f}, {upper:.8f}]"
            + ("" if info["feasible"] else " and a violated constraint left"),
            stacklevel=3,
        )
    return max(lower, degradation_value)

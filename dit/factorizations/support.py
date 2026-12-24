"""
Tensor invariants of a distribution's support and probability table.

A joint distribution of :math:`n` variables is an :math:`n`-way nonnegative
tensor, and its support is a 0/1 tensor. Several tensor ranks bound how many
product distributions are needed to build it:

.. math::

   \\max_i \\operatorname{rank}(\\text{flattening}_i)
   \\le \\underline{\\operatorname{rank}}
   \\le \\operatorname{rank}
   \\le \\operatorname{rank}_+

where the flattening of variable :math:`i` is the matrix with :math:`X_i`
indexing rows and the remaining variables columns, :math:`\\underline{\\cdot}`
is the border rank, and :math:`\\operatorname{rank}_+` is the nonnegative rank
(the fewest product distributions of which the distribution is a mixture).
Flattening ranks are exact and cheap. Border and tensor rank are hard in
general, and the asymptotic rank is not known to be computable, so dit does not
attempt them. A *fooling set* bounds the nonnegative rank from below using the
support alone.

Dyadic and triadic agree on all of these: flattening ranks 4, 4, 4 and a
fooling set of size 8, so both have nonnegative rank 8.
"""

from fractions import Fraction
from itertools import product

import networkx as nx
import numpy as np

from ._system import _System

__all__ = (
    "flattening_ranks",
    "fooling_set",
    "fooling_set_bound",
    "support_tensor",
)


def support_tensor(dist, rvs=None, weighted=False):
    """
    The support (or probability) tensor of a distribution.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    weighted : bool
        If True, the entries are the probabilities; otherwise they are 1 on the
        support and 0 elsewhere.

    Returns
    -------
    tensor : np.ndarray
        One axis per variable, indexed by the symbols that occur, in alphabet
        order.

    Examples
    --------
    >>> from dit.example_dists import Xor
    >>> support_tensor(Xor())[:, :, 0]
    array([[1, 0],
           [0, 1]])
    """
    system = _System(dist, rvs)
    tensor = np.zeros(system.sizes, dtype=float if weighted else np.int64)
    for row, p in zip(system.symbols, system.probs, strict=True):
        tensor[tuple(row)] = p if weighted else 1
    return tensor


def _exact_rank(matrix):
    """The rank of a rational matrix, by fraction-free (Bareiss) elimination."""
    M = [list(r) for r in matrix]
    rows, cols = len(M), len(M[0]) if M else 0
    rank, prev = 0, Fraction(1)
    for c in range(cols):
        pivot = next((i for i in range(rank, rows) if M[i][c] != 0), None)
        if pivot is None:
            continue
        M[rank], M[pivot] = M[pivot], M[rank]
        for i in range(rank + 1, rows):
            M[i] = [(M[rank][c] * M[i][j] - M[i][c] * M[rank][j]) / prev for j in range(cols)]
        prev = M[rank][c]
        rank += 1
    return rank


def _rationals(values, max_denominator=1 << 20, tol=1e-12):
    """Exact fractions for the values, or None if some value is not a simple fraction."""
    out = [Fraction(float(v)).limit_denominator(max_denominator) for v in values]
    if all(abs(float(f) - v) <= tol for f, v in zip(out, values, strict=True)):
        return out
    return None


def flattening_ranks(dist, rvs=None, weighted=False, tol=1e-9):
    """
    The rank of each one-versus-rest flattening.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    weighted : bool
        If True, flatten the probability tensor; otherwise the support tensor.
    tol : float
        The relative singular-value cutoff, used only when some probability is
        not a fraction with denominator at most :math:`2^{20}`. Otherwise the
        rank is computed exactly in rational arithmetic.

    Returns
    -------
    ranks : tuple of int
        One rank per variable.

    Examples
    --------
    >>> from dit.example_dists import dyadic, triadic
    >>> flattening_ranks(dyadic), flattening_ranks(triadic, weighted=True)
    ((4, 4, 4), (4, 4, 4))
    """
    tensor = support_tensor(dist, rvs, weighted=weighted)
    exact = _rationals(tensor.ravel()) if weighted else [Fraction(int(v)) for v in tensor.ravel()]
    ranks = []
    for i in range(tensor.ndim):
        flat = np.moveaxis(tensor, i, 0).reshape(tensor.shape[i], -1)
        if exact is None:
            s = np.linalg.svd(flat, compute_uv=False)
            ranks.append(int(np.sum(s > tol * s[0])))
        else:
            index = np.moveaxis(np.arange(tensor.size).reshape(tensor.shape), i, 0).reshape(tensor.shape[i], -1)
            ranks.append(_exact_rank([[exact[k] for k in row] for row in index]))
    return tuple(ranks)


def _fools(x, y, support):
    """Whether some coordinatewise hybrid of x and y lies outside the support."""
    diff = [i for i in range(len(x)) if x[i] != y[i]]
    for choice in product((0, 1), repeat=len(diff)):
        z = list(x)
        for i, c in zip(diff, choice, strict=True):
            if c:
                z[i] = y[i]
        if tuple(z) not in support:
            return True
    return False


def fooling_set(dist, rvs=None, exact_cap=64):
    """
    A largest fooling set of the support.

    A fooling set is a set of support points such that, for every two of them,
    some point obtained by choosing each coordinate from one or the other lies
    outside the support. The support of each term of a nonnegative rank
    decomposition is a product set, which contains all such hybrids of any two
    of its points, so no two points of a fooling set share a term: the size of a
    fooling set is a lower bound on the nonnegative rank.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    exact_cap : int
        Supports of at most this size are searched exactly (maximum clique);
        larger ones greedily.

    Returns
    -------
    points : list of tuple
        The fooling set, as outcomes of the (coalesced) distribution.
    """
    system = _System(dist, rvs)
    rows = [tuple(int(s) for s in r) for r in system.symbols]
    support = set(rows)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(rows)))
    graph.add_edges_from(
        (a, b) for a in range(len(rows)) for b in range(a + 1, len(rows)) if _fools(rows[a], rows[b], support)
    )
    if len(rows) <= exact_cap:
        clique, _ = nx.max_weight_clique(graph, weight=None)
    else:
        clique = []
        for v in sorted(graph.nodes, key=graph.degree, reverse=True):
            if all(graph.has_edge(v, u) for u in clique):
                clique.append(v)
    outcomes = list(system.dist.outcomes)
    return [outcomes[i] for i in sorted(clique)]


def fooling_set_bound(dist, rvs=None, exact_cap=64):
    """
    The size of a largest fooling set: a lower bound on the nonnegative rank.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    exact_cap : int
        Supports of at most this size are searched exactly; larger ones
        greedily, which still gives a valid (possibly weaker) bound.

    Returns
    -------
    bound : int

    Examples
    --------
    Every pair of points of dyadic's support has a hybrid outside it, so all
    eight points are needed, and likewise for triadic:

    >>> from dit.example_dists import dyadic, triadic
    >>> fooling_set_bound(dyadic), fooling_set_bound(triadic)
    (8, 8)
    """
    return len(fooling_set(dist, rvs, exact_cap))

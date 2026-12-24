"""
Linear structure of a support over a prime field.

Pull every *local function* (any function of a single variable) back to the
support of a distribution, as a vector over :math:`\\mathbb{F}_q` with one
entry per outcome of positive probability. The dimension of their span does not
depend on how the symbols are labeled, so it is a combinatorial invariant of
the support. The linear relations among them, the *parity checks*, are the
identities :math:`\\sum_i f_i(x_i) = 0` that hold on every outcome.

The dyadic and triadic distributions have the same entropies and the same
support size, but over :math:`\\mathbb{F}_2` their local functions span 7 and 6
dimensions of the 8 available: triadic's parity bit adds a relation that dyadic
lacks. Over :math:`\\mathbb{F}_3` both span all 8, so the invariant sees the
characteristic of the parity.
"""

import numpy as np

from ..exceptions import ditException
from ._system import _System

__all__ = (
    "local_function_rank",
    "support_parity_checks",
)


def _is_prime(q):
    return q >= 2 and all(q % k for k in range(2, int(q**0.5) + 1))


def _rref(matrix, q):
    """Reduced row-echelon form over GF(q), with the pivot columns."""
    M = np.asarray(matrix, dtype=np.int64) % q
    rows, cols = M.shape
    pivots = []
    r = 0
    for c in range(cols):
        nonzero = [i for i in range(r, rows) if M[i, c]]
        if not nonzero:
            continue
        M[[r, nonzero[0]]] = M[[nonzero[0], r]]
        M[r] = (M[r] * pow(int(M[r, c]), q - 2, q)) % q
        for i in range(rows):
            if i != r and M[i, c]:
                M[i] = (M[i] - M[i, c] * M[r]) % q
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return M, pivots


def _rank(matrix, q):
    """The rank of a matrix over GF(q)."""
    M = np.asarray(matrix, dtype=np.int64)
    if M.size == 0:
        return 0
    return len(_rref(M, q)[1])


def _nullspace(matrix, q):
    """A basis (as rows) of the right nullspace of a matrix over GF(q)."""
    M = np.asarray(matrix, dtype=np.int64)
    cols = M.shape[1]
    R, pivots = _rref(M, q) if M.shape[0] else (M, [])
    basis = []
    for f in (c for c in range(cols) if c not in pivots):
        vector = np.zeros(cols, dtype=np.int64)
        vector[f] = 1
        for row, p in enumerate(pivots):
            vector[p] = (-R[row, f]) % q
        basis.append(vector)
    return np.array(basis, dtype=np.int64).reshape(len(basis), cols)


def _local_matrix(dist, rvs, q):
    if not _is_prime(q):
        msg = f"q must be prime, not {q}."
        raise ditException(msg)
    system = _System(dist, rvs)
    keys = [(v, s) for v in range(system.n) for s in system.alphabets[v]]
    rows = [(system.symbols[:, v] == k).astype(np.int64) for v in range(system.n) for k in range(system.sizes[v])]
    return system, keys, np.array(rows, dtype=np.int64).reshape(len(keys), len(system.probs))


def local_function_rank(dist, rvs=None, q=2):
    """
    The dimension of the span of the local functions on the support, over GF(q).

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    q : int
        A prime.

    Returns
    -------
    rank : int
        The dimension, at most the support size.

    Examples
    --------
    >>> from dit.example_dists import dyadic, triadic
    >>> [local_function_rank(d) for d in (dyadic, triadic)]
    [7, 6]
    >>> [local_function_rank(d, q=3) for d in (dyadic, triadic)]
    [7, 8]
    """
    _, _, M = _local_matrix(dist, rvs, q)
    return len(_rref(M, q)[1])


def support_parity_checks(dist, rvs=None, q=2):
    """
    A basis of the linear relations among local functions on the support.

    Each relation is a choice of coefficients :math:`c_{i,s} \\in \\mathbb{F}_q`,
    one per variable ``i`` and symbol ``s``, such that
    :math:`\\sum_i c_{i, x_i} = 0` for every outcome ``x`` of positive
    probability. Relations that only say each variable takes exactly one value
    (differences of the all-ones functions of two variables) are included in
    the basis; there are ``n - 1`` of them for ``n`` variables.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    q : int
        A prime.

    Returns
    -------
    checks : list of dict
        Each maps ``(variable, symbol)`` to a nonzero coefficient.

    Examples
    --------
    Beyond the two trivial relations, triadic has one more parity check than
    dyadic:

    >>> from dit.example_dists import dyadic, triadic
    >>> [len(support_parity_checks(d)) for d in (dyadic, triadic)]
    [5, 6]
    """
    _, keys, M = _local_matrix(dist, rvs, q)
    return [{keys[i]: int(c) for i, c in enumerate(vector) if c} for vector in _nullspace(M.T, q)]

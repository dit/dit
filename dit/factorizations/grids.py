"""
Gauge-reduced grids: the ways to split one alphabet into micro-variables.

A *grid* on an alphabet of size ``d`` is a bijection between the alphabet and
a product ``[a_1] x ... x [a_m]`` with every ``a_j >= 2`` and
``a_1 * ... * a_m = d``. Coordinate ``j`` of the bijection is a
*micro-variable* of size ``a_j``.

Two grids that differ only by relabeling the values of a micro-variable, or by
reordering micro-variables of equal size, carry the same information: every
entropy of every set of micro-variables is unchanged. Such a grid is therefore
identified with the *unordered family of partitions* of the alphabet induced by
its coordinates (partition ``j`` has ``a_j`` blocks of size ``d / a_j``, and the
family is jointly transverse: its common refinement is the discrete
partition). This module enumerates those families, one per gauge class, so the
number of grids with sizes ``a`` is

.. math::

    \\frac{d!}{\\prod_j a_j! \\, \\prod_s m_s!},

where ``m_s`` is the number of micro-variables of size ``s``. The trivial grid
(one micro-variable, the identity) is the case ``m = 1``. An alphabet of size
one has the single empty grid: a constant variable has no micro-variables.
"""

from functools import cache
from math import factorial, prod

__all__ = (
    "count_grids",
    "grids",
    "multiplicative_partitions",
)


def multiplicative_partitions(d: int) -> list[tuple[int, ...]]:
    """
    The ways to write ``d`` as an unordered product of integers at least 2.

    Parameters
    ----------
    d : int
        A positive integer.

    Returns
    -------
    partitions : list of tuple of int
        Each partition sorted in increasing order. For ``d = 1`` the only
        partition is the empty one.

    Examples
    --------
    >>> multiplicative_partitions(8)
    [(2, 2, 2), (2, 4), (8,)]
    """
    out: list[tuple[int, ...]] = []

    def rec(remaining, smallest, acc):
        if remaining == 1:
            out.append(tuple(acc))
            return
        for f in range(smallest, remaining + 1):
            if remaining % f == 0:
                rec(remaining // f, f, [*acc, f])

    rec(d, 2, [])
    return sorted(out)


def count_grids(d, sizes=None):
    """
    The number of gauge classes of grids on an alphabet of size ``d``.

    Parameters
    ----------
    d : int
        The alphabet size.
    sizes : tuple of int, None
        The micro-variable sizes. If None, sum over every multiplicative
        partition of ``d``, including the trivial one.

    Returns
    -------
    n : int
        The number of grids.

    Examples
    --------
    >>> count_grids(4, (2, 2)), count_grids(6, (2, 3)), count_grids(8, (2, 2, 2)), count_grids(8, (2, 4))
    (3, 60, 840, 840)
    """
    if sizes is None:
        return sum(count_grids(d, s) for s in multiplicative_partitions(d))
    if prod(sizes) != d:
        return 0
    denominator = prod(factorial(a) for a in sizes)
    for s in set(sizes):
        denominator *= factorial(sizes.count(s))
    return factorial(d) // denominator


@cache
def _equal_partitions(d, a):
    """
    All partitions of ``range(d)`` into ``a`` blocks of equal size.

    Each partition is a tuple of block labels in restricted-growth form (the
    first element is in block 0, and each new block takes the next label), so
    each unordered partition appears exactly once.
    """
    size = d // a
    out = []
    labels = [0] * d
    counts = [0] * a

    def rec(i, used):
        if i == d:
            out.append(tuple(labels))
            return
        for b in range(min(used + 1, a)):
            if counts[b] < size:
                labels[i] = b
                counts[b] += 1
                rec(i + 1, max(used, b + 1))
                counts[b] -= 1

    rec(0, 0)
    return tuple(out)


@cache
def _grids_with_sizes(d, sizes):
    """
    The gauge classes of grids on ``range(d)`` with the given sorted sizes.
    """
    out = []

    def rec(k, chosen, block):
        # `block` labels each symbol by its cell in the common refinement of
        # the partitions chosen so far; every cell has size d / prod(sizes[:k]).
        if k == len(sizes):
            out.append(tuple(chosen))
            return
        a = sizes[k]
        cell = d // prod(sizes[: k + 1])
        for part in _equal_partitions(d, a):
            if k > 0 and sizes[k - 1] == a and part <= chosen[-1]:
                continue  # unordered: equal sizes appear in increasing order
            refined = {}
            for s in range(d):
                key = (block[s], part[s])
                refined[key] = refined.get(key, 0) + 1
            if any(c != cell for c in refined.values()) or len(refined) != d // cell:
                continue
            index = {key: i for i, key in enumerate(sorted(refined))}
            rec(k + 1, [*chosen, part], tuple(index[(block[s], part[s])] for s in range(d)))

    rec(0, [], (0,) * d)
    return tuple(out)


def grids(d, sizes=None):
    """
    Enumerate the gauge classes of grids on an alphabet of size ``d``.

    Parameters
    ----------
    d : int
        The alphabet size. Symbols are referred to by their index in
        ``range(d)``.
    sizes : tuple of int, None
        The micro-variable sizes, in any order. If None, every multiplicative
        partition of ``d`` is used, the trivial grid first.

    Returns
    -------
    grids : list of tuple of tuple of int
        Each grid is a tuple of micro-variables, and each micro-variable is a
        tuple giving the value (``0 .. a_j - 1``) of every symbol. The
        micro-variables of a grid are listed in increasing order of size.

    Examples
    --------
    The three nontrivial grids on four symbols are the three ways to pair the
    balanced splits:

    >>> grids(4, (2, 2))
    [((0, 0, 1, 1), (0, 1, 0, 1)), ((0, 0, 1, 1), (0, 1, 1, 0)), ((0, 1, 0, 1), (0, 1, 1, 0))]
    """
    if sizes is not None:
        return list(_grids_with_sizes(d, tuple(sorted(sizes))))
    parts = sorted(multiplicative_partitions(d), key=len)
    return [g for s in parts for g in _grids_with_sizes(d, s)]

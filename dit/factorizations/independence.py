"""
The finest partition of a set of variables into mutually independent blocks.

Uniqueness
----------
Call a partition :math:`\\pi` of the variables an *independence partition* when
its blocks are mutually independent, :math:`p = \\prod_{B \\in \\pi} p(x_B)`.
Independence partitions are closed under meets: if :math:`\\pi` and
:math:`\\sigma` are independence partitions then so is
:math:`\\pi \\wedge \\sigma = \\{B \\cap C\\}`. For two blocks each,
:math:`X_A \\perp X_{A^c}` and :math:`X_B \\perp X_{B^c}` give

.. math::

    p(x) = p(x_A)\\, p(x_{A^c})
         = p(x_{A \\cap B})\\, p(x_{A \\cap B^c})\\, p(x_{A^c \\cap B})\\, p(x_{A^c \\cap B^c}),

since marginalizing :math:`p(x_B)\\,p(x_{B^c})` onto :math:`A` factors it as
:math:`p(x_{A \\cap B})\\,p(x_{A \\cap B^c})`, and likewise for :math:`A^c`. The
general case follows by induction on blocks. The meet of all independence
partitions is therefore itself one, the unique *finest* independence partition,
and every other independence partition is a coarsening of it.

Algorithm
---------
Two variables with positive mutual information share a block, so every block
is a union of the connected components of the pairwise-dependence graph. That
is not enough on its own: the three variables of ``Xor`` are pairwise
independent but form one block. The search therefore runs over unions of
components. Given the blocks found so far, the block containing the first
remaining component is the *smallest* union of remaining components that
contains it and is independent of the other remaining components. Any union
with that property contains the finest block (by meet closure, its intersection
with the finest block also has it), and the finest block has it, so the
smallest such union is the finest block. The cost is exponential in the number
of components, not of variables.
"""

from itertools import combinations

from ._system import _System

__all__ = ("finest_independent_partition",)


def _finest_partition(n, entropy, tol):
    """
    The finest independence partition of ``n`` abstract variables.

    Parameters
    ----------
    n : int
        The number of variables, referred to as ``0 .. n - 1``.
    entropy : callable
        Maps a frozenset of variables to the entropy of their joint, in bits.
    tol : float
        Mutual informations at most `tol` count as zero.

    Returns
    -------
    blocks : list of tuple of int
        The blocks, each sorted, in order of their smallest element.
    """
    if n == 0:
        return []

    def H(S):
        return entropy(frozenset(S))

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in combinations(range(n), 2):
        if find(i) != find(j) and H({i}) + H({j}) - H({i, j}) > tol:
            parent[find(i)] = find(j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    remaining = sorted(groups.values())

    blocks = []
    while remaining:
        first, others = remaining[0], remaining[1:]
        block, extra = _smallest_independent_union(first, others, H, tol)
        blocks.append(tuple(sorted(block)))
        remaining = [others[e] for e in range(len(others)) if e not in extra]

    return sorted(blocks)


def _smallest_independent_union(first, others, H, tol):
    """
    The smallest union of `first` with some of `others` that is independent of the rest.

    Returns
    -------
    block : set
        The union.
    extra : tuple of int
        The indices of the members of `others` it includes.
    """
    for k in range(len(others)):
        for extra in combinations(range(len(others)), k):
            block = set(first).union(*(others[e] for e in extra))
            rest = set().union(*(others[e] for e in range(len(others)) if e not in extra))
            if H(block) + H(rest) - H(block | rest) <= tol:
                return block, extra
    return set(first).union(*others), tuple(range(len(others)))


def finest_independent_partition(dist, rvs=None, *, tol=1e-9):
    """
    The finest partition of the variables into mutually independent blocks.

    The finest such partition is unique (see the module docstring for the
    proof), so this is a canonical decomposition of a distribution into
    independent parts. It is computed exactly from entropies.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables to partition. Each inner list is treated as a single
        variable. If None, every variable of `dist` is used.
    tol : float
        Mutual informations of at most `tol` bits are treated as zero.

    Returns
    -------
    blocks : list of list
        The blocks of the partition. Each block lists the variables it
        contains: indices of `dist` when `rvs` is None, and the entries of
        `rvs` otherwise.

    Examples
    --------
    The three variables of ``Xor`` are pairwise independent, but they are
    not mutually independent, so they form one block:

    >>> from dit.example_dists import Xor
    >>> finest_independent_partition(Xor())
    [[0, 1, 2]]

    An independent fourth bit forms its own block:

    >>> import dit
    >>> d = dit.Distribution(['0000', '0110', '1010', '1100', '0001', '0111', '1011', '1101'], [1 / 8] * 8)
    >>> finest_independent_partition(d)
    [[0, 1, 2], [3]]
    """
    system = _System(dist, rvs)
    micros = [system.identity(i) for i in range(system.n)]
    blocks = _finest_partition(system.n, lambda S: system.entropy([micros[i] for i in S]), tol)
    items = list(range(system.n)) if rvs is None else list(rvs)
    return [[items[i] for i in block] for block in blocks]

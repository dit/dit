"""
Approximate sub-variable factorizations: the trade-off between factors and defect.

An exact factorization may not exist, for example when a structured
distribution is mixed with a little noise. For every number of factors ``k``,
:func:`factorization_pareto` finds the split of the alphabets and the grouping
of micro-variables into ``k`` factors with the smallest defect (the total
correlation among the factors, which is the Kullback-Leibler divergence from
the distribution to the product of the factor marginals).
"""

from functools import cache
from itertools import product
from math import prod

from ..exceptions import ditException
from ._system import _System
from .grids import count_grids, grids
from .subvariable import _build

__all__ = ("factorization_pareto",)


@cache
def _set_partitions(n):
    """All set partitions of ``range(n)``, each a tuple of sorted blocks."""
    if n == 0:
        return ((),)
    out = []
    for part in _set_partitions(n - 1):
        for i in range(len(part)):
            out.append(tuple(sorted((*part[:i], (*part[i], n - 1), *part[i + 1 :]))))
        out.append(tuple(sorted((*part, (n - 1,)))))
    return tuple(out)


def factorization_pareto(dist, rvs=None, *, tol=1e-9, budget=1_000_000):
    """
    The smallest defect achievable with each number of factors.

    Every combination of alphabet splits is tried, and for each every grouping
    of its micro-variables into factors. For each number of factors ``k`` the
    grouping with the smallest defect is kept (ties go to enumeration order).

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    tol : float
        The tolerance used to classify factors and decide exactness.
    budget : int
        The maximum number of (split, grouping) pairs to evaluate.

    Returns
    -------
    front : list of Factorization
        ``front[k - 1]`` is the best factorization with ``k`` factors, for
        ``k`` from 1 up to the largest number of micro-variables of any split.
        The defects are nondecreasing in ``k``.

    Raises
    ------
    ditException
        If the search would exceed `budget`.

    Examples
    --------
    Mix the triadic distribution with a little uniform noise. It no longer
    factorizes exactly, but its two three-way factors (a copy bit and a parity
    bit) still cost only a small defect, and a third factor costs far more:

    >>> import dit
    >>> from dit.example_dists import triadic
    >>> noise = dit.uniform([(a, b, c) for a in '0123' for b in '0123' for c in '0123'])
    >>> noisy = dit.mixture_distribution([triadic, noise], [0.95, 0.05])
    >>> front = factorization_pareto(noisy)
    >>> [round(f.defect, 3) for f in front[:3]], front[1].hypergraph()
    ([0.0, 0.077, 0.908], [(0, 1, 2), (0, 1, 2)])

    Factor types are computed exactly, so under noise they read ``'generic'``.
    """
    system = _System(dist, rvs)
    options = [grids(d) for d in system.sizes] if prod(count_grids(d) for d in system.sizes) <= budget else None
    if options is None:
        msg = f"The search over splits exceeds the budget of {budget}."
        raise ditException(msg)
    cost = sum(len(_set_partitions(sum(len(g) for g in combo))) for combo in product(*options))
    if cost > budget:
        msg = f"The search needs {cost} (split, grouping) pairs, more than the budget of {budget}."
        raise ditException(msg)

    total = system.entropy([system.identity(v) for v in range(system.n)])
    best = {}
    for choice in product(*options):
        micros = [(v, values) for v, grid in enumerate(choice) for values in grid]
        for part in _set_partitions(len(micros)):
            defect = sum(system.entropy([micros[i] for i in block]) for block in part) - total
            k = len(part)
            if k not in best or defect < best[k][0] - 1e-12:
                best[k] = (defect, choice, part)

    front = []
    for k in sorted(best):
        _, choice, part = best[k]
        ids = [(v, j) for v, grid in enumerate(choice) for j in range(len(grid))]
        front.append(_build(system, list(choice), [[ids[i] for i in b] for b in part], tol, f"minimum defect for {k}"))
    return front

"""
Types of factors.

A factor of a sub-variable factorization is a set of micro-variables, grouped
by the original variable they came from; call each group a *part*. The types
describe how the parts of one factor depend on each other:

``local``
    The factor touches a single variable.
``wire``
    Two parts, each a function of the other: one shared label.
``copy``
    Three or more parts, every one a function of every other: a label shared
    by all of them, as in a GHZ state or ``giant_bit``.
``parity``
    Three or more parts, each uniform, every proper subset of parts mutually
    independent, and each part a function of the others. These are the
    maximum-distance-separable (secret-sharing) factors whose matroid is
    :math:`U_{k-1,k}`, such as ``Xor``.
``generic``
    Anything else.
"""

from itertools import combinations
from math import log2, prod

from ._system import _System

__all__ = ("factor_type",)


def _classify(entropy, parts, part_sizes, tol):
    """
    Classify one factor from the entropies of its parts.

    Parameters
    ----------
    entropy : callable
        Maps a collection of parts (indices into `parts`) to its joint entropy.
    parts : list
        The parts of the factor, one per original variable.
    part_sizes : list of int
        The number of joint values each part can take.
    tol : float
        Entropy differences at most `tol` count as zero.

    Returns
    -------
    kind : str
        One of ``'local'``, ``'wire'``, ``'copy'``, ``'parity'`` and
        ``'generic'``.
    """
    k = len(parts)
    if k <= 1:
        return "local"
    everything = range(k)
    full = entropy(everything)
    singles = [entropy([i]) for i in everything]
    if all(abs(h - full) <= tol for h in singles):
        return "wire" if k == 2 else "copy"
    if k == 2:
        return "generic"
    uniform = all(abs(h - log2(n)) <= tol for h, n in zip(singles, part_sizes, strict=True))
    determined = all(abs(entropy([j for j in everything if j != i]) - full) <= tol for i in everything)
    independent = all(
        abs(entropy(subset) - sum(singles[i] for i in subset)) <= tol for subset in combinations(everything, k - 1)
    )
    if uniform and determined and independent:
        return "parity"
    return "generic"


def _classify_micros(system, micros, tol):
    """Classify a factor given as a list of micro-variables of `system`."""
    by_var = {}
    for micro in micros:
        by_var.setdefault(micro[0], []).append(micro)
    parts = [by_var[v] for v in sorted(by_var)]
    sizes = [prod(max(m[1]) + 1 for m in part) for part in parts]
    return _classify(lambda idx: system.entropy([m for i in idx for m in parts[i]]), parts, sizes, tol)


def factor_type(dist, rvs=None, *, tol=1e-9):
    """
    Classify a distribution as a single factor.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The parts. Each inner list is treated as a single variable. If None,
        every variable of `dist` is a part.
    tol : float
        Entropy differences at most `tol` bits count as zero.

    Returns
    -------
    kind : str
        One of ``'local'``, ``'wire'``, ``'copy'``, ``'parity'`` and
        ``'generic'``; see :mod:`dit.factorizations.classify`. The type does not
        check that the parts are inseparable; use
        :func:`~dit.factorizations.finest_independent_partition` for that.

    Examples
    --------
    >>> from dit.example_dists import Xor, giant_bit
    >>> factor_type(Xor()), factor_type(giant_bit(3, 2))
    ('parity', 'copy')
    """
    system = _System(dist, rvs)
    return _classify_micros(system, [system.identity(i) for i in range(system.n)], tol)

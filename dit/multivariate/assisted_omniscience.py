"""
The assisted omniscience: the least entropy of a public message from an
omniscient helper that, together with any one terminal's own observation,
reveals the observations of every terminal.

This is the one-shot, zero-error version of the complementary delivery
problem :cite:`ravi2016broadcast`, and equals the chromatic entropy
:cite:`alon1996source` of the graph joining any two outcomes in which some
terminal observes the same value.
"""

import numpy as np
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import csc_array

from ..exceptions import ditException
from ..helpers import normalize_rvs, parse_rvs
from ..utils import unitful

__all__ = ("assisted_omniscience",)


def _independent_sets(outcomes):
    """
    List the nonempty sets of outcomes that differ pairwise in every
    coordinate, as lists of indices into ``outcomes``.
    """
    n = len(outcomes)
    compatible = [
        sum(1 << b for b in range(n) if all(x != y for x, y in zip(outcomes[a], outcomes[b], strict=True)))
        for a in range(n)
    ]
    sets = []

    def extend(chosen, candidates):
        while candidates:
            bit = candidates & -candidates
            candidates ^= bit
            block = [*chosen, bit.bit_length() - 1]
            sets.append(block)
            extend(block, candidates & compatible[block[-1]])

    extend([], (1 << n) - 1)
    return sets


def _minimum_entropy_coloring(outcomes, pmf):
    """
    Find a coloring of minimum entropy of the graph on ``outcomes`` in which
    two outcomes are adjacent when they agree in some coordinate.

    The entropy of a coloring is a sum over its color classes, so this is a
    set partitioning problem over the independent sets, solved exactly as an
    integer program.

    Parameters
    ----------
    outcomes : list of tuple
        The outcomes, one value per terminal.
    pmf : array-like
        The probability of each outcome; it must sum to one.

    Returns
    -------
    value : float
        The entropy of the coloring, in bits.
    blocks : list of list of int
        The color classes, as indices into ``outcomes``.
    """
    pmf = np.asarray(pmf, dtype=float)
    sets = _independent_sets(outcomes)
    masses = np.array([pmf[block].sum() for block in sets])
    rows = [a for block in sets for a in block]
    cols = [j for j, block in enumerate(sets) for _ in block]
    membership = csc_array((np.ones(len(rows)), (rows, cols)), shape=(len(outcomes), len(sets)))

    result = milp(
        -masses * np.log2(masses),
        constraints=LinearConstraint(membership, 1, 1),
        integrality=np.ones(len(sets)),
        bounds=(0, 1),
        options={"mip_rel_gap": 0},
    )
    if not result.success:  # pragma: no cover
        msg = f"Minimum entropy coloring failed: {result.message}"
        raise ditException(msg)

    chosen = np.flatnonzero(result.x > 0.5)
    value = -sum(masses[j] * np.log2(masses[j]) for j in chosen)
    return value, [sets[j] for j in chosen]


@unitful
def assisted_omniscience(dist, rvs=None, crvs=None):
    """
    Compute the assisted omniscience, the least entropy of a variable
    :math:`U` such that :math:`U` and any one terminal's observation together
    determine the observations of all the terminals:

    .. math::
        \\min_{U} \\H{U} \\quad \\text{s.t.} \\quad
        \\H{X_{-i} \\mid X_i, U} = 0 \\quad \\text{for all } i.

    Operationally, an omniscient helper broadcasts :math:`U` so that every
    terminal recovers the entire joint outcome with zero error in a single
    shot, which is the complementary delivery problem
    :cite:`ravi2016broadcast`; Huffman coding :math:`U` costs at most one bit
    more. A valid :math:`U` must take different values on any two outcomes
    that some terminal cannot tell apart, so the minimum is the chromatic
    entropy :cite:`alon1996source` of the graph on the support joining
    outcomes that agree in some :math:`X_i`, and a function of the outcome
    attains it.

    It lies between :math:`\\max_i \\H{X_{-i} \\mid X_i}` and
    :math:`\\H{X_1, \\ldots, X_n}`. Over many independent copies its rate per
    copy falls to the lower bound :cite:`ravi2016broadcast`.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list, None
        A list of lists. Each inner list specifies the indexes of the random
        variables observed by one terminal. If None, each random variable is
        its own terminal.
    crvs : list, None
        Random variables known to every terminal. The measure is then
        :math:`\\min \\H{U \\mid Z}` subject to
        :math:`\\H{X_{-i} \\mid X_i, U, Z} = 0`.

    Returns
    -------
    A : float
        The assisted omniscience.

    Raises
    ------
    ditException
        Raised if ``dist`` is symbolic.

    Notes
    -----
    Finding a minimum entropy coloring is NP-hard. The integer program here
    has one variable per set of outcomes that differ pairwise in every
    coordinate, so its size grows exponentially with the support.
    """
    if dist.is_symbolic():
        msg = "The assisted omniscience is only implemented for numeric distributions."
        raise ditException(msg)

    rvs, crvs = normalize_rvs(dist, rvs, crvs)
    terminals = [parse_rvs(dist, rv)[1] for rv in rvs]
    given = parse_rvs(dist, crvs)[1]

    slices = {}
    for outcome, p in dist.zipped():
        z = tuple(outcome[i] for i in given)
        x = tuple(tuple(outcome[i] for i in terminal) for terminal in terminals)
        joint = slices.setdefault(z, {})
        joint[x] = joint.get(x, 0.0) + p

    total = 0.0
    for joint in slices.values():
        mass = sum(joint.values())
        pmf = [p / mass for p in joint.values()]
        total += mass * _minimum_entropy_coloring(list(joint), pmf)[0]
    return total

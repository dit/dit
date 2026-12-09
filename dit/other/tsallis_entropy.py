"""
Tsallis Entropy.
"""

import numpy as np

from ..helpers import as_linear, normalize_rvs
from ..multivariate import entropy
from ..utils import flatten

__all__ = ("tsallis_entropy",)


def tsallis_entropy(dist, order, rvs=None):
    """
    Compute the Tsallis entropy of order `order`.

    Parameters
    ----------
    dist : Distribution
        The distribution to take the Tsallis entropy of.
    order : float >= 0
        The order of the Tsallis entropy.
    rvs : list, None
        The indexes of the random variable used to calculate the Tsallis entropy
        of. If None, then the Tsallis entropy is calculated over all random
        variables.

    Returns
    -------
    S_q : float
        The Tsallis entropy.

    Raises
    ------
    ditException
        Raised if `rvs` or `crvs` contain non-existant random variables.
    ValueError
        Raised if `order` is not a non-negative float.

    """
    dist = as_linear(dist)
    if dist.is_joint and rvs is not None:
        rvs = list(flatten(normalize_rvs(dist, rvs, None)[0]))
        dist = dist.marginal(rvs)

    pmf = dist.pmf

    if order == 1:
        S_q = entropy(dist) / np.log2(np.e)
    elif not dist.is_symbolic() and abs(order - 1) < 0.1:
        # 1 - sum(p**q) = -sum(p * expm1((q - 1) * log(p))), since p sums to 1. This keeps the
        # digits that the subtraction would lose near q = 1.
        pmf = pmf[pmf > 0]
        S_q = (pmf * np.expm1(float(order - 1) * np.log(pmf))).sum() / (1 - order)
    else:
        S_q = 1 / (order - 1) * (1 - (pmf**order).sum())

    return S_q

"""
Renyi Entropy.
"""

import numpy as np

from ..helpers import as_linear, normalize_rvs
from ..multivariate import entropy
from ..utils import flatten, unitful

__all__ = ("renyi_entropy",)


@unitful
def renyi_entropy(dist, order, rvs=None):
    """
    Compute the Renyi entropy of order `order`.

    Parameters
    ----------
    dist : Distribution
        The distribution to take the Renyi entropy of.
    order : float >= 0
        The order of the Renyi entropy.
    rvs : list, None
        The indexes of the random variable used to calculate the Renyi entropy
        of. If None, then the Renyi entropy is calculated over all random
        variables.

    Returns
    -------
    H_a : float
        The Renyi entropy.

    Raises
    ------
    ditException
        Raised if `rvs` or `crvs` contain non-existant random variables.
    ValueError
        Raised if `order` is not a non-negative float.

    """
    if order < 0:
        msg = "`order` must be a non-negative real number"
        raise ValueError(msg)

    dist = as_linear(dist)
    if dist.is_joint and rvs is not None:
        rvs = list(flatten(normalize_rvs(dist, rvs, None)[0]))
        dist = dist.marginal(rvs)

    pmf = dist.pmf

    if order == 0:
        H_a = np.log2(np.count_nonzero(pmf))
    elif order == 1:
        H_a = entropy(dist)
    elif order == np.inf:
        H_a = -np.log2(pmf.max())
    elif abs(order - 1) < 0.1:
        # sum(p**a) = 1 + sum(p * expm1((a - 1) * log(p))), since p sums to 1. Working with the
        # second term keeps the digits that the log of the sum would lose near a = 1.
        pmf = pmf[pmf > 0]
        H_a = np.log1p((pmf * np.expm1(float(order - 1) * np.log(pmf))).sum()) / ((1 - order) * np.log(2))
    else:
        # Factor out the largest p, since p**a underflows at large orders.
        p_max = pmf.max()
        H_a = (order * np.log2(p_max) + np.log2(((pmf / p_max) ** order).sum())) / (1 - order)

    return H_a

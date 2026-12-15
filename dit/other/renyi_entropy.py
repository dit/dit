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

    if order == 1:
        return entropy(dist)
    return _renyi_entropy_pmf(dist.pmf, order) / np.log(2)


def _renyi_entropy_pmf(pmf, order):
    """
    Rényi entropy in nats for a normalized numeric pmf, at an order other than 1.
    """
    if order == 0:
        return np.log(np.count_nonzero(pmf))
    if order == np.inf:
        return -np.log(pmf.max())

    delta = float(order - 1)
    if abs(delta) < 0.1:
        # sum(p**a) = 1 + sum(p * expm1((a - 1) * log(p))), since p sums to 1.
        pmf = pmf[pmf > 0]
        return -np.log1p(np.sum(pmf * np.expm1(delta * np.log(pmf)))) / delta

    # Factor out the largest p to avoid underflow. Divide order by delta before
    # multiplying by log(p_max), so very large orders cannot overflow the product.
    p_max = pmf.max()
    order = float(order)
    return -(order / delta) * np.log(p_max) - np.log(np.sum((pmf / p_max) ** order)) / delta

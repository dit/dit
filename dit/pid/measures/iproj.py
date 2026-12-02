"""
The I_proj measure as proposed by Harder et al.
"""

import numpy as np

from ...channelorder.deficiency import _reverse_projection
from ...exceptions import ditException
from ..pid import BaseBivariatePID

__all__ = ("PID_Proj",)


def projected_information(dist, X, Y, Z):
    """
    :math:`I_Z^\\pi(X \\searrow Y)`

    Paramters
    ---------
    dist : Distribution
        The distribution to compute the projected information from.
    X : iterable
        The aggregate variable X.
    Y : iterable
        The aggregate variable Y.
    Z : iterable
        The aggregate variable Z.

    Returns
    -------
    pi : float
        The projected information.
    """
    d = dist.coalesce([X, Y, Z])
    d.make_dense()
    p = np.asarray(d.pmf, dtype=float).reshape([len(a) for a in d.alphabet])
    p_xz, p_yz = p.sum(axis=1), p.sum(axis=0)
    p_x, p_y, p_z = p_xz.sum(axis=1), p_yz.sum(axis=1), p_xz.sum(axis=0)
    domain = p_yz[p_y > 0] / p_y[p_y > 0, None]

    value = 0.0
    for p_xz_x, p_x_x in zip(p_xz, p_x, strict=True):
        if p_x_x > 0:
            projection = _reverse_projection(p_xz_x / p_x_x, domain)
            mask = p_xz_x > 0
            value += np.sum(p_xz_x[mask] * np.log2(projection[mask] / p_z[mask]))
    return float(value)


class PID_Proj(BaseBivariatePID):
    """
    The Harder et al partial information decomposition.
    """

    _name = "I_↘"

    @staticmethod
    def _measure(d, sources, target):
        """
        Compute

        .. math::
            I_proj(sources : target) = min{PI(X \\searrow Y), PI(Y \\searrow X)}

        Parameters
        ----------
        d : Distribution
            The distribution to compute i_proj for.
        sources : iterable of iterables, len(sources) == 2
            The source variables.
        target : iterable
            The target variable.

        Returns
        -------
        iproj : float
            The value of I_proj.
        """
        if len(sources) != 2:  # pragma: no cover
            msg = f"This method needs exact two sources, {len(sources)} given."
            raise ditException(msg)

        pi_0 = projected_information(d, sources[0], sources[1], target)
        pi_1 = projected_information(d, sources[1], sources[0], target)
        return min(pi_0, pi_1)
